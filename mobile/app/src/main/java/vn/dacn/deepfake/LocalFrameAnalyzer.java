package vn.dacn.deepfake;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import android.os.SystemClock;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.Detection;
import com.google.mediapipe.tasks.components.containers.NormalizedKeypoint;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.facedetector.FaceDetector;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONObject;

/** Finds and scores a face without making network requests. */
final class LocalFrameAnalyzer implements FrameAnalyzer {
    private static final String MODEL = "b1_dfd_even.onnx";
    private static final String DETECTOR = "blaze_face_short_range.tflite";
    private static final int SIZE = 224;
    private static final int PIXELS = SIZE * SIZE;
    private static final float[] MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] STD = {0.229f, 0.224f, 0.225f};
    private static LocalFrameAnalyzer instance;
    private final OrtEnvironment environment = OrtEnvironment.getEnvironment();
    private final OrtSession classifier;
    private final FaceDetector detector;
    private final int[] pixels = new int[PIXELS];
    private final FloatBuffer tensor = ByteBuffer.allocateDirect(3 * PIXELS * Float.BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer();

    static boolean available(Context context) {
        try (AssetFileDescriptor model = context.getAssets().openFd(MODEL);
             AssetFileDescriptor detector = context.getAssets().openFd(DETECTOR)) {
            return model.getLength() > 0 && detector.getLength() > 0;
        } catch (IOException error) {
            return false;
        }
    }

    static FrameAnalyzer forContext(Context context) {
        Context app = context.getApplicationContext();
        return (jpeg, rotation) -> get(app).predict(jpeg, rotation);
    }

    private static synchronized LocalFrameAnalyzer get(Context context) throws Exception {
        if (instance == null) {
            instance = new LocalFrameAnalyzer(context);
        }
        return instance;
    }

    private LocalFrameAnalyzer(Context context) throws Exception {
        try (AssetFileDescriptor file = context.getAssets().openFd(MODEL);
             FileChannel channel = file.createInputStream().getChannel();
             OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.min(4, Runtime.getRuntime().availableProcessors()));
            options.setInterOpNumThreads(1);
            ByteBuffer model = channel.map(FileChannel.MapMode.READ_ONLY, file.getStartOffset(), file.getLength());
            classifier = environment.createSession(model, options);
        }
        try {
            BaseOptions base = BaseOptions.builder().setModelAssetPath(DETECTOR).build();
            detector = FaceDetector.createFromOptions(context, FaceDetector.FaceDetectorOptions.builder()
                    .setBaseOptions(base).setMinDetectionConfidence(0.5f).build());
        } catch (RuntimeException | LinkageError error) {
            classifier.close();
            throw error;
        }
    }

    @Override
    public synchronized JSONObject predict(byte[] jpeg, int rotation) throws Exception {
        long started = SystemClock.elapsedRealtime();
        Bitmap decoded = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length);
        if (decoded == null) {
            throw new IOException("Không đọc được ảnh đầu vào");
        }
        Bitmap frame = decoded;
        try {
            if (rotation != 0) {
                Matrix transform = new Matrix();
                transform.postRotate(rotation);
                frame = Bitmap.createBitmap(decoded, 0, 0, decoded.getWidth(), decoded.getHeight(), transform, true);
            }
            Face face = findFace(frame);
            if (face == null) {
                return response("no_face", Double.NaN, started);
            }
            if (!isFrontal(face.keypoints, face.width)) {
                return response("face_turned", Double.NaN, started).put("box", cropBox(frame, face.box));
            }
            fillInput(frame, face.box);
            try (OnnxTensor input = OnnxTensor.createTensor(environment, tensor, new long[]{1, 3, SIZE, SIZE});
                 OrtSession.Result result = classifier.run(Map.of("face", input))) {
                return response("scored", ((float[]) result.get(0).getValue())[0], started)
                        .put("box", cropBox(frame, face.box));
            }
        } finally {
            if (frame != decoded) {
                frame.recycle();
            }
            decoded.recycle();
        }
    }

    /** Box in frame pixels; keypoints stay relative to the image of the given width they came from. */
    private record Face(RectF box, List<NormalizedKeypoint> keypoints, int width) {}

    private Face findFace(Bitmap frame) {
        Face face = largestFace(frame, 0, 0);
        if (face != null) {
            return face;
        }
        // The short-range detector misses faces that are small in the frame (a video call on a
        // shared screen), so search again in overlapping squares, large ones first.
        int shortSide = Math.min(frame.getWidth(), frame.getHeight());
        for (int side = shortSide; face == null && side >= shortSide / 2; side /= 2) {
            for (int top : starts(frame.getHeight(), side)) {
                for (int left : starts(frame.getWidth(), side)) {
                    Bitmap tile = Bitmap.createBitmap(frame, left, top, side, side);
                    Face found = largestFace(tile, left, top);
                    if (tile != frame) {
                        tile.recycle();
                    }
                    if (found != null && (face == null || area(found.box) > area(face.box))) {
                        face = found;
                    }
                }
            }
        }
        return face == null ? null : refine(frame, face);
    }

    /** Detects again close around a face found in a tile, for a tighter box and steadier keypoints. */
    private Face refine(Bitmap frame, Face face) {
        int side = Math.min(Math.round(2 * Math.max(face.box.width(), face.box.height())),
                Math.min(frame.getWidth(), frame.getHeight()));
        int left = Math.max(0, Math.min(Math.round(face.box.centerX() - side / 2f), frame.getWidth() - side));
        int top = Math.max(0, Math.min(Math.round(face.box.centerY() - side / 2f), frame.getHeight() - side));
        Bitmap close = Bitmap.createBitmap(frame, left, top, side, side);
        Face better = largestFace(close, left, top);
        if (close != frame) {
            close.recycle();
        }
        return better == null ? face : better;
    }

    /** Tile origins with at least half overlap, the last one flush with the far edge. */
    private static int[] starts(int length, int side) {
        int count = (int) Math.ceil((length - side) / (side / 2.0)) + 1;
        int[] result = new int[count];
        for (int i = 1; i < count; i++) {
            result[i] = Math.round((float) i * (length - side) / (count - 1));
        }
        return result;
    }

    private static float area(RectF box) {
        return box.width() * box.height();
    }

    private Face largestFace(Bitmap bitmap, int left, int top) {
        // Closing the MPImage would recycle the bitmap, which the caller still owns.
        MPImage image = new BitmapImageBuilder(bitmap).build();
        Detection found = detector.detect(image).detections().stream()
                .max(Comparator.comparingDouble(d -> area(d.boundingBox())))
                .orElse(null);
        if (found == null) {
            return null;
        }
        RectF box = new RectF(found.boundingBox());
        box.offset(left, top);
        return new Face(box, found.keypoints().orElse(List.of()), bitmap.getWidth());
    }

    private boolean isFrontal(List<NormalizedKeypoint> points, int width) {
        if (points.size() < 3) {
            return false;
        }
        float left = points.get(0).x(), right = points.get(1).x(), nose = points.get(2).x();
        return Math.abs(nose - (left + right) / 2) / Math.max(Math.abs(right - left), 1f / width) < 0.30f;
    }

    private static Rect cropSquare(Bitmap frame, RectF face) {
        int side = Math.max(1, Math.round(1.3f * Math.max(face.width(), face.height())));
        int left = Math.round(face.centerX() - side / 2f);
        int top = Math.round(face.centerY() - side / 2f);
        if (side <= Math.min(frame.getWidth(), frame.getHeight())) {
            left = Math.max(0, Math.min(left, frame.getWidth() - side));
            top = Math.max(0, Math.min(top, frame.getHeight() - side));
        }
        return new Rect(left, top, left + side, top + side);
    }

    /** The crop square as fractions of the upright frame: left, top, right, bottom. */
    private static JSONArray cropBox(Bitmap frame, RectF face) throws Exception {
        Rect square = cropSquare(frame, face);
        double width = frame.getWidth(), height = frame.getHeight();
        return new JSONArray().put(square.left / width).put(square.top / height)
                .put(square.right / width).put(square.bottom / height);
    }

    private void fillInput(Bitmap frame, RectF face) {
        Rect square = cropSquare(frame, face);
        int side = square.width(), left = square.left, top = square.top;
        Bitmap crop = Bitmap.createBitmap(SIZE, SIZE, Bitmap.Config.ARGB_8888);
        try {
            Canvas canvas = new Canvas(crop);
            canvas.drawColor(Color.BLACK);
            canvas.scale((float) SIZE / side, (float) SIZE / side);
            canvas.drawBitmap(frame, -left, -top, new Paint(Paint.FILTER_BITMAP_FLAG));
            crop.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE);
        } finally {
            crop.recycle();
        }
        tensor.clear();
        for (int channel = 0; channel < 3; channel++) {
            int shift = 16 - channel * 8;
            for (int pixel : pixels) {
                tensor.put((((pixel >> shift) & 255) / 255f - MEAN[channel]) / STD[channel]);
            }
        }
        tensor.flip();
    }

    private JSONObject response(String status, double score, long started) throws Exception {
        return new JSONObject().put("status", status).put("score", Double.isNaN(score) ? JSONObject.NULL : score)
                .put("threshold", 0.5).put("processing_ms", SystemClock.elapsedRealtime() - started);
    }
}
