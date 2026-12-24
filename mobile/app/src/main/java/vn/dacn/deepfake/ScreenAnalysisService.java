package vn.dacn.deepfake;

import android.app.Activity;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.drawable.GradientDrawable;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.IBinder;
import android.os.Looper;
import android.os.SystemClock;
import android.util.DisplayMetrics;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.TextView;
import android.widget.Toast;
import java.io.ByteArrayOutputStream;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.JSONObject;

public final class ScreenAnalysisService extends Service {
    static final String PERMISSION = "projection_permission";
    static final String STATE_CHANGED = "vn.dacn.deepfake.SCREEN_STATE_CHANGED";
    private static final String STOP = "vn.dacn.deepfake.STOP_SCREEN";
    private static final String CHANNEL = "screen_analysis";
    private static final int NOTIFICATION_ID = 1;
    private static final int MAX_CAPTURE_SIDE = 1600;
    private static final int SAMPLE_INTERVAL_MS = 200;
    private static boolean running;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean sending = new AtomicBoolean();
    private final LiveScore scores = new LiveScore();
    private volatile boolean stopped;
    private volatile int captureVersion;
    private boolean hidden;
    private FrameAnalyzer analyzer;
    private HandlerThread imageThread;
    private Handler imageHandler;
    private MediaProjection projection;
    private VirtualDisplay display;
    private ImageReader reader;
    private WindowManager windows;
    private TextView indicator;
    private FaceBox faceBox;
    private long lastSent;
    private int density;

    private final MediaProjection.Callback projectionEvents = new MediaProjection.Callback() {
        @Override public void onStop() { stopSelf(); }

        @Override
        public void onCapturedContentVisibilityChanged(boolean visible) {
            // Late results from frames captured before the app was left must not redraw the box.
            hidden = !visible;
            if (hidden) {
                captureVersion++;
                update(LiveScore.Result.waiting("Đang chờ ứng dụng được chia sẻ"));
                if (faceBox != null) {
                    faceBox.clear();
                }
            }
        }

        @Override
        public void onCapturedContentResize(int width, int height) {
            if (!stopped && width > 0 && height > 0) {
                imageHandler.post(() -> configureCapture(width, height));
            }
        }
    };

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent == null || STOP.equals(intent.getAction())) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (projection != null) {
            return START_NOT_STICKY;
        }
        try {
            startForeground(NOTIFICATION_ID, notification());
            Intent permission = Build.VERSION.SDK_INT >= 33
                    ? intent.getParcelableExtra(PERMISSION, Intent.class) : intent.getParcelableExtra(PERMISSION);
            analyzer = LocalFrameAnalyzer.forContext(this);
            MediaProjectionManager manager = getSystemService(MediaProjectionManager.class);
            projection = manager.getMediaProjection(Activity.RESULT_OK, permission);
            if (projection == null) {
                throw new IllegalStateException("Không còn quyền chia sẻ màn hình");
            }
            windows = getSystemService(WindowManager.class);
            showFaceBox();
            showIndicator();
            imageThread = new HandlerThread("screen-frames");
            imageThread.start();
            imageHandler = new Handler(imageThread.getLooper());
            DisplayMetrics metrics = getResources().getDisplayMetrics();
            density = metrics.densityDpi;
            Rect bounds;
            if (Build.VERSION.SDK_INT >= 30) {
                bounds = windows.getMaximumWindowMetrics().getBounds();
            } else {
                windows.getDefaultDisplay().getRealMetrics(metrics = new DisplayMetrics());
                bounds = new Rect(0, 0, metrics.widthPixels, metrics.heightPixels);
            }
            projection.registerCallback(projectionEvents, main);
            imageHandler.post(() -> configureCapture(bounds.width(), bounds.height()));
            setRunning(true);
        } catch (RuntimeException error) {
            Toast.makeText(this, "Không thể bắt đầu chia sẻ màn hình", Toast.LENGTH_SHORT).show();
            stopSelf();
        }
        return START_NOT_STICKY;
    }

    private void configureCapture(int sourceWidth, int sourceHeight) {
        if (stopped) {
            return;
        }
        float scale = Math.min(1f, (float) MAX_CAPTURE_SIDE / Math.max(sourceWidth, sourceHeight));
        int width = Math.max(1, Math.round(sourceWidth * scale));
        int height = Math.max(1, Math.round(sourceHeight * scale));
        if (reader != null && reader.getWidth() == width && reader.getHeight() == height) {
            return;
        }
        captureVersion++;
        main.post(() -> {
            if (faceBox != null) {
                // shortcut: assumes the captured app starts at the screen origin; a split-screen
                // or floating window needs its offset, which MediaProjection does not report.
                faceBox.setFrameSize(sourceWidth, sourceHeight);
                faceBox.clear();
            }
        });
        ImageReader next = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2);
        next.setOnImageAvailableListener(this::onFrame, imageHandler);
        try {
            if (display == null) {
                display = projection.createVirtualDisplay(
                        "Deepfake analysis", width, height, density, DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                        next.getSurface(), null, imageHandler);
                if (display == null) {
                    throw new IllegalStateException("Không mở được màn hình chia sẻ");
                }
            } else {
                display.resize(width, height, density);
                display.setSurface(next.getSurface());
            }
            if (reader != null) {
                reader.close();
            }
            reader = next;
        } catch (RuntimeException error) {
            next.close();
            main.post(this::stopSelf);
        }
    }

    private void onFrame(ImageReader source) {
        if (stopped || source != reader) {
            return;
        }
        long capturedAt = SystemClock.elapsedRealtime();
        try (Image image = source.acquireLatestImage()) {
            if (image == null || capturedAt - lastSent < SAMPLE_INTERVAL_MS || !sending.compareAndSet(false, true)) {
                return;
            }
            lastSent = capturedAt;
            int version = captureVersion;
            try {
                byte[] jpeg = encode(image);
                worker.execute(() -> analyze(jpeg, capturedAt, version));
            } catch (RuntimeException error) {
                sending.set(false);
                main.post(() -> update(LiveScore.Result.waiting("Không đọc được ảnh màn hình")));
            }
        }
    }

    private byte[] encode(Image image) {
        Image.Plane plane = image.getPlanes()[0];
        int strideWidth = plane.getRowStride() / plane.getPixelStride();
        Bitmap padded = Bitmap.createBitmap(strideWidth, image.getHeight(), Bitmap.Config.ARGB_8888);
        Bitmap cropped = padded;
        try {
            // Some devices omit the trailing padding of the last row in the plane buffer.
            java.nio.ByteBuffer pixels = plane.getBuffer();
            if (pixels.remaining() < padded.getByteCount()) {
                java.nio.ByteBuffer withPadding = java.nio.ByteBuffer.allocate(padded.getByteCount());
                withPadding.put(pixels);
                withPadding.rewind();
                pixels = withPadding;
            }
            padded.copyPixelsFromBuffer(pixels);
            cropped = Bitmap.createBitmap(padded, 0, 0, image.getWidth(), image.getHeight());
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            if (!cropped.compress(Bitmap.CompressFormat.JPEG, 78, output)) {
                throw new IllegalStateException("Không nén được ảnh màn hình");
            }
            return output.toByteArray();
        } finally {
            if (cropped != padded) {
                cropped.recycle();
            }
            padded.recycle();
        }
    }

    private int lastVersion = -1;

    private void analyze(byte[] jpeg, long capturedAt, int version) {
        try {
            if (version != lastVersion) {
                scores.clear();
                lastVersion = version;
            }
            JSONObject response = analyzer.predict(jpeg, 0);
            if (version == captureVersion) {
                LiveScore.Result result = scores.apply(response, capturedAt, SystemClock.elapsedRealtime());
                main.post(() -> {
                    if (hidden || version != captureVersion) {
                        return;
                    }
                    update(result);
                    if (faceBox != null) {
                        faceBox.show(response.optJSONArray("box"), result, false);
                    }
                });
            }
        } catch (Exception | LinkageError error) {
            scores.clear();
            main.post(() -> {
                update(LiveScore.Result.waiting("Lỗi xử lý trên thiết bị"));
                if (faceBox != null) {
                    faceBox.clear();
                }
            });
        } finally {
            sending.set(false);
        }
    }

    private Notification notification() {
        NotificationChannel channel = new NotificationChannel(CHANNEL, "Phân tích màn hình", NotificationManager.IMPORTANCE_LOW);
        getSystemService(NotificationManager.class).createNotificationChannel(channel);
        PendingIntent stop = PendingIntent.getService(this, 0, new Intent(this, getClass()).setAction(STOP),
                PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_menu_camera)
                .setContentTitle("Đang phân tích màn hình")
                .setContentText("Chạm Dừng để kết thúc chia sẻ")
                .setOngoing(true)
                .addAction(new Notification.Action.Builder(null, "Dừng", stop).build())
                .build();
    }

    private void showFaceBox() {
        FaceBox view = new FaceBox(this);
        WindowManager.LayoutParams params = new WindowManager.LayoutParams(
                -1, -1, WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                        | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                        | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT);
        // Android 12+ drops touches meant for the app below an overlay more opaque than this.
        params.alpha = 0.8f;
        if (Build.VERSION.SDK_INT >= 30) {
            params.setFitInsetsTypes(0);
            params.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
        }
        windows.addView(view, params);
        faceBox = view;
    }

    private void showIndicator() {
        TextView badge = new TextView(this);
        badge.setTextSize(14);
        badge.setTextColor(Color.WHITE);
        badge.setTypeface(android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.NORMAL));
        badge.setPadding(dp(12), dp(7), dp(12), dp(7));
        badge.setMinHeight(dp(48));
        badge.setGravity(Gravity.CENTER_VERTICAL);
        badge.setOnClickListener(view -> stopSelf());
        WindowManager.LayoutParams params = new WindowManager.LayoutParams(
                -2, -2, WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE, PixelFormat.TRANSLUCENT);
        params.gravity = Gravity.TOP | Gravity.END;
        params.x = dp(10);
        params.y = dp(60);
        windows.addView(badge, params);
        indicator = badge;
        update(LiveScore.Result.waiting("Đang chờ ảnh màn hình"));
    }

    private void update(LiveScore.Result result) {
        if (stopped || indicator == null) {
            return;
        }
        String detail = Double.isNaN(result.score) ? "" : String.format(
                Locale.forLanguageTag("vi"), " · %.1f/100", result.score * 100);
        String label = result.label + detail + "\nChạm để dừng";
        if (label.contentEquals(indicator.getText())) {
            return;
        }
        int fill = switch (result.verdict) {
            case CLEAR -> 0xff13443f;
            case SUSPECT -> 0xff762d26;
            case UNCERTAIN -> 0xff503919;
            case WAITING -> 0xff14232e;
        };
        int border = switch (result.verdict) {
            case CLEAR -> 0xff6de6d0;
            case SUSPECT -> 0xffffa191;
            case UNCERTAIN -> 0xffffd18a;
            case WAITING -> 0xff536a76;
        };
        GradientDrawable background = new GradientDrawable();
        background.setColor(fill);
        background.setStroke(dp(1), border);
        background.setCornerRadius(dp(12));
        indicator.setBackground(background);
        indicator.setText(label);
    }

    @Override
    public void onDestroy() {
        stopped = true;
        setRunning(false);
        if (indicator != null) {
            windows.removeView(indicator);
            indicator = null;
        }
        if (faceBox != null) {
            windows.removeView(faceBox);
            faceBox = null;
        }
        worker.shutdownNow();
        if (projection != null) {
            projection.unregisterCallback(projectionEvents);
        }
        if (imageHandler != null) {
            imageHandler.post(() -> {
                if (display != null) {
                    display.release();
                }
                if (reader != null) {
                    reader.close();
                }
                if (projection != null) {
                    projection.stop();
                }
            });
            imageThread.quitSafely();
        } else if (projection != null) {
            projection.stop();
        }
        stopForeground(STOP_FOREGROUND_REMOVE);
        super.onDestroy();
    }

    static boolean isRunning() {
        return running;
    }

    private void setRunning(boolean active) {
        running = active;
        sendBroadcast(new Intent(STATE_CHANGED).setPackage(getPackageName()));
    }

    @Override public IBinder onBind(Intent intent) { return null; }
    private int dp(int pixels) { return Math.round(pixels * getResources().getDisplayMetrics().density); }
}
