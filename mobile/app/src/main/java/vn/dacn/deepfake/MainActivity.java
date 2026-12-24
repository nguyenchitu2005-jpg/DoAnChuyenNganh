package vn.dacn.deepfake;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.graphics.YuvImage;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.graphics.drawable.StateListDrawable;
import android.hardware.Camera;
import android.media.projection.MediaProjectionManager;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.Settings;
import android.view.Gravity;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.ByteArrayOutputStream;
import java.util.Comparator;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import org.json.JSONObject;

@SuppressWarnings("deprecation")
public final class MainActivity extends Activity implements SurfaceHolder.Callback {
    private static final int CAMERA_PERMISSION = 1;
    private static final int SCREEN_PERMISSION = 2;
    private static final long SAMPLE_INTERVAL_MS = 200;
    private static final int BACKGROUND = 0xff0c151d;
    private static final int CARD = 0xff14232e;
    private static final int BORDER = 0xff304551;
    private static final int INK = 0xffedf5f7;
    private static final int MUTED = 0xff9fb5c0;
    private static final int RED = 0xffffa191;
    private static final int GREEN = 0xff6de6d0;

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final AtomicBoolean sending = new AtomicBoolean();
    private TextView connection;
    private TextView verdict;
    private TextView metrics;
    private Button start;
    private Button capture;
    private FrameLayout preview;
    private SurfaceView surface;
    private FaceBox faceBox;
    private boolean frontCamera;
    private View cameraPlaceholder;
    private View connectionDot;
    private SurfaceHolder holder;
    private Camera camera;
    private int previewWidth;
    private int previewHeight;
    private FrameAnalyzer activeAnalyzer;
    private LiveScore live;
    private long lastSent;
    private int session;
    private final BroadcastReceiver screenState = new BroadcastReceiver() {
        @Override public void onReceive(Context context, Intent intent) {
            updateCaptureButton();
        }
    };

    @Override
    public void onCreate(Bundle state) {
        super.onCreate(state);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setClipToPadding(false);
        scroll.setBackgroundColor(BACKGROUND);
        scroll.setOnApplyWindowInsetsListener((view, insets) -> {
            if (android.os.Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars());
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            } else {
                view.setPadding(insets.getSystemWindowInsetLeft(), insets.getSystemWindowInsetTop(),
                        insets.getSystemWindowInsetRight(), insets.getSystemWindowInsetBottom());
            }
            return insets;
        });
        LinearLayout screen = column();
        screen.setPadding(dp(18), dp(14), dp(18), dp(16));
        screen.setFocusableInTouchMode(true);
        scroll.addView(screen, new FrameLayout.LayoutParams(-1, -2));

        LinearLayout header = new LinearLayout(this);
        header.setGravity(Gravity.CENTER_VERTICAL);
        ImageView mark = new ImageView(this);
        mark.setImageResource(R.drawable.ic_deepfake);
        header.addView(mark, new LinearLayout.LayoutParams(dp(42), dp(42)));
        TextView title = heading("Kiểm tra deepfake", 24);
        LinearLayout.LayoutParams titleSize = new LinearLayout.LayoutParams(0, -2, 1);
        titleSize.setMarginStart(dp(12));
        header.addView(title, titleSize);
        screen.addView(header);

        preview = new FrameLayout(this);
        preview.setBackground(panel(0xff0e1c26, BORDER, 22));
        preview.setMinimumHeight(dp(226));
        preview.setClipToOutline(true);
        preview.addOnLayoutChangeListener((view, l, t, r, b, oldL, oldT, oldR, oldB) -> {
            if (camera != null && (r - l != oldR - oldL || b - t != oldB - oldT)) {
                resizePreview();
            }
        });
        surface = new SurfaceView(this);
        surface.getHolder().addCallback(this);
        preview.addView(surface, new FrameLayout.LayoutParams(1, 1, Gravity.CENTER));
        faceBox = new FaceBox(this);
        preview.addView(faceBox, new FrameLayout.LayoutParams(1, 1, Gravity.CENTER));
        LinearLayout empty = column();
        empty.setGravity(Gravity.CENTER);
        ImageView cameraMark = new ImageView(this);
        cameraMark.setImageResource(R.drawable.ic_deepfake);
        empty.addView(cameraMark, new LinearLayout.LayoutParams(dp(52), dp(52)));
        TextView emptyTitle = heading("Camera đang tắt", 17);
        emptyTitle.setGravity(Gravity.CENTER);
        addBelow(empty, emptyTitle, 10);
        cameraPlaceholder = empty;
        preview.addView(empty, new FrameLayout.LayoutParams(-1, -2, Gravity.CENTER));
        LinearLayout.LayoutParams previewSize = new LinearLayout.LayoutParams(-1, -2, 1);
        previewSize.topMargin = dp(14);
        screen.addView(preview, previewSize);

        LinearLayout actions = new LinearLayout(this);
        start = action("Bật camera", true, view -> toggleCamera());
        capture = action("Chia sẻ màn hình", false, view -> {
            if (ScreenAnalysisService.isRunning()) {
                stopService(new Intent(this, ScreenAnalysisService.class));
                showConnection("Đã dừng chia sẻ màn hình", MUTED);
            } else {
                requestScreen();
            }
        });
        actions.addView(start, new LinearLayout.LayoutParams(0, -1, 1));
        LinearLayout.LayoutParams captureSize = new LinearLayout.LayoutParams(0, -1, 1);
        captureSize.setMarginStart(dp(10));
        actions.addView(capture, captureSize);
        LinearLayout.LayoutParams actionSize = new LinearLayout.LayoutParams(-1, dp(54));
        actionSize.topMargin = dp(12);
        screen.addView(actions, actionSize);

        addBelow(screen, resultCard(), 12);
        addBelow(screen, statusCard(), 12);
        setContentView(scroll);
        screen.requestFocus();
    }

    private LinearLayout resultCard() {
        LinearLayout card = card();
        card.addView(label("Kết quả camera", 13, MUTED));
        verdict = heading("Không đủ dữ liệu", 22);
        addBelow(card, verdict, 3);
        metrics = label("", 13, MUTED);
        metrics.setVisibility(View.GONE);
        addBelow(card, metrics, 4);
        return card;
    }

    private LinearLayout statusCard() {
        LinearLayout card = card();
        LinearLayout status = new LinearLayout(this);
        status.setGravity(Gravity.CENTER_VERTICAL);
        connectionDot = new View(this);
        LinearLayout.LayoutParams dotSize = new LinearLayout.LayoutParams(dp(7), dp(7));
        dotSize.setMarginEnd(dp(8));
        status.addView(connectionDot, dotSize);
        connection = label("", 13, MUTED);
        connection.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        status.addView(connection, new LinearLayout.LayoutParams(0, -2, 1));
        card.addView(status);
        boolean hasModel = LocalFrameAnalyzer.available(this);
        start.setEnabled(hasModel);
        capture.setEnabled(hasModel);
        showConnection(hasModel ? "Mô hình trên thiết bị · dùng offline" : "Bản cài thiếu mô hình",
                hasModel ? MUTED : RED);
        return card;
    }

    private void requestScreen() {
        if (!Settings.canDrawOverlays(this)) {
            new AlertDialog.Builder(this)
                    .setMessage("Cấp quyền hiển thị trên ứng dụng khác để thấy nhãn nghi giả trong cuộc gọi.")
                    .setNegativeButton("Hủy", null)
                    .setPositiveButton("Mở cài đặt", (dialog, which) -> startActivity(
                            new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                                    Uri.parse("package:" + getPackageName()))))
                    .show();
            return;
        }
        new AlertDialog.Builder(this)
                .setTitle("Phân tích màn hình")
                .setMessage("Ảnh được xử lý ngay trên điện thoại. "
                        + "Hãy chọn riêng ứng dụng gọi video nếu có và chỉ thử khi người trong cuộc gọi đồng ý.")
                .setNegativeButton("Hủy", null)
                .setPositiveButton("Chọn màn hình", (dialog, which) -> {
                    if (activeAnalyzer != null) {
                        stopCamera();
                    }
                    stopService(new Intent(this, ScreenAnalysisService.class));
                    MediaProjectionManager manager = getSystemService(MediaProjectionManager.class);
                    startActivityForResult(manager.createScreenCaptureIntent(), SCREEN_PERMISSION);
                })
                .show();
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == SCREEN_PERMISSION && result == RESULT_OK && data != null) {
            Intent service = new Intent(this, ScreenAnalysisService.class)
                    .putExtra(ScreenAnalysisService.PERMISSION, data);
            startForegroundService(service);
            showConnection("Đã yêu cầu chia sẻ màn hình", MUTED);
        }
    }

    private void toggleCamera() {
        if (activeAnalyzer != null) {
            stopCamera();
            return;
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION);
            return;
        }
        stopService(new Intent(this, ScreenAnalysisService.class));
        activeAnalyzer = LocalFrameAnalyzer.forContext(this);
        live = new LiveScore();
        session++;
        lastSent = 0;
        start.setText("Tắt camera");
        showVerdict("Không đủ dữ liệu", INK, "");
        showConnection("Đang chạy mô hình trên thiết bị…", MUTED);
        openCamera();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grants) {
        super.onRequestPermissionsResult(requestCode, permissions, grants);
        if (requestCode == CAMERA_PERMISSION) {
            if (grants.length > 0 && grants[0] == PackageManager.PERMISSION_GRANTED) {
                toggleCamera();
            } else {
                showConnection("Cần quyền camera để lấy khung hình", RED);
            }
        }
    }

    private void openCamera() {
        if (activeAnalyzer == null || holder == null || camera != null) {
            return;
        }
        try {
            int count = Camera.getNumberOfCameras();
            if (count == 0) {
                throw new IllegalStateException("Thiết bị không có camera");
            }
            Camera.CameraInfo info = new Camera.CameraInfo();
            int id = 0;
            for (int index = 0; index < count; index++) {
                Camera.getCameraInfo(index, info);
                if (info.facing == Camera.CameraInfo.CAMERA_FACING_FRONT) {
                    id = index;
                    break;
                }
            }
            Camera.getCameraInfo(id, info);
            boolean front = info.facing == Camera.CameraInfo.CAMERA_FACING_FRONT;
            int displayRotation = getWindowManager().getDefaultDisplay().getRotation() * 90;
            int rotation = (info.orientation + (front ? displayRotation : -displayRotation) + 360) % 360;
            frontCamera = front;
            camera = Camera.open(id);
            Camera.Parameters parameters = camera.getParameters();
            Camera.Size size = parameters.getSupportedPreviewSizes().stream()
                    .filter(option -> Math.max(option.width, option.height) <= 960)
                    .max(Comparator.comparingInt(option -> option.width * option.height))
                    .orElse(parameters.getPreviewSize());
            parameters.setPreviewSize(size.width, size.height);
            parameters.setPreviewFormat(ImageFormat.NV21);
            camera.setParameters(parameters);
            camera.setDisplayOrientation(front ? (360 - rotation) % 360 : rotation);
            camera.setPreviewDisplay(holder);
            boolean portrait = rotation % 180 != 0;
            previewWidth = portrait ? size.height : size.width;
            previewHeight = portrait ? size.width : size.height;
            resizePreview();
            camera.setPreviewCallback((data, source) -> sendFrame(data, size, rotation));
            camera.startPreview();
            cameraPlaceholder.setVisibility(View.GONE);
        } catch (Exception error) {
            stopCamera();
            showConnection("Không mở được camera · " + error.getMessage(), RED);
        }
    }

    private void resizePreview() {
        float scale = Math.min((float) preview.getWidth() / previewWidth,
                (float) preview.getHeight() / previewHeight);
        FrameLayout.LayoutParams fit = new FrameLayout.LayoutParams(
                Math.max(1, (int) (scale * previewWidth)),
                Math.max(1, (int) (scale * previewHeight)), Gravity.CENTER);
        surface.setLayoutParams(fit);
        faceBox.setLayoutParams(new FrameLayout.LayoutParams(fit));
    }

    private void sendFrame(byte[] data, Camera.Size size, int rotation) {
        long capturedAt = SystemClock.elapsedRealtime();
        if (data == null || activeAnalyzer == null || capturedAt - lastSent < SAMPLE_INTERVAL_MS
                || !sending.compareAndSet(false, true)) {
            return;
        }
        lastSent = capturedAt;
        int currentSession = session;
        LiveScore window = live;
        FrameAnalyzer analyzer = activeAnalyzer;
        byte[] frame = data.clone();
        worker.execute(() -> {
            try {
                ByteArrayOutputStream jpeg = new ByteArrayOutputStream();
                YuvImage image = new YuvImage(frame, ImageFormat.NV21, size.width, size.height, null);
                if (!image.compressToJpeg(new Rect(0, 0, size.width, size.height), 78, jpeg)) {
                    throw new IllegalStateException("Không nén được ảnh");
                }
                JSONObject response = analyzer.predict(jpeg.toByteArray(), rotation);
                long now = SystemClock.elapsedRealtime();
                LiveScore.Result result = window.apply(response, capturedAt, now);
                runOnUiThread(() -> {
                    if (session == currentSession) {
                        showScore(result, response, now - capturedAt);
                    }
                });
            } catch (Exception | LinkageError error) {
                window.clear();
                runOnUiThread(() -> {
                    if (session == currentSession) {
                        showConnection("Lỗi xử lý trên thiết bị · " + error.getMessage(), RED);
                        showVerdict("Không đủ dữ liệu", INK, "");
                        faceBox.clear();
                    }
                });
            } finally {
                sending.set(false);
            }
        });
    }

    private void showScore(LiveScore.Result result, JSONObject response, long elapsed) {
        showConnection("Đang xử lý trên điện thoại", GREEN);
        int color = switch (result.verdict) {
            case CLEAR -> GREEN;
            case SUSPECT -> RED;
            case UNCERTAIN -> 0xffffd18a;
            case WAITING -> INK;
        };
        String score = Double.isNaN(result.score) ? "" : String.format(
                Locale.forLanguageTag("vi"), "%.1f/100 điểm nghi giả · ", result.score * 100);
        double modelTime = response.optDouble("processing_ms");
        String inference = Double.isNaN(modelTime) ? "" : " · Suy luận " + Math.round(modelTime) + " ms";
        faceBox.show(response.optJSONArray("box"), result, frontCamera);
        showVerdict(result.label, color, score + "Phản hồi " + elapsed + " ms" + inference);
    }

    private void showConnection(String message, int color) {
        if (!message.contentEquals(connection.getText()) || connection.getCurrentTextColor() != color) {
            connection.setText(message);
            connection.setTextColor(color);
            connectionDot.setBackground(panel(color, Color.TRANSPARENT, 4));
        }
    }

    private void showVerdict(String message, int color, String detail) {
        verdict.setText(message);
        verdict.setTextColor(color);
        metrics.setText(detail);
        metrics.setVisibility(detail.isEmpty() ? View.GONE : View.VISIBLE);
    }

    private void releaseCamera() {
        if (camera != null) {
            camera.setPreviewCallback(null);
            camera.stopPreview();
            camera.release();
            camera = null;
        }
        surface.setLayoutParams(new FrameLayout.LayoutParams(1, 1, Gravity.CENTER));
        cameraPlaceholder.setVisibility(View.VISIBLE);
        faceBox.clear();
    }

    private void stopCamera() {
        session++;
        activeAnalyzer = null;
        releaseCamera();
        start.setText("Bật camera");
        showConnection("Đã dừng phân tích", MUTED);
        showVerdict("Không đủ dữ liệu", INK, "");
    }

    @Override public void surfaceCreated(SurfaceHolder next) { holder = next; openCamera(); }
    @Override public void surfaceChanged(SurfaceHolder next, int format, int w, int h) { }
    @Override public void surfaceDestroyed(SurfaceHolder old) { holder = null; releaseCamera(); }

    @SuppressLint("UnspecifiedRegisterReceiverFlag") // no flag exists below API 33
    @Override
    protected void onStart() {
        super.onStart();
        IntentFilter filter = new IntentFilter(ScreenAnalysisService.STATE_CHANGED);
        if (android.os.Build.VERSION.SDK_INT >= 33) {
            registerReceiver(screenState, filter, Context.RECEIVER_NOT_EXPORTED);
        } else {
            registerReceiver(screenState, filter);
        }
        updateCaptureButton();
    }

    private void updateCaptureButton() {
        boolean sharing = ScreenAnalysisService.isRunning();
        capture.setText(sharing ? "Dừng chia sẻ" : "Chia sẻ màn hình");
    }

    @Override
    protected void onStop() {
        unregisterReceiver(screenState);
        if (activeAnalyzer != null) {
            stopCamera();
        }
        super.onStop();
    }

    @Override
    protected void onDestroy() {
        worker.shutdownNow();
        super.onDestroy();
    }

    private TextView label(String text, int size, int color) {
        TextView view = new TextView(this);
        view.setText(text);
        view.setTextSize(size);
        view.setTextColor(color);
        return view;
    }

    private TextView heading(String text, int size) {
        TextView view = label(text, size, INK);
        view.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        return view;
    }

    private LinearLayout column() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        return layout;
    }

    private LinearLayout card() {
        LinearLayout layout = column();
        layout.setBackground(panel(CARD, BORDER, 18));
        layout.setPadding(dp(14), dp(10), dp(14), dp(12));
        return layout;
    }

    private void addBelow(LinearLayout parent, View child, int margin) {
        LinearLayout.LayoutParams size = new LinearLayout.LayoutParams(-1, -2);
        size.topMargin = dp(margin);
        parent.addView(child, size);
    }

    private Button action(String title, boolean primary, View.OnClickListener listener) {
        Button button = new Button(this);
        button.setAllCaps(false);
        button.setText(title);
        button.setTextSize(14);
        button.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        button.setMinWidth(0);
        button.setPadding(dp(12), dp(4), dp(12), dp(4));
        button.setStateListAnimator(null);
        int enabled = android.R.attr.state_enabled;
        StateListDrawable background = new StateListDrawable();
        background.addState(new int[]{-enabled}, panel(0xff1b2b36, BORDER, 12));
        background.addState(new int[]{}, panel(primary ? GREEN : 0xff1b2d39,
                primary ? Color.TRANSPARENT : BORDER, 12));
        int ripple = primary ? 0x300c151d : 0x30ffffff;
        button.setBackground(new RippleDrawable(ColorStateList.valueOf(ripple), background, null));
        button.setTextColor(new ColorStateList(new int[][]{{-enabled}, {}},
                new int[]{MUTED, primary ? BACKGROUND : INK}));
        button.setOnClickListener(listener);
        return button;
    }

    private GradientDrawable panel(int fill, int stroke, int radius) {
        GradientDrawable background = new GradientDrawable();
        background.setColor(fill);
        background.setCornerRadius(dp(radius));
        if (stroke != Color.TRANSPARENT) {
            background.setStroke(dp(1), stroke);
        }
        return background;
    }

    private int dp(int pixels) { return Math.round(pixels * getResources().getDisplayMetrics().density); }
}
