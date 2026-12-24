package vn.dacn.deepfake;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;
import org.json.JSONArray;

/** Draws the analysed face area and its verdict. The box is given in fractions of the analysed frame. */
final class FaceBox extends View {
    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float density;
    private RectF box;
    private String label = "";
    private int color;
    private int frameWidth;
    private int frameHeight;

    FaceBox(Context context) {
        super(context);
        density = getResources().getDisplayMetrics().density;
    }

    /** Size in screen pixels of the captured frame; without it the frame fills this view. */
    void setFrameSize(int width, int height) {
        frameWidth = width;
        frameHeight = height;
    }

    void show(JSONArray face, LiveScore.Result result, boolean mirrored) {
        if (face == null) {
            clear();
            return;
        }
        float left = (float) face.optDouble(0), right = (float) face.optDouble(2);
        box = new RectF(mirrored ? 1 - right : left, (float) face.optDouble(1),
                mirrored ? 1 - left : right, (float) face.optDouble(3));
        color = switch (result.verdict) {
            case CLEAR -> 0xff6de6d0;
            case SUSPECT -> 0xffff6b57;
            case UNCERTAIN -> 0xffffd18a;
            case WAITING -> 0xffc3d0d6;
        };
        label = result.label;
        invalidate();
    }

    void clear() {
        box = null;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        if (box == null) {
            return;
        }
        int width = frameWidth > 0 ? frameWidth : getWidth();
        int height = frameHeight > 0 ? frameHeight : getHeight();
        int[] origin = new int[2];
        if (frameWidth > 0) {
            getLocationOnScreen(origin);
        }
        float stroke = 3 * density;
        RectF area = new RectF(box.left * width, box.top * height, box.right * width, box.bottom * height);
        area.offset(-origin[0], -origin[1]);
        // The stroke sits wholly outside the model's crop, so a screen capture cannot feed it back.
        area.inset(-stroke, -stroke);
        paint.setStyle(Paint.Style.STROKE);
        paint.setStrokeWidth(stroke);
        paint.setColor(color);
        canvas.drawRect(area, paint);

        paint.setStyle(Paint.Style.FILL);
        paint.setTextSize(14 * density);
        float textHeight = 22 * density;
        float top = area.top - textHeight - stroke;
        if (top < 0) {
            top = area.bottom + stroke;
        }
        top = Math.min(top, getHeight() - textHeight);
        float left = Math.max(0, Math.min(area.left, getWidth() - paint.measureText(label) - 12 * density));
        canvas.drawRect(left, top, left + paint.measureText(label) + 12 * density, top + textHeight, paint);
        paint.setColor(0xff0c151d);
        canvas.drawText(label, left + 6 * density, top + 16 * density, paint);
    }
}
