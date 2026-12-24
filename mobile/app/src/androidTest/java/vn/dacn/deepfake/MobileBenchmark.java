package vn.dacn.deepfake;

import android.app.Activity;
import android.app.Instrumentation;
import android.os.Bundle;
import android.os.SystemClock;
import java.io.File;
import java.nio.file.Files;
import java.util.Arrays;
import org.json.JSONObject;

/** Benchmarks the on-device analyzer with JPEGs placed in the app cache. */
public final class MobileBenchmark extends Instrumentation {
    @Override
    public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        start();
    }

    @Override
    public void onStart() {
        Bundle output = new Bundle();
        try {
            File cache = getTargetContext().getCacheDir();
            byte[] real = Files.readAllBytes(new File(cache, "real.jpg").toPath());
            byte[] fake = Files.readAllBytes(new File(cache, "fake.jpg").toPath());
            FrameAnalyzer local = LocalFrameAnalyzer.forContext(getTargetContext());
            output.putString("on_device", measure(local, real, fake).toString());
            // Screen captures where the face covers only a small corner of the frame.
            for (String name : new String[]{"screen_real.jpg", "screen_fake.jpg"}) {
                File screen = new File(cache, name);
                if (screen.exists()) {
                    JSONObject result = local.predict(Files.readAllBytes(screen.toPath()), 0);
                    output.putString(name, result.toString());
                    if (!"scored".equals(result.optString("status")) || result.optJSONArray("box") == null) {
                        throw new IllegalStateException("Bỏ sót mặt nhỏ: " + name + " " + result);
                    }
                }
            }
            finish(Activity.RESULT_OK, output);
        } catch (Exception | LinkageError error) {
            output.putString("error", android.util.Log.getStackTraceString(error));
            finish(Activity.RESULT_CANCELED, output);
        }
    }

    private JSONObject measure(FrameAnalyzer analyzer, byte[] real, byte[] fake) throws Exception {
        analyzer.predict(real, 0);
        analyzer.predict(fake, 0);
        long[] elapsed = new long[12];
        double realScore = 0;
        double fakeScore = 0;
        for (int i = 0; i < elapsed.length; i++) {
            long started = SystemClock.elapsedRealtime();
            JSONObject result = analyzer.predict(i % 2 == 0 ? real : fake, 0);
            elapsed[i] = SystemClock.elapsedRealtime() - started;
            if (!"scored".equals(result.optString("status"))) {
                throw new IllegalStateException("Mẫu chưa chấm được: " + result);
            }
            if (i % 2 == 0) {
                realScore = result.getDouble("score");
            } else {
                fakeScore = result.getDouble("score");
            }
        }
        Arrays.sort(elapsed);
        return new JSONObject()
                .put("median_ms", (elapsed[5] + elapsed[6]) / 2.0)
                .put("sample_count", elapsed.length)
                .put("real_score", realScore)
                .put("fake_score", fakeScore);
    }
}
