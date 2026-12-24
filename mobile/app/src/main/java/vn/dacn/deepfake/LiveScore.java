package vn.dacn.deepfake;

import java.util.ArrayDeque;
import org.json.JSONObject;

final class LiveScore {
    private static final long WINDOW_MS = 3000;
    private static final int MIN_SAMPLES = 3;
    private static final long MIN_SAMPLE_SPAN_MS = 500;
    private static final long CONFIRM_MS = 900;
    private static final long FACE_GRACE_MS = 800;
    private static final long MAX_SAMPLE_GAP_MS = 1500;
    private static final long MAX_UNSUPPORTED_MS = 1500;
    private static final double THRESHOLD_MARGIN = 0.10;
    private final ArrayDeque<Sample> scores = new ArrayDeque<>();
    private Verdict verdict = Verdict.WAITING;
    private Verdict candidate = Verdict.WAITING;
    private long candidateSince;
    private long lastSupportAt;

    Result apply(JSONObject frame, long capturedAt, long now) {
        String status = frame.optString("status");
        double score = frame.optDouble("score");
        if (!"scored".equals(status) || !Double.isFinite(score) || score < 0 || score > 1
                || now - capturedAt > MAX_SAMPLE_GAP_MS) {
            candidate = Verdict.WAITING;
            if (!scores.isEmpty() && now - scores.getLast().capturedAt <= FACE_GRACE_MS) {
                return verdict == Verdict.WAITING ? Result.waiting("Đang xác nhận") : result(Double.NaN);
            }
            clear();
            String message = switch (status) {
                case "busy" -> "Máy tính đang bận";
                case "face_turned" -> "Hãy nhìn thẳng";
                case "no_face" -> "Chưa thấy khuôn mặt";
                default -> "Không đủ dữ liệu";
            };
            return Result.waiting(message);
        }

        if (!scores.isEmpty() && capturedAt - scores.getLast().capturedAt > MAX_SAMPLE_GAP_MS) {
            clear();
        }
        scores.addLast(new Sample(capturedAt, score));
        while (scores.getFirst().capturedAt < now - WINDOW_MS) {
            scores.removeFirst();
        }
        if (scores.size() < MIN_SAMPLES || capturedAt - scores.getFirst().capturedAt < MIN_SAMPLE_SPAN_MS) {
            return Result.waiting("Đang thu thập dữ liệu");
        }

        double[] sorted = scores.stream().mapToDouble(sample -> sample.score).sorted().toArray();
        int middle = sorted.length / 2;
        double median = sorted.length % 2 == 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
        double threshold = frame.optDouble("threshold", 0.5);
        Verdict evidence = median >= threshold + THRESHOLD_MARGIN ? Verdict.SUSPECT
                : median <= threshold - THRESHOLD_MARGIN ? Verdict.CLEAR : Verdict.UNCERTAIN;

        if (evidence != candidate) {
            candidate = evidence;
            candidateSince = capturedAt;
        }
        if (evidence == verdict || capturedAt - candidateSince >= CONFIRM_MS) {
            verdict = evidence;
            lastSupportAt = capturedAt;
        } else if ((verdict == Verdict.CLEAR || verdict == Verdict.SUSPECT)
                && capturedAt - lastSupportAt >= MAX_UNSUPPORTED_MS) {
            verdict = Verdict.UNCERTAIN;
        }
        if (verdict == Verdict.WAITING) {
            return Result.waiting("Đang xác nhận");
        }
        // Khi đang xác nhận sự thay đổi, không gắn điểm mới với kết luận trước đó.
        return result(evidence == verdict ? median : Double.NaN);
    }

    private Result result(double score) {
        return new Result(verdict.label, score, verdict);
    }

    void clear() {
        scores.clear();
        verdict = Verdict.WAITING;
        candidate = Verdict.WAITING;
    }

    enum Verdict {
        WAITING("Đang xác nhận"),
        CLEAR("Chưa thấy dấu hiệu"),
        SUSPECT("Nghi giả"),
        UNCERTAIN("Chưa thể kết luận");

        final String label;

        Verdict(String label) {
            this.label = label;
        }
    }

    private static final class Sample {
        final long capturedAt;
        final double score;

        Sample(long capturedAt, double score) {
            this.capturedAt = capturedAt;
            this.score = score;
        }
    }

    static final class Result {
        final String label;
        final double score;
        final Verdict verdict;

        private Result(String label, double score, Verdict verdict) {
            this.label = label;
            this.score = score;
            this.verdict = verdict;
        }

        static Result waiting(String label) {
            return new Result(label, Double.NaN, Verdict.WAITING);
        }
    }
}
