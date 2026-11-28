package net.kuisec.r8c.rec;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * 交通灯候选区域评分与去重纯 Java 计算模块（便于离线单元测试与阈值调优）。
 */
public final class TrafficLightScorer {

    public static final String LABEL_RED = "RedLight";
    public static final String LABEL_YELLOW = "YellowLight";
    public static final String LABEL_GREEN = "GreenLight";

    static final double MIN_ASPECT_RATIO = 0.50;
    static final double MIN_CIRCULARITY = 0.42;
    static final double MIN_SOLIDITY = 0.72;
    static final double MIN_EXTENT = 0.45;
    static final double MIN_EMIT_CONFIDENCE = 0.35;
    static final double NMS_IOU_THRESHOLD = 0.35;

    private TrafficLightScorer() {
    }

    /**
     * 根据几何圆度、亮度饱和度与灯盒暗背景对比度计算候选灯盘置信度 [0, 0.99]。
     * 不满足圆形灯盘基本几何约束（如细长数码管笔划、空心数字、大面积墙面）时返回 0。
     */
    public static float scoreCandidate(
            double area,
            double imageArea,
            double width,
            double height,
            double perimeter,
            double hullArea,
            double lampMeanV,
            double effectiveMeanS,
            double surroundDarkRatio,
            double surroundMeanV
    ) {
        if (area <= 0 || imageArea <= 0 || width <= 0 || height <= 0 || perimeter <= 0 || hullArea <= 0) {
            return 0f;
        }
        double areaRatio = area / imageArea;
        if (area < 36.0 || areaRatio < 0.00015 || areaRatio > 0.18) {
            return 0f;
        }

        double aspect = Math.min(width, height) / Math.max(width, height);
        if (aspect < MIN_ASPECT_RATIO) {
            return 0f;
        }

        double circularity = Math.min(1.0, (4.0 * Math.PI * area) / (perimeter * perimeter));
        if (circularity < MIN_CIRCULARITY) {
            return 0f;
        }

        double solidity = Math.min(1.0, area / hullArea);
        if (solidity < MIN_SOLIDITY) {
            return 0f;
        }

        double extent = area / (width * height);
        if (extent < MIN_EXTENT) {
            return 0f;
        }

        double shapeScore =
                0.42 * clamp01((circularity - 0.42) / 0.44)
                        + 0.30 * clamp01((solidity - 0.72) / 0.24)
                        + 0.28 * clamp01((aspect - 0.50) / 0.42);

        double brightnessScore = clamp01((lampMeanV - 90.0) / 145.0);
        double saturationScore = clamp01((effectiveMeanS - 55.0) / 160.0);
        double intensityScore = 0.62 * brightnessScore + 0.38 * saturationScore;

        double contrastDelta = Math.max(0.0, lampMeanV - surroundMeanV);
        double contextScore =
                0.55 * clamp01(surroundDarkRatio / 0.50)
                        + 0.45 * clamp01(contrastDelta / 105.0);

        double rawScore = 0.44 * shapeScore + 0.36 * intensityScore + 0.20 * contextScore;

        // 过暗区域（未点亮的哑光色块）降权，防止压过高亮 LED
        if (lampMeanV < 125.0) {
            rawScore *= 0.75;
        }
        // 极小噪点轻微降权
        if (areaRatio < 0.00045) {
            rawScore *= 0.88;
        }

        double clamped = Math.max(0.0, Math.min(0.99, rawScore));
        return clamped >= MIN_EMIT_CONFIDENCE ? (float) clamped : 0f;
    }

    /**
     * 对候选框执行跨类别非极大值抑制（NMS），按置信度降序返回。
     */
    public static List<ScoredBox> applyNms(List<ScoredBox> candidates) {
        if (candidates == null || candidates.isEmpty()) {
            return new ArrayList<>();
        }
        List<ScoredBox> sorted = new ArrayList<>(candidates);
        sorted.sort(Comparator.comparingDouble((ScoredBox b) -> b.confidence).reversed());

        List<ScoredBox> kept = new ArrayList<>();
        for (ScoredBox cand : sorted) {
            boolean suppressed = false;
            for (ScoredBox existing : kept) {
                if (computeIoU(cand, existing) > NMS_IOU_THRESHOLD) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) {
                kept.add(cand);
            }
        }
        return kept;
    }

    public static double computeIoU(ScoredBox a, ScoredBox b) {
        int interLeft = Math.max(a.x1, b.x1);
        int interTop = Math.max(a.y1, b.y1);
        int interRight = Math.min(a.x2, b.x2);
        int interBottom = Math.min(a.y2, b.y2);
        int interW = Math.max(0, interRight - interLeft);
        int interH = Math.max(0, interBottom - interTop);
        double interArea = (double) interW * interH;
        if (interArea <= 0.0) {
            return 0.0;
        }
        double areaA = (double) Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
        double areaB = (double) Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
        double union = areaA + areaB - interArea;
        return union > 0.0 ? interArea / union : 0.0;
    }

    private static double clamp01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }

    public static final class ScoredBox {
        public final String label;
        public final float confidence;
        public final int x1;
        public final int y1;
        public final int x2;
        public final int y2;

        public ScoredBox(String label, float confidence, int x1, int y1, int x2, int y2) {
            this.label = label;
            this.confidence = confidence;
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
        }
    }
}
