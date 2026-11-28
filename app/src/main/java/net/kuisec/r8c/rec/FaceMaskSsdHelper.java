package net.kuisec.r8c.rec;

import java.util.ArrayList;
import java.util.List;

/**
 * AIZOOTech FaceMaskDetection SSD 锚框生成与边界框解码（纯 Java 实现，支持单元测试）。
 */
public final class FaceMaskSsdHelper {

    public static final String LABEL_MASK = "face_mask";
    public static final String LABEL_NO_MASK = "no_mask";

    private static final int[] FEATURE_SIZES = {33, 17, 9, 5, 3};
    private static final double[][] ANCHOR_SIZES = {
            {0.04, 0.056},
            {0.08, 0.11},
            {0.16, 0.22},
            {0.32, 0.45},
            {0.64, 0.72}
    };
    private static final double[] ANCHOR_RATIOS = {1.0, 0.62, 0.42};
    private static final float[] VARIANCES = {0.1f, 0.1f, 0.2f, 0.2f};

    private FaceMaskSsdHelper() {
    }

    /**
     * 生成与 AIZOOTech anchor_generator.py 完全一致的 5972 个归一化锚框 [xmin, ymin, xmax, ymax]。
     */
    public static float[][] generateAnchors() {
        List<float[]> list = new ArrayList<>(5972);
        for (int idx = 0; idx < FEATURE_SIZES.length; idx++) {
            int fSize = FEATURE_SIZES[idx];
            double[] scales = ANCHOR_SIZES[idx];

            // 计算每个位置对应的 4 组偏移 [-w/2, -h/2, w/2, h/2]
            double[][] offsets = new double[scales.length + ANCHOR_RATIOS.length - 1][4];
            int k = 0;
            for (double s : scales) {
                double r = ANCHOR_RATIOS[0];
                double w = s * Math.sqrt(r);
                double h = s / Math.sqrt(r);
                offsets[k++] = new double[]{-w / 2.0, -h / 2.0, w / 2.0, h / 2.0};
            }
            for (int rIdx = 1; rIdx < ANCHOR_RATIOS.length; rIdx++) {
                double s1 = scales[0];
                double r = ANCHOR_RATIOS[rIdx];
                double w = s1 * Math.sqrt(r);
                double h = s1 / Math.sqrt(r);
                offsets[k++] = new double[]{-w / 2.0, -h / 2.0, w / 2.0, h / 2.0};
            }

            // 注意 meshgrid(cx, cy) 行优先遍历顺序：外层 y，内层 x
            for (int y = 0; y < fSize; y++) {
                double cy = (y + 0.5) / fSize;
                for (int x = 0; x < fSize; x++) {
                    double cx = (x + 0.5) / fSize;
                    for (double[] off : offsets) {
                        list.add(new float[]{
                                (float) (cx + off[0]),
                                (float) (cy + off[1]),
                                (float) (cx + off[2]),
                                (float) (cy + off[3])
                        });
                    }
                }
            }
        }
        return list.toArray(new float[0][]);
    }

    /**
     * 解码模型输出 loc (N*4) 与 cls (N*2) 并执行 NMS。
     */
    public static List<YoloPostProcessor.DetectionBox> decodeAndFilter(
            float[][] anchors,
            float[] locFlat,
            float[] clsFlat,
            int origW,
            int origH,
            float confThreshold,
            float iouThreshold
    ) {
        if (anchors == null || locFlat == null || clsFlat == null || origW <= 0 || origH <= 0) {
            return new ArrayList<>();
        }
        int n = Math.min(anchors.length, Math.min(locFlat.length / 4, clsFlat.length / 2));
        List<YoloPostProcessor.DetectionBox> raw = new ArrayList<>();

        for (int i = 0; i < n; i++) {
            float maskScore = clsFlat[i * 2];
            float noMaskScore = clsFlat[i * 2 + 1];
            boolean isMask = maskScore >= noMaskScore;
            float conf = isMask ? maskScore : noMaskScore;
            if (conf < confThreshold) {
                continue;
            }

            float[] a = anchors[i];
            double acx = (a[0] + a[2]) * 0.5;
            double acy = (a[1] + a[3]) * 0.5;
            double aw = a[2] - a[0];
            double ah = a[3] - a[1];

            double dx = locFlat[i * 4] * VARIANCES[0];
            double dy = locFlat[i * 4 + 1] * VARIANCES[1];
            double dw = locFlat[i * 4 + 2] * VARIANCES[2];
            double dh = locFlat[i * 4 + 3] * VARIANCES[3];

            double pcx = dx * aw + acx;
            double pcy = dy * ah + acy;
            double pw = Math.exp(dw) * aw;
            double ph = Math.exp(dh) * ah;

            int x1 = clampInt((int) Math.round((pcx - pw * 0.5) * origW), 0, origW);
            int y1 = clampInt((int) Math.round((pcy - ph * 0.5) * origH), 0, origH);
            int x2 = clampInt((int) Math.round((pcx + pw * 0.5) * origW), x1, origW);
            int y2 = clampInt((int) Math.round((pcy + ph * 0.5) * origH), y1, origH);
            if (x2 - x1 < 4 || y2 - y1 < 4) {
                continue;
            }

            raw.add(new YoloPostProcessor.DetectionBox(
                    isMask ? LABEL_MASK : LABEL_NO_MASK,
                    conf, x1, y1, x2, y2
            ));
        }

        return YoloPostProcessor.applyNms(raw, iouThreshold);
    }

    private static int clampInt(int v, int min, int max) {
        return Math.max(min, Math.min(max, v));
    }
}
