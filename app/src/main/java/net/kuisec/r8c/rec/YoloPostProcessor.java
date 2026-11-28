package net.kuisec.r8c.rec;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * YOLO11 / YOLOv8 无锚框检测头后处理（纯 Java 实现，支持离线单元测试）。
 * 支持 [4 + numClasses, numAnchors] 布局，完成阈值过滤、letterbox 逆变换与按类别 NMS。
 */
public final class YoloPostProcessor {

    private YoloPostProcessor() {
    }

    public static List<DetectionBox> decode(
            float[][] rawChannelFirst,
            int inputW,
            int inputH,
            int origW,
            int origH,
            Map<Integer, String> targetClassMap,
            float confThreshold,
            float iouThreshold
    ) {
        if (rawChannelFirst == null || rawChannelFirst.length < 5 || targetClassMap == null || targetClassMap.isEmpty()) {
            return new ArrayList<>();
        }
        int numChannels = rawChannelFirst.length;
        int numBoxes = rawChannelFirst[0].length;
        int numClasses = numChannels - 4;
        if (numBoxes <= 0 || numClasses <= 0) {
            return new ArrayList<>();
        }

        double scale = Math.min((double) inputW / origW, (double) inputH / origH);
        int newW = (int) Math.round(origW * scale);
        int newH = (int) Math.round(origH * scale);
        double padX = (inputW - newW) / 2.0;
        double padY = (inputH - newH) / 2.0;

        float[] cxArr = rawChannelFirst[0];
        float[] cyArr = rawChannelFirst[1];
        float[] wArr = rawChannelFirst[2];
        float[] hArr = rawChannelFirst[3];

        Map<String, List<DetectionBox>> byLabel = new HashMap<>();
        for (int i = 0; i < numBoxes; i++) {
            int bestClass = -1;
            float bestScore = confThreshold;
            for (Map.Entry<Integer, String> entry : targetClassMap.entrySet()) {
                int clsIdx = entry.getKey();
                if (clsIdx >= 0 && clsIdx < numClasses) {
                    float score = rawChannelFirst[4 + clsIdx][i];
                    if (score >= bestScore) {
                        bestScore = score;
                        bestClass = clsIdx;
                    }
                }
            }
            if (bestClass < 0) {
                continue;
            }

            float bw = wArr[i];
            float bh = hArr[i];
            if (bw <= 1f || bh <= 1f) {
                continue;
            }
            double x1 = (cxArr[i] - bw / 2.0 - padX) / scale;
            double y1 = (cyArr[i] - bh / 2.0 - padY) / scale;
            double x2 = (cxArr[i] + bw / 2.0 - padX) / scale;
            double y2 = (cyArr[i] + bh / 2.0 - padY) / scale;

            int ix1 = clampInt((int) Math.round(x1), 0, origW);
            int iy1 = clampInt((int) Math.round(y1), 0, origH);
            int ix2 = clampInt((int) Math.round(x2), ix1, origW);
            int iy2 = clampInt((int) Math.round(y2), iy1, origH);
            if (ix2 - ix1 < 4 || iy2 - iy1 < 4) {
                continue;
            }

            String label = targetClassMap.get(bestClass);
            byLabel.computeIfAbsent(label, k -> new ArrayList<>())
                    .add(new DetectionBox(label, bestScore, ix1, iy1, ix2, iy2));
        }

        List<DetectionBox> results = new ArrayList<>();
        for (List<DetectionBox> group : byLabel.values()) {
            results.addAll(applyNms(group, iouThreshold));
        }
        results.sort(Comparator.comparingDouble((DetectionBox b) -> b.confidence).reversed());
        return results;
    }

    public static List<DetectionBox> applyNms(List<DetectionBox> boxes, float iouThreshold) {
        if (boxes == null || boxes.isEmpty()) {
            return new ArrayList<>();
        }
        List<DetectionBox> sorted = new ArrayList<>(boxes);
        sorted.sort(Comparator.comparingDouble((DetectionBox b) -> b.confidence).reversed());
        List<DetectionBox> kept = new ArrayList<>();
        for (DetectionBox cand : sorted) {
            boolean suppressed = false;
            for (DetectionBox existing : kept) {
                if (computeIoU(cand, existing) > iouThreshold) {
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

    public static double computeIoU(DetectionBox a, DetectionBox b) {
        int il = Math.max(a.x1, b.x1);
        int it = Math.max(a.y1, b.y1);
        int ir = Math.min(a.x2, b.x2);
        int ib = Math.min(a.y2, b.y2);
        int iw = Math.max(0, ir - il);
        int ih = Math.max(0, ib - it);
        double inter = (double) iw * ih;
        if (inter <= 0.0) {
            return 0.0;
        }
        double areaA = (double) (a.x2 - a.x1) * (a.y2 - a.y1);
        double areaB = (double) (b.x2 - b.x1) * (b.y2 - b.y1);
        double union = areaA + areaB - inter;
        return union > 0.0 ? inter / union : 0.0;
    }

    private static int clampInt(int v, int min, int max) {
        return Math.max(min, Math.min(max, v));
    }

    public static final class DetectionBox {
        public final String label;
        public final float confidence;
        public final int x1;
        public final int y1;
        public final int x2;
        public final int y2;

        public DetectionBox(String label, float confidence, int x1, int y1, int x2, int y2) {
            this.label = label;
            this.confidence = confidence;
            this.x1 = x1;
            this.y1 = y1;
            this.x2 = x2;
            this.y2 = y2;
        }
    }
}
