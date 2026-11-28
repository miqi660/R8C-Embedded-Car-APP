package net.kuisec.r8c.rec;

import android.content.Context;
import android.graphics.Bitmap;

import com.kuisec.rec.plugin.results.RecResult;

import net.kuisec.r8c.Utils.LogUtil;

import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDouble;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.RotatedRect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 基于 OpenCV 的交通标志识别 + 多边形识别归类一体化检测器（TSR）。
 * - 交通标志：蓝底指令标志（GoStraight / LeftTurn / RightTurn / U-Turn）与红圈禁令/限速标志（NoThroughRoad / NoPassage / SpeedLimit）；
 * - 多边形：Triangle / Circle / Rectangle / Diamond / FivePointedStar / Trapezoid（8 色 HSV 平面 + 内部平坦度与边缘对比度过滤）。
 */
public class OpenCvTsrRecognizer implements LocalDetector {

    private static final String[] BLUE_SIGN_LABELS = {"U-Turn", "RightTurn", "LeftTurn", "GoStraight"};
    private static final double[] ROTATE_ANGLES = {-10.0, 0.0, 10.0};

    // 8 色标准 RGB->HSV 区间（对应 01-图形颜色参考图 中的矢量纯色覆盖图形）
    private static final class ColorRange {
        final String name;
        final boolean achromatic;
        final Scalar[] lows;
        final Scalar[] highs;

        ColorRange(String name, boolean achromatic, Scalar[] lows, Scalar[] highs) {
            this.name = name;
            this.achromatic = achromatic;
            this.lows = lows;
            this.highs = highs;
        }
    }

    private static final ColorRange[] POLYGON_COLORS = new ColorRange[]{
            new ColorRange("Red", false,
                    new Scalar[]{new Scalar(0, 95, 80), new Scalar(168, 95, 80)},
                    new Scalar[]{new Scalar(9, 255, 255), new Scalar(179, 255, 255)}),
            new ColorRange("Yellow", false,
                    new Scalar[]{new Scalar(19, 95, 105)},
                    new Scalar[]{new Scalar(37, 255, 255)}),
            new ColorRange("Green", false,
                    new Scalar[]{new Scalar(41, 75, 70)},
                    new Scalar[]{new Scalar(83, 255, 255)}),
            new ColorRange("Cyan", false,
                    new Scalar[]{new Scalar(84, 115, 150)},
                    new Scalar[]{new Scalar(101, 255, 255)}),
            new ColorRange("Blue", false,
                    new Scalar[]{new Scalar(104, 95, 70)},
                    new Scalar[]{new Scalar(135, 255, 255)}),
            new ColorRange("Magenta", false,
                    new Scalar[]{new Scalar(137, 80, 80)},
                    new Scalar[]{new Scalar(166, 255, 255)}),
            new ColorRange("White", true,
                    new Scalar[]{new Scalar(0, 0, 224)},
                    new Scalar[]{new Scalar(179, 30, 255)}),
            new ColorRange("Black", true,
                    new Scalar[]{new Scalar(0, 0, 0)},
                    new Scalar[]{new Scalar(179, 50, 38)})
    };

    private final Map<String, Mat> blueTemplates = new LinkedHashMap<>();
    private Mat noThroughTemplate;
    private final Mat innerDiscMask64;
    private final Mat outerRingMask64;

    public OpenCvTsrRecognizer(Context context) {
        if (context != null) {
            for (String label : BLUE_SIGN_LABELS) {
                try {
                    blueTemplates.put(label, ModelAssetHelper.loadAssetGrayMat(context, "models/signs/" + label + ".png"));
                } catch (Throwable t) {
                    LogUtil.printLog("TSR 模板加载失败(" + label + ")：" + t.getMessage());
                }
            }
            try {
                noThroughTemplate = ModelAssetHelper.loadAssetGrayMat(context, "models/signs/NoThroughRoad.png");
            } catch (Throwable t) {
                LogUtil.printLog("TSR 模板加载失败(NoThroughRoad)：" + t.getMessage());
            }
        }

        // 预生成 64x64 红圈内盘与外环掩码
        innerDiscMask64 = Mat.zeros(64, 64, CvType.CV_8UC1);
        outerRingMask64 = Mat.zeros(64, 64, CvType.CV_8UC1);
        byte[] discData = new byte[64 * 64];
        byte[] ringData = new byte[64 * 64];
        for (int y = 0; y < 64; y++) {
            for (int x = 0; x < 64; x++) {
                double dx = x - 31.5;
                double dy = y - 31.5;
                double dist = Math.hypot(dx, dy);
                if (dist <= 21.5) {
                    discData[y * 64 + x] = (byte) 255;
                } else if (dist >= 23.0 && dist <= 30.5) {
                    ringData[y * 64 + x] = (byte) 255;
                }
            }
        }
        innerDiscMask64.put(0, 0, discData);
        outerRingMask64.put(0, 0, ringData);
    }

    @Override
    public List<RecResult> detect(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) {
            return Collections.emptyList();
        }
        Mat rgba = new Mat();
        Mat rgb = new Mat();
        Mat hsv = new Mat();
        try {
            Utils.bitmapToMat(bitmap, rgba);
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB);
            Imgproc.cvtColor(rgb, hsv, Imgproc.COLOR_RGB2HSV);

            List<YoloPostProcessor.DetectionBox> signBoxes = detectTrafficSigns(rgb, hsv);
            List<YoloPostProcessor.DetectionBox> shapeBoxes = detectPolygons(rgb, hsv, signBoxes);

            List<YoloPostProcessor.DetectionBox> all = new ArrayList<>(signBoxes.size() + shapeBoxes.size());
            all.addAll(signBoxes);
            all.addAll(shapeBoxes);
            all.sort(Comparator.comparingDouble((YoloPostProcessor.DetectionBox b) -> b.confidence).reversed());

            List<RecResult> results = new ArrayList<>(all.size());
            for (YoloPostProcessor.DetectionBox b : all) {
                results.add(new RecResult(
                        b.label,
                        b.confidence,
                        new int[]{b.x1, b.y1},
                        new int[]{b.x2, b.y1},
                        new int[]{b.x2, b.y2},
                        new int[]{b.x1, b.y2}
                ));
            }
            return results;
        } catch (Throwable t) {
            LogUtil.printLog("TSR 交通标志/多边形识别异常：" + t.getMessage());
            return Collections.emptyList();
        } finally {
            rgba.release();
            rgb.release();
            hsv.release();
        }
    }

    // ========================== 交通标志检测与分类 ==========================

    private List<YoloPostProcessor.DetectionBox> detectTrafficSigns(Mat rgb, Mat hsv) {
        List<YoloPostProcessor.DetectionBox> signs = new ArrayList<>();
        List<YoloPostProcessor.DetectionBox> blueSigns = detectBlueSigns(rgb, hsv, 120);
        if (blueSigns.isEmpty()) {
            blueSigns = detectBlueSigns(rgb, hsv, 85);
        }
        signs.addAll(blueSigns);
        signs.addAll(detectRedRingSigns(rgb, hsv));
        return YoloPostProcessor.applyNms(signs, 0.35f);
    }

    private List<YoloPostProcessor.DetectionBox> detectBlueSigns(Mat rgb, Mat hsv, int minSat) {
        List<YoloPostProcessor.DetectionBox> out = new ArrayList<>();
        if (blueTemplates.isEmpty()) {
            return out;
        }
        Mat mask = new Mat();
        Mat k5 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(5, 5));
        Mat k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
        Mat hierarchy = new Mat();
        List<MatOfPoint> contours = new ArrayList<>();
        double imgArea = (double) rgb.rows() * rgb.cols();

        try {
            Core.inRange(hsv, new Scalar(100, minSat, 45), new Scalar(130, 255, 255), mask);
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, k5);
            Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, k3);
            Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);

            for (MatOfPoint cnt : contours) {
                double area = Imgproc.contourArea(cnt);
                if (area < Math.max(450.0, 0.002 * imgArea)) {
                    continue;
                }
                Rect rect = Imgproc.boundingRect(cnt);
                double aspect = (double) Math.min(rect.width, rect.height) / Math.max(1, Math.max(rect.width, rect.height));
                if (aspect < 0.72) {
                    continue;
                }
                double fill = area / ((double) rect.width * rect.height);
                if (fill < 0.62) {
                    continue;
                }

                Mat roiRgb = rgb.submat(rect);
                Mat innerWhite = buildInnerMask(roiRgb, 64, 0.16, true);
                roiRgb.release();
                double whiteRatio = (double) Core.countNonZero(innerWhite) / (innerWhite.rows() * innerWhite.cols());
                if (whiteRatio < 0.06 || whiteRatio > 0.65) {
                    innerWhite.release();
                    continue;
                }

                String bestLabel = null;
                double bestScore = -1.0;
                boolean isSquare = fill >= 0.85;
                for (Map.Entry<String, Mat> entry : blueTemplates.entrySet()) {
                    double score = bestRotatedMatch(innerWhite, entry.getValue());
                    if ("U-Turn".equals(entry.getKey()) && isSquare) {
                        score += 0.06;
                    } else if (!"U-Turn".equals(entry.getKey()) && !isSquare) {
                        score += 0.03;
                    }
                    if (score > bestScore) {
                        bestScore = score;
                        bestLabel = entry.getKey();
                    }
                }
                innerWhite.release();

                if (bestLabel != null && bestScore >= 0.45) {
                    float conf = (float) Math.min(0.98, Math.max(0.50, 0.45 + 0.55 * bestScore));
                    out.add(new YoloPostProcessor.DetectionBox(
                            bestLabel, conf, rect.x, rect.y, rect.x + rect.width, rect.y + rect.height
                    ));
                }
            }
        } finally {
            mask.release();
            k5.release();
            k3.release();
            hierarchy.release();
            for (MatOfPoint c : contours) {
                c.release();
            }
        }
        return out;
    }

    private List<YoloPostProcessor.DetectionBox> detectRedRingSigns(Mat rgb, Mat hsv) {
        List<YoloPostProcessor.DetectionBox> out = new ArrayList<>();
        Mat r1 = new Mat();
        Mat r2 = new Mat();
        Mat red = new Mat();
        Mat k5 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(5, 5));
        Mat k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
        Mat hierarchy = new Mat();
        List<MatOfPoint> contours = new ArrayList<>();
        double imgArea = (double) rgb.rows() * rgb.cols();

        try {
            Core.inRange(hsv, new Scalar(0, 75, 65), new Scalar(12, 255, 255), r1);
            Core.inRange(hsv, new Scalar(162, 75, 65), new Scalar(179, 255, 255), r2);
            Core.bitwise_or(r1, r2, red);
            Imgproc.morphologyEx(red, red, Imgproc.MORPH_CLOSE, k5);
            Imgproc.morphologyEx(red, red, Imgproc.MORPH_OPEN, k3);
            Imgproc.findContours(red, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);

            int outerRingTotal = Math.max(1, Core.countNonZero(outerRingMask64));
            int innerDiscTotal = Math.max(1, Core.countNonZero(innerDiscMask64));

            for (MatOfPoint cnt : contours) {
                double area = Imgproc.contourArea(cnt);
                if (area < Math.max(450.0, 0.002 * imgArea)) {
                    continue;
                }
                Rect rect = Imgproc.boundingRect(cnt);
                double aspect = (double) Math.min(rect.width, rect.height) / Math.max(1, Math.max(rect.width, rect.height));
                if (aspect < 0.72) {
                    continue;
                }
                MatOfPoint2f cnt2f = new MatOfPoint2f(cnt.toArray());
                double perim = Imgproc.arcLength(cnt2f, true);
                cnt2f.release();
                double circ = perim > 0 ? (4.0 * Math.PI * area) / (perim * perim) : 0.0;
                if (circ < 0.65) {
                    continue;
                }

                Mat roiHsv = new Mat();
                Mat subHsv = hsv.submat(rect);
                Imgproc.resize(subHsv, roiHsv, new Size(64, 64), 0, 0, Imgproc.INTER_AREA);
                subHsv.release();

                Mat rr1 = new Mat();
                Mat rr2 = new Mat();
                Mat rrAll = new Mat();
                Mat ringRed = new Mat();
                Mat innerRed = new Mat();
                Mat innerWhite = new Mat();
                Mat innerDark = new Mat();
                try {
                    Core.inRange(roiHsv, new Scalar(0, 70, 60), new Scalar(12, 255, 255), rr1);
                    Core.inRange(roiHsv, new Scalar(162, 70, 60), new Scalar(179, 255, 255), rr2);
                    Core.bitwise_or(rr1, rr2, rrAll);

                    Core.bitwise_and(rrAll, outerRingMask64, ringRed);
                    double ringRedRatio = (double) Core.countNonZero(ringRed) / outerRingTotal;
                    if (ringRedRatio < 0.50) {
                        continue;
                    }

                    Core.bitwise_and(rrAll, innerDiscMask64, innerRed);
                    Core.inRange(roiHsv, new Scalar(0, 0, 150), new Scalar(179, 75, 255), innerWhite);
                    Core.bitwise_and(innerWhite, innerDiscMask64, innerWhite);
                    Core.inRange(roiHsv, new Scalar(0, 0, 0), new Scalar(179, 130, 115), innerDark);
                    Core.bitwise_and(innerDark, innerDiscMask64, innerDark);

                    double whiteR = (double) Core.countNonZero(innerWhite) / innerDiscTotal;
                    double redR = (double) Core.countNonZero(innerRed) / innerDiscTotal;
                    double darkR = (double) Core.countNonZero(innerDark) / innerDiscTotal;

                    // 纯红圆（多边形）内部无白底，跳过
                    if (whiteR < 0.35) {
                        continue;
                    }

                    if (darkR < 0.04 && redR < 0.05) {
                        float conf = (float) Math.min(0.97, 0.78 + 0.20 * whiteR);
                        out.add(new YoloPostProcessor.DetectionBox(
                                "NoPassage", conf, rect.x, rect.y, rect.x + rect.width, rect.y + rect.height
                        ));
                    } else if (redR >= 0.07 && darkR >= 0.04) {
                        double tScore = 0.5;
                        if (noThroughTemplate != null) {
                            Mat roiRgb = rgb.submat(rect);
                            Mat darkInner = buildInnerMask(roiRgb, 64, 0.16, false);
                            roiRgb.release();
                            tScore = Math.max(0.0, bestRotatedMatch(darkInner, noThroughTemplate));
                            darkInner.release();
                        }
                        float conf = (float) Math.min(0.96, Math.max(0.70, 0.65 + 0.30 * tScore));
                        out.add(new YoloPostProcessor.DetectionBox(
                                "NoThroughRoad", conf, rect.x, rect.y, rect.x + rect.width, rect.y + rect.height
                        ));
                    } else if (darkR >= 0.06 && redR < 0.07) {
                        float conf = (float) Math.min(0.96, 0.80 + 0.20 * Math.min(1.0, darkR * 3.0));
                        out.add(new YoloPostProcessor.DetectionBox(
                                "SpeedLimit", conf, rect.x, rect.y, rect.x + rect.width, rect.y + rect.height
                        ));
                    }
                } finally {
                    roiHsv.release();
                    rr1.release();
                    rr2.release();
                    rrAll.release();
                    ringRed.release();
                    innerRed.release();
                    innerWhite.release();
                    innerDark.release();
                }
            }
        } finally {
            r1.release();
            r2.release();
            red.release();
            k5.release();
            k3.release();
            hierarchy.release();
            for (MatOfPoint c : contours) {
                c.release();
            }
        }
        return out;
    }

    private static Mat buildInnerMask(Mat roiRgb, int size, double marginRatio, boolean whiteMode) {
        Mat resized = new Mat();
        Mat roiHsv = new Mat();
        Mat mask = new Mat();
        try {
            Imgproc.resize(roiRgb, resized, new Size(size, size), 0, 0, Imgproc.INTER_AREA);
            Imgproc.cvtColor(resized, roiHsv, Imgproc.COLOR_RGB2HSV);
            if (whiteMode) {
                Core.inRange(roiHsv, new Scalar(0, 0, 155), new Scalar(179, 85, 255), mask);
            } else {
                Core.inRange(roiHsv, new Scalar(0, 0, 0), new Scalar(179, 130, 115), mask);
            }
            int m = (int) Math.round(size * marginRatio);
            Mat sub = mask.submat(new Rect(m, m, size - 2 * m, size - 2 * m));
            Mat out = sub.clone();
            sub.release();
            return out;
        } finally {
            resized.release();
            roiHsv.release();
            mask.release();
        }
    }

    private static double bestRotatedMatch(Mat candidate, Mat template) {
        if (candidate.rows() < template.rows() || candidate.cols() < template.cols()) {
            return -1.0;
        }
        double best = -1.0;
        Point center = new Point(candidate.cols() / 2.0, candidate.rows() / 2.0);
        for (double angle : ROTATE_ANGLES) {
            Mat rotated = candidate;
            boolean needRelease = false;
            if (angle != 0.0) {
                Mat rotMat = Imgproc.getRotationMatrix2D(center, angle, 1.0);
                rotated = new Mat();
                Imgproc.warpAffine(candidate, rotated, rotMat, candidate.size());
                rotMat.release();
                needRelease = true;
            }
            Mat res = new Mat();
            try {
                Imgproc.matchTemplate(rotated, template, res, Imgproc.TM_CCOEFF_NORMED);
                Core.MinMaxLocResult mmr = Core.minMaxLoc(res);
                if (mmr.maxVal > best) {
                    best = mmr.maxVal;
                }
            } finally {
                res.release();
                if (needRelease) {
                    rotated.release();
                }
            }
        }
        return best;
    }

    // ========================== OpenCV 多边形检测与归类 ==========================

    private List<YoloPostProcessor.DetectionBox> detectPolygons(
            Mat rgb,
            Mat hsv,
            List<YoloPostProcessor.DetectionBox> signBoxes
    ) {
        List<YoloPostProcessor.DetectionBox> out = new ArrayList<>();
        int h = rgb.rows();
        int w = rgb.cols();
        double imgArea = (double) h * w;

        Mat k3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
        Mat k5 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(5, 5));
        Mat k7 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(7, 7));
        List<Mat> rgbChannels = new ArrayList<>(3);
        Mat rGrad = new Mat();
        Mat gGrad = new Mat();
        Mat bGrad = new Mat();
        Mat maxRG = new Mat();
        Mat colorGrad = new Mat();
        Mat edgeBarrier = new Mat();
        Mat invEdgeBarrier = new Mat();

        try {
            // 3 通道 RGB 形态学梯度：即使图形与背景同色相/同亮度（如青色图形落在蓝天上），仍能提取清晰边缘
            Core.split(rgb, rgbChannels);
            Imgproc.morphologyEx(rgbChannels.get(0), rGrad, Imgproc.MORPH_GRADIENT, k3);
            Imgproc.morphologyEx(rgbChannels.get(1), gGrad, Imgproc.MORPH_GRADIENT, k3);
            Imgproc.morphologyEx(rgbChannels.get(2), bGrad, Imgproc.MORPH_GRADIENT, k3);
            Core.max(rGrad, gGrad, maxRG);
            Core.max(maxRG, bGrad, colorGrad);
            Core.compare(colorGrad, new Scalar(28), edgeBarrier, Core.CMP_GE);
            Core.bitwise_not(edgeBarrier, invEdgeBarrier);

            for (ColorRange cr : POLYGON_COLORS) {
                Mat rawMask = Mat.zeros(h, w, CvType.CV_8UC1);
                Mat cleanMask = new Mat();
                Mat tmp = new Mat();
                Mat hierarchy = new Mat();
                List<MatOfPoint> contours = new ArrayList<>();
                try {
                    for (int i = 0; i < cr.lows.length; i++) {
                        Core.inRange(hsv, cr.lows[i], cr.highs[i], tmp);
                        Core.bitwise_or(rawMask, tmp, rawMask);
                    }
                    // 仅执行 MORPH_OPEN 去噪，避免 MORPH_CLOSE 将紧邻同色图形或暗色背景边缘粘连
                    Imgproc.morphologyEx(rawMask, cleanMask, Imgproc.MORPH_OPEN, k3);

                    Imgproc.findContours(cleanMask, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
                    boolean hadMergedBlob = evaluatePolygonContours(
                            contours, rgb, colorGrad, cr.achromatic, false, imgArea, signBoxes, k3, k5, k7, out
                    );

                    // 若同色背景（如绿草地、蓝天）吞并高亮矢量图形，追加高亮高饱和度(V>=130) + 梯度边缘切割双通道分离
                    if (!cr.achromatic && hadMergedBlob) {
                        Mat vividMask = Mat.zeros(h, w, CvType.CV_8UC1);
                        Mat vividClean = new Mat();
                        Mat vividCut = new Mat();
                        Mat vHierarchy = new Mat();
                        Mat vcHierarchy = new Mat();
                        List<MatOfPoint> vividContours = new ArrayList<>();
                        List<MatOfPoint> cutContours = new ArrayList<>();
                        try {
                            for (int i = 0; i < cr.lows.length; i++) {
                                Scalar vLow = new Scalar(
                                        cr.lows[i].val[0],
                                        Math.max(cr.lows[i].val[1], 85.0),
                                        Math.max(cr.lows[i].val[2], 130.0)
                                );
                                Core.inRange(hsv, vLow, cr.highs[i], tmp);
                                Core.bitwise_or(vividMask, tmp, vividMask);
                            }
                            Imgproc.morphologyEx(vividMask, vividClean, Imgproc.MORPH_OPEN, k3);
                            Imgproc.findContours(vividClean, vividContours, vHierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
                            evaluatePolygonContours(vividContours, rgb, colorGrad, false, false, imgArea, signBoxes, k3, k5, k7, out);

                            Core.bitwise_and(vividMask, invEdgeBarrier, vividCut);
                            Imgproc.morphologyEx(vividCut, vividCut, Imgproc.MORPH_OPEN, k3);
                            Imgproc.findContours(vividCut, cutContours, vcHierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
                            evaluatePolygonContours(cutContours, rgb, colorGrad, false, true, imgArea, signBoxes, k3, k5, k7, out);
                        } finally {
                            vividMask.release();
                            vividClean.release();
                            vividCut.release();
                            vHierarchy.release();
                            vcHierarchy.release();
                            for (MatOfPoint c : vividContours) {
                                c.release();
                            }
                            for (MatOfPoint c : cutContours) {
                                c.release();
                            }
                        }
                    } else if (cr.achromatic && "White".equals(cr.name)) {
                        Mat cutMask = new Mat();
                        Mat cutHierarchy = new Mat();
                        List<MatOfPoint> cutContours = new ArrayList<>();
                        try {
                            Core.bitwise_and(rawMask, invEdgeBarrier, cutMask);
                            Imgproc.morphologyEx(cutMask, cutMask, Imgproc.MORPH_OPEN, k3);
                            Imgproc.findContours(cutMask, cutContours, cutHierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
                            evaluatePolygonContours(cutContours, rgb, colorGrad, true, true, imgArea, signBoxes, k3, k5, k7, out);
                        } finally {
                            cutMask.release();
                            cutHierarchy.release();
                            for (MatOfPoint c : cutContours) {
                                c.release();
                            }
                        }
                    }
                } finally {
                    rawMask.release();
                    cleanMask.release();
                    tmp.release();
                    hierarchy.release();
                    for (MatOfPoint c : contours) {
                        c.release();
                    }
                }
            }
        } finally {
            k3.release();
            k5.release();
            k7.release();
            for (Mat ch : rgbChannels) {
                ch.release();
            }
            rGrad.release();
            gGrad.release();
            bGrad.release();
            maxRG.release();
            colorGrad.release();
            edgeBarrier.release();
            invEdgeBarrier.release();
        }

        return YoloPostProcessor.applyNms(out, 0.35f);
    }

    private static boolean evaluatePolygonContours(
            List<MatOfPoint> contours,
            Mat rgb,
            Mat colorGrad,
            boolean achromatic,
            boolean isCutPass,
            double imgArea,
            List<YoloPostProcessor.DetectionBox> signBoxes,
            Mat k3,
            Mat k5,
            Mat k7,
            List<YoloPostProcessor.DetectionBox> out
    ) {
        boolean hadMergedBlob = false;
        int imgW = rgb.cols();
        int imgH = rgb.rows();
        for (MatOfPoint cnt : contours) {
            double area = Imgproc.contourArea(cnt);
            if (area < Math.max(180.0, 0.0005 * imgArea)) {
                continue;
            }
            if (area > 0.14 * imgArea) {
                hadMergedBlob = true;
                continue;
            }
            Rect rect = Imgproc.boundingRect(cnt);
            if (rect.width < 15 || rect.height < 15) {
                continue;
            }
            if (overlapsAnySign(rect, signBoxes)) {
                continue;
            }
            if (!passesFlatnessAndContrast(rgb, colorGrad, cnt, rect, achromatic, isCutPass, k3, k5, k7)) {
                if (area > 2000.0) {
                    hadMergedBlob = true;
                }
                continue;
            }
            ShapeClassification sc = classifyPolygon(cnt, area);
            if (sc != null) {
                int expand = isCutPass ? 2 : 0;
                int x1 = Math.max(0, rect.x - expand);
                int y1 = Math.max(0, rect.y - expand);
                int x2 = Math.min(imgW, rect.x + rect.width + expand);
                int y2 = Math.min(imgH, rect.y + rect.height + expand);
                out.add(new YoloPostProcessor.DetectionBox(sc.label, sc.confidence, x1, y1, x2, y2));
            } else if (area > 2000.0) {
                hadMergedBlob = true;
            }
        }
        return hadMergedBlob;
    }

    private static boolean overlapsAnySign(Rect rect, List<YoloPostProcessor.DetectionBox> signBoxes) {
        if (signBoxes.isEmpty()) {
            return false;
        }
        YoloPostProcessor.DetectionBox candidate = new YoloPostProcessor.DetectionBox(
                "", 0f, rect.x, rect.y, rect.x + rect.width, rect.y + rect.height
        );
        int cx = rect.x + rect.width / 2;
        int cy = rect.y + rect.height / 2;
        for (YoloPostProcessor.DetectionBox sign : signBoxes) {
            if (YoloPostProcessor.computeIoU(candidate, sign) > 0.25) {
                return true;
            }
            if (cx >= sign.x1 && cx <= sign.x2 && cy >= sign.y1 && cy <= sign.y2) {
                return true;
            }
        }
        return false;
    }

    private static boolean passesFlatnessAndContrast(
            Mat rgb, Mat colorGrad, MatOfPoint cnt, Rect rect, boolean achromatic, boolean isCutPass, Mat k3, Mat k5, Mat k7
    ) {
        int pad = isCutPass ? 4 : 1;
        int px1 = Math.max(0, rect.x - pad);
        int py1 = Math.max(0, rect.y - pad);
        int px2 = Math.min(rgb.cols(), rect.x + rect.width + pad);
        int py2 = Math.min(rgb.rows(), rect.y + rect.height + pad);
        Rect padRect = new Rect(px1, py1, px2 - px1, py2 - py1);

        Mat roiMask = Mat.zeros(padRect.height, padRect.width, CvType.CV_8UC1);
        Mat eroded = new Mat();
        MatOfDouble mean = new MatOfDouble();
        MatOfDouble std = new MatOfDouble();
        Mat dil = new Mat();
        Mat ero3 = new Mat();
        Mat border = new Mat();
        Mat strongMask = new Mat();
        try {
            Point[] pts = cnt.toArray();
            Point[] shifted = new Point[pts.length];
            for (int i = 0; i < pts.length; i++) {
                shifted[i] = new Point(pts[i].x - px1, pts[i].y - py1);
            }
            MatOfPoint shiftedMat = new MatOfPoint(shifted);
            Imgproc.drawContours(roiMask, Collections.singletonList(shiftedMat), 0, new Scalar(255), Core.FILLED);
            shiftedMat.release();

            Imgproc.erode(roiMask, eroded, k5);
            Mat evalMask = Core.countNonZero(eroded) >= 30 ? eroded : roiMask;
            Mat rgbRoi = rgb.submat(padRect);
            Core.meanStdDev(rgbRoi, mean, std, evalMask);
            rgbRoi.release();

            double[] stdArr = std.toArray();
            double maxStd = 0.0;
            for (double v : stdArr) {
                if (v > maxStd) {
                    maxStd = v;
                }
            }
            double stdLimit = achromatic ? 20.0 : (isCutPass ? 24.0 : 42.0);
            if (maxStd > stdLimit) {
                return false;
            }

            // 轮廓外环梯度一致性校验：梯度切割通道外扩 k7 对齐真实阶跃边，过滤柔和云朵与黑边天空角
            if (isCutPass) {
                Imgproc.dilate(roiMask, dil, k7);
                Core.subtract(dil, roiMask, border);
            } else {
                Imgproc.dilate(roiMask, dil, k3);
                Imgproc.erode(roiMask, ero3, k3);
                Core.subtract(dil, ero3, border);
            }
            int borderPx = Core.countNonZero(border);
            if (borderPx <= 0) {
                return false;
            }
            Mat gradRoi = colorGrad.submat(padRect);
            double edgeMean = Core.mean(gradRoi, border).val[0];
            Core.compare(gradRoi, new Scalar(24), strongMask, Core.CMP_GE);
            Core.bitwise_and(strongMask, border, strongMask);
            double strongRatio = (double) Core.countNonZero(strongMask) / borderPx;
            gradRoi.release();

            if (achromatic || isCutPass) {
                return edgeMean >= 32.0 && strongRatio >= 0.58;
            }
            return strongRatio >= 0.65;
        } finally {
            roiMask.release();
            eroded.release();
            mean.release();
            std.release();
            dil.release();
            ero3.release();
            border.release();
            strongMask.release();
        }
    }

    private static ShapeClassification classifyPolygon(MatOfPoint cnt, double area) {
        MatOfPoint2f cnt2f = new MatOfPoint2f(cnt.toArray());
        MatOfInt hullIdx = new MatOfInt();
        try {
            double perim = Imgproc.arcLength(cnt2f, true);
            if (perim <= 0.0) {
                return null;
            }

            Imgproc.convexHull(cnt, hullIdx);
            Point[] cntPts = cnt.toArray();
            int[] idxArr = hullIdx.toArray();
            Point[] hullPts = new Point[idxArr.length];
            for (int i = 0; i < idxArr.length; i++) {
                hullPts[i] = cntPts[idxArr[i]];
            }
            MatOfPoint hullMat = new MatOfPoint(hullPts);
            MatOfPoint2f hull2f = new MatOfPoint2f(hullPts);
            double hullArea = Imgproc.contourArea(hullMat);
            double hullPerim = Imgproc.arcLength(hull2f, true);
            hullMat.release();

            if (hullArea <= 0.0 || hullPerim <= 0.0) {
                hull2f.release();
                return null;
            }

            double solidity = area / hullArea;
            double circ = (4.0 * Math.PI * area) / (perim * perim);
            double hullCirc = (4.0 * Math.PI * hullArea) / (hullPerim * hullPerim);
            RotatedRect rotRect = Imgproc.minAreaRect(cnt2f);
            double rw = rotRect.size.width;
            double rh = rotRect.size.height;
            if (rw <= 1.0 || rh <= 1.0) {
                hull2f.release();
                return null;
            }
            double rectFill = area / (rw * rh);
            double rotAspect = Math.min(rw, rh) / Math.max(rw, rh);

            // 1. 五角星：非凸实心度 + 严格 5 峰径向对称校验（消除云朵/杂斑误判）
            MatOfPoint2f approxStar = new MatOfPoint2f();
            Imgproc.approxPolyDP(cnt2f, approxStar, 0.025 * perim, true);
            long starVerts = approxStar.total();
            approxStar.release();
            if (solidity >= 0.36 && solidity <= 0.68 && starVerts >= 9 && starVerts <= 12) {
                MatOfPoint2f hullApprox = new MatOfPoint2f();
                Imgproc.approxPolyDP(hull2f, hullApprox, 0.04 * hullPerim, true);
                Point[] hPts = hullApprox.toArray();
                hullApprox.release();
                hull2f.release();
                if (hPts.length == 5 && rotAspect >= 0.72) {
                    double cx = 0.0, cy = 0.0;
                    for (Point p : hPts) {
                        cx += p.x;
                        cy += p.y;
                    }
                    cx /= 5.0;
                    cy /= 5.0;
                    double minR = Double.MAX_VALUE, maxR = 0.0;
                    for (Point p : hPts) {
                        double r = Math.hypot(p.x - cx, p.y - cy);
                        minR = Math.min(minR, r);
                        maxR = Math.max(maxR, r);
                    }
                    if (maxR > 1e-6 && (minR / maxR) >= 0.68) {
                        float conf = (float) Math.min(0.96, 0.78 + 0.18 * (1.0 - Math.abs(solidity - 0.52) / 0.20));
                        return new ShapeClassification("FivePointedStar", conf);
                    }
                }
                return null;
            }

            if (solidity < 0.86) {
                hull2f.release();
                return null;
            }

            // 高实心度凸形使用凸包计数，抗屏幕摩尔纹锯齿边缘
            MatOfPoint2f eval2f = solidity >= 0.91 ? hull2f : cnt2f;
            double evalPerim = solidity >= 0.91 ? hullPerim : perim;
            MatOfPoint2f approx = new MatOfPoint2f();
            Imgproc.approxPolyDP(eval2f, approx, 0.032 * evalPerim, true);
            Point[] approxPts = approx.toArray();
            approx.release();
            int nVerts = approxPts.length;

            // 2. 三角形
            if (nVerts == 3) {
                hull2f.release();
                return new ShapeClassification("Triangle", (float) Math.min(0.97, 0.80 + 0.17 * solidity));
            }

            // 3. 圆形（结合凸包圆度与椭圆填充度，兼容实拍轻度透视与屏幕摩尔纹）
            Point encCenter = new Point();
            float[] encRadius = new float[1];
            Imgproc.minEnclosingCircle(eval2f, encCenter, encRadius);
            double encCircleFill = encRadius[0] > 1f ? area / (Math.PI * encRadius[0] * encRadius[0]) : 0.0;
            double ellipseArea = Math.PI * (rw * 0.5) * (rh * 0.5);
            double ellipseFill = ellipseArea > 1.0 ? area / ellipseArea : 0.0;
            double effCirc = solidity >= 0.90 ? Math.max(circ, hullCirc) : circ;
            if (nVerts >= 6 && effCirc >= 0.82 && rotAspect >= 0.75
                    && (encCircleFill >= 0.71 || (ellipseFill >= 0.90 && rectFill <= 0.83))) {
                hull2f.release();
                double metric = Math.min(effCirc, Math.max(encCircleFill, Math.min(1.0, ellipseFill)));
                return new ShapeClassification("Circle", (float) Math.min(0.98, 0.78 + 0.20 * metric));
            }

            // 4. 四边形（矩形 / 菱形 / 梯形）
            if (nVerts == 4) {
                hull2f.release();
                return classifyQuad(approxPts, solidity, rectFill);
            }

            // 5. 粗化兜底
            MatOfPoint2f coarse = new MatOfPoint2f();
            Imgproc.approxPolyDP(eval2f, coarse, 0.05 * evalPerim, true);
            long coarseVerts = coarse.total();
            coarse.release();
            hull2f.release();
            if (coarseVerts == 3 && solidity >= 0.89) {
                return new ShapeClassification("Triangle", 0.84f);
            }
            if (coarseVerts == 4 && rectFill >= 0.87) {
                return new ShapeClassification("Rectangle", 0.82f);
            }
            if (effCirc >= 0.84 && rotAspect >= 0.75 && ellipseFill >= 0.90 && rectFill <= 0.83) {
                return new ShapeClassification("Circle", 0.86f);
            }
            return null;
        } finally {
            cnt2f.release();
            hullIdx.release();
        }
    }

    private static ShapeClassification classifyQuad(Point[] pts, double solidity, double rectFill) {
        double[] edges = new double[4];
        double[] angles = new double[4];
        double minEdge = Double.MAX_VALUE;
        double maxEdge = 0.0;
        double minAng = 180.0;
        double maxAng = 0.0;
        boolean allRight = true;

        for (int i = 0; i < 4; i++) {
            Point prev = pts[(i + 3) % 4];
            Point curr = pts[i];
            Point next = pts[(i + 1) % 4];
            edges[i] = Math.hypot(next.x - curr.x, next.y - curr.y);
            minEdge = Math.min(minEdge, edges[i]);
            maxEdge = Math.max(maxEdge, edges[i]);

            angles[i] = angleDeg(prev, curr, next);
            minAng = Math.min(minAng, angles[i]);
            maxAng = Math.max(maxAng, angles[i]);
            if (Math.abs(angles[i] - 90.0) > 13.0) {
                allRight = false;
            }
        }

        double p02 = parallelErrDeg(pts[0], pts[1], pts[2], pts[3]);
        double p13 = parallelErrDeg(pts[1], pts[2], pts[3], pts[0]);
        boolean bothParallel = p02 <= 14.0 && p13 <= 14.0;
        boolean oneParallel = (p02 <= 14.0) ^ (p13 <= 14.0);
        double edgeRatio = maxEdge > 1e-6 ? minEdge / maxEdge : 0.0;

        if (allRight && rectFill >= 0.85) {
            return new ShapeClassification("Rectangle", (float) Math.min(0.97, 0.82 + 0.15 * rectFill));
        }
        if (bothParallel && edgeRatio >= 0.78 && (maxAng - minAng) >= 12.0) {
            return new ShapeClassification("Diamond", (float) Math.min(0.96, 0.80 + 0.16 * solidity));
        }
        if (oneParallel) {
            return new ShapeClassification("Trapezoid", (float) Math.min(0.93, 0.76 + 0.15 * solidity));
        }
        if (rectFill >= 0.86) {
            return new ShapeClassification("Rectangle", 0.82f);
        }
        if (edgeRatio >= 0.80) {
            return new ShapeClassification("Diamond", 0.80f);
        }
        return null;
    }

    private static double angleDeg(Point p0, Point p1, Point p2) {
        double v1x = p0.x - p1.x;
        double v1y = p0.y - p1.y;
        double v2x = p2.x - p1.x;
        double v2y = p2.y - p1.y;
        double n1 = Math.hypot(v1x, v1y);
        double n2 = Math.hypot(v2x, v2y);
        if (n1 < 1e-6 || n2 < 1e-6) {
            return 0.0;
        }
        double cosA = Math.max(-1.0, Math.min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)));
        return Math.toDegrees(Math.acos(cosA));
    }

    private static double parallelErrDeg(Point a1, Point a2, Point b1, Point b2) {
        double ux = a2.x - a1.x;
        double uy = a2.y - a1.y;
        double vx = b2.x - b1.x;
        double vy = b2.y - b1.y;
        double nu = Math.hypot(ux, uy);
        double nv = Math.hypot(vx, vy);
        if (nu < 1e-6 || nv < 1e-6) {
            return 90.0;
        }
        double cosA = Math.max(0.0, Math.min(1.0, Math.abs(ux * vx + uy * vy) / (nu * nv)));
        return Math.toDegrees(Math.acos(cosA));
    }

    @Override
    public void close() {
        for (Mat m : blueTemplates.values()) {
            m.release();
        }
        blueTemplates.clear();
        if (noThroughTemplate != null) {
            noThroughTemplate.release();
            noThroughTemplate = null;
        }
        innerDiscMask64.release();
        outerRingMask64.release();
    }

    private static final class ShapeClassification {
        final String label;
        final float confidence;

        ShapeClassification(String label, float confidence) {
            this.label = label;
            this.confidence = confidence;
        }
    }
}
