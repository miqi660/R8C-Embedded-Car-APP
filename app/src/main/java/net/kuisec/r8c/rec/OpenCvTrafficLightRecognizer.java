package net.kuisec.r8c.rec;

import android.graphics.Bitmap;

import com.kuisec.rec.plugin.results.RecResult;

import net.kuisec.r8c.Utils.LogUtil;

import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfPoint;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * 基于 OpenCV 的交通信号灯识别器（支持 RedLight / YellowLight / GreenLight）。
 * 针对实训沙盘信号灯特点优化：
 * 1. 使用标准 RGB -> HSV 颜色空间，避免通道错位；
 * 2. 支持过曝高亮 LED 白色灯芯 + 彩色光晕融合；
 * 3. 结合圆形度、实心度、长宽比与暗色灯盒背景对比度评分，过滤红色 7 段倒计时数码管与杂光干扰。
 */
public class OpenCvTrafficLightRecognizer implements LocalDetector {

    private static final int MAX_WORK_SIDE = 640;

    // RGB->HSV 空间下红/黄/绿灯阈值（H: 0..179, S: 0..255, V: 0..255）
    private static final Scalar RED_LOW_1 = new Scalar(0, 85, 90);
    private static final Scalar RED_HIGH_1 = new Scalar(11, 255, 255);
    private static final Scalar RED_LOW_2 = new Scalar(164, 85, 90);
    private static final Scalar RED_HIGH_2 = new Scalar(179, 255, 255);

    private static final Scalar YELLOW_LOW = new Scalar(15, 80, 110);
    private static final Scalar YELLOW_HIGH = new Scalar(38, 255, 255);

    private static final Scalar GREEN_LOW = new Scalar(42, 65, 85);
    private static final Scalar GREEN_HIGH = new Scalar(98, 255, 255);

    // 高亮 LED 过曝灯芯阈值
    private static final Scalar BRIGHT_CORE_LOW = new Scalar(0, 0, 230);
    private static final Scalar BRIGHT_CORE_HIGH = new Scalar(179, 78, 255);

    @Override
    public List<RecResult> detect(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) {
            return Collections.emptyList();
        }
        Mat rgba = new Mat();
        Mat rgb = new Mat();
        try {
            Utils.bitmapToMat(bitmap, rgba);
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB);
            return detectFromRgbMat(rgb);
        } catch (Throwable t) {
            LogUtil.printLog("OpenCV 交通灯识别异常：" + t.getMessage());
            return Collections.emptyList();
        } finally {
            rgba.release();
            rgb.release();
        }
    }

    /**
     * 对标准 RGB 顺序的 OpenCV Mat 执行交通灯检测。
     */
    public List<RecResult> detectFromRgbMat(Mat rgbSrc) {
        if (rgbSrc == null || rgbSrc.empty()) {
            return Collections.emptyList();
        }

        int origW = rgbSrc.cols();
        int origH = rgbSrc.rows();
        double scale = 1.0;
        Mat workRgb = new Mat();
        Mat blurred = new Mat();
        Mat hsv = new Mat();
        Mat redMask1 = new Mat();
        Mat redMask2 = new Mat();
        Mat redMask = new Mat();
        Mat yellowMask = new Mat();
        Mat greenMask = new Mat();
        Mat brightCoreMask = new Mat();
        Mat openKernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(3, 3));
        Mat closeKernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, new Size(5, 5));
        List<Mat> hsvChannels = new ArrayList<>(3);

        try {
            int maxSide = Math.max(origW, origH);
            if (maxSide > MAX_WORK_SIDE) {
                scale = (double) MAX_WORK_SIDE / maxSide;
                Imgproc.resize(rgbSrc, workRgb, new Size(Math.round(origW * scale), Math.round(origH * scale)), 0, 0, Imgproc.INTER_AREA);
            } else {
                rgbSrc.copyTo(workRgb);
            }

            Imgproc.GaussianBlur(workRgb, blurred, new Size(3, 3), 0);
            Imgproc.cvtColor(blurred, hsv, Imgproc.COLOR_RGB2HSV);
            Core.split(hsv, hsvChannels);
            Mat satMat = hsvChannels.get(1);
            Mat valMat = hsvChannels.get(2);

            Core.inRange(hsv, RED_LOW_1, RED_HIGH_1, redMask1);
            Core.inRange(hsv, RED_LOW_2, RED_HIGH_2, redMask2);
            Core.bitwise_or(redMask1, redMask2, redMask);

            Core.inRange(hsv, YELLOW_LOW, YELLOW_HIGH, yellowMask);
            Core.inRange(hsv, GREEN_LOW, GREEN_HIGH, greenMask);

            Core.inRange(hsv, BRIGHT_CORE_LOW, BRIGHT_CORE_HIGH, brightCoreMask);
            mergeOverexposedCoresByHalo(brightCoreMask, redMask, yellowMask, greenMask);

            refineMask(redMask, closeKernel, openKernel);
            refineMask(yellowMask, closeKernel, openKernel);
            refineMask(greenMask, closeKernel, openKernel);

            List<TrafficLightScorer.ScoredBox> allCandidates = new ArrayList<>();
            extractColorCandidates(TrafficLightScorer.LABEL_RED, redMask, satMat, valMat, scale, origW, origH, allCandidates);
            extractColorCandidates(TrafficLightScorer.LABEL_YELLOW, yellowMask, satMat, valMat, scale, origW, origH, allCandidates);
            extractColorCandidates(TrafficLightScorer.LABEL_GREEN, greenMask, satMat, valMat, scale, origW, origH, allCandidates);

            List<TrafficLightScorer.ScoredBox> filtered = TrafficLightScorer.applyNms(allCandidates);
            List<RecResult> results = new ArrayList<>(filtered.size());
            for (TrafficLightScorer.ScoredBox box : filtered) {
                results.add(new RecResult(
                        box.label,
                        box.confidence,
                        new int[]{box.x1, box.y1},
                        new int[]{box.x2, box.y1},
                        new int[]{box.x2, box.y2},
                        new int[]{box.x1, box.y2}
                ));
            }
            return results;
        } finally {
            workRgb.release();
            blurred.release();
            hsv.release();
            redMask1.release();
            redMask2.release();
            redMask.release();
            yellowMask.release();
            greenMask.release();
            brightCoreMask.release();
            openKernel.release();
            closeKernel.release();
            for (Mat ch : hsvChannels) {
                ch.release();
            }
        }
    }

    /**
     * 摄像头拍摄高亮 LED 时灯芯常过曝成白色，四周保留对应颜色光晕。
     * 通过检查高亮白芯外环光晕的红/黄/绿像素占比，将真实灯芯并入对应颜色掩码。
     */
    private static void mergeOverexposedCoresByHalo(Mat brightCoreMask, Mat redMask, Mat yellowMask, Mat greenMask) {
        List<MatOfPoint> coreContours = new ArrayList<>();
        Mat hierarchy = new Mat();
        try {
            Imgproc.findContours(brightCoreMask.clone(), coreContours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
            double imgArea = (double) brightCoreMask.rows() * brightCoreMask.cols();
            int imgW = brightCoreMask.cols();
            int imgH = brightCoreMask.rows();

            for (MatOfPoint contour : coreContours) {
                double area = Imgproc.contourArea(contour);
                if (area < 16.0 || area > imgArea * 0.08) {
                    continue;
                }
                Rect rect = Imgproc.boundingRect(contour);
                double aspect = (double) Math.min(rect.width, rect.height) / Math.max(1, Math.max(rect.width, rect.height));
                if (aspect < 0.45) {
                    continue;
                }

                int pad = Math.max(4, Math.round(Math.max(rect.width, rect.height) * 0.45f));
                int x1 = Math.max(0, rect.x - pad);
                int y1 = Math.max(0, rect.y - pad);
                int x2 = Math.min(imgW, rect.x + rect.width + pad);
                int y2 = Math.min(imgH, rect.y + rect.height + pad);
                Rect roi = new Rect(x1, y1, x2 - x1, y2 - y1);

                Mat redRoi = redMask.submat(roi);
                Mat yellowRoi = yellowMask.submat(roi);
                Mat greenRoi = greenMask.submat(roi);
                int redPx = Core.countNonZero(redRoi);
                int yellowPx = Core.countNonZero(yellowRoi);
                int greenPx = Core.countNonZero(greenRoi);
                redRoi.release();
                yellowRoi.release();
                greenRoi.release();

                int ringTotal = Math.max(1, roi.width * roi.height - rect.width * rect.height);
                int bestPx = Math.max(redPx, Math.max(yellowPx, greenPx));
                if (bestPx < Math.max(10, (int) (ringTotal * 0.14))) {
                    continue;
                }

                Mat targetMask;
                if (bestPx == redPx) {
                    targetMask = redMask;
                } else if (bestPx == yellowPx) {
                    targetMask = yellowMask;
                } else {
                    targetMask = greenMask;
                }
                Imgproc.drawContours(targetMask, Collections.singletonList(contour), 0, new Scalar(255), Core.FILLED);
            }
        } finally {
            hierarchy.release();
            for (MatOfPoint c : coreContours) {
                c.release();
            }
        }
    }

    private static void refineMask(Mat mask, Mat closeKernel, Mat openKernel) {
        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_CLOSE, closeKernel);
        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, openKernel);
    }

    private static void extractColorCandidates(
            String label,
            Mat mask,
            Mat satMat,
            Mat valMat,
            double scale,
            int origW,
            int origH,
            List<TrafficLightScorer.ScoredBox> out
    ) {
        List<MatOfPoint> contours = new ArrayList<>();
        Mat hierarchy = new Mat();
        double workImgArea = (double) mask.rows() * mask.cols();
        int workW = mask.cols();
        int workH = mask.rows();

        try {
            Imgproc.findContours(mask.clone(), contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
            for (MatOfPoint contour : contours) {
                double area = Imgproc.contourArea(contour);
                if (area < 36.0) {
                    continue;
                }
                Rect rect = Imgproc.boundingRect(contour);
                MatOfPoint2f contour2f = new MatOfPoint2f(contour.toArray());
                double perimeter = Imgproc.arcLength(contour2f, true);
                contour2f.release();

                MatOfInt hullIndices = new MatOfInt();
                Imgproc.convexHull(contour, hullIndices);
                Point[] contourPts = contour.toArray();
                int[] hullIdx = hullIndices.toArray();
                Point[] hullPts = new Point[hullIdx.length];
                for (int i = 0; i < hullIdx.length; i++) {
                    hullPts[i] = contourPts[hullIdx[i]];
                }
                MatOfPoint hullMat = new MatOfPoint(hullPts);
                double hullArea = Imgproc.contourArea(hullMat);
                hullIndices.release();
                hullMat.release();

                // 计算灯盘内部与光晕饱和度/亮度
                Mat lampValRoi = valMat.submat(rect);
                Mat lampSatRoi = satMat.submat(rect);
                Mat lampMaskRoi = mask.submat(rect);
                double lampMeanV = Core.mean(lampValRoi, lampMaskRoi).val[0];
                double lampMeanS = Core.mean(lampSatRoi, lampMaskRoi).val[0];
                lampValRoi.release();
                lampSatRoi.release();
                lampMaskRoi.release();

                // 计算周围外环区域的暗像素比例与平均亮度（判断暗色灯盒对比度）
                int pad = Math.max(4, Math.round(Math.max(rect.width, rect.height) * 0.55f));
                int sx1 = Math.max(0, rect.x - pad);
                int sy1 = Math.max(0, rect.y - pad);
                int sx2 = Math.min(workW, rect.x + rect.width + pad);
                int sy2 = Math.min(workH, rect.y + rect.height + pad);
                Rect surroundRect = new Rect(sx1, sy1, sx2 - sx1, sy2 - sy1);

                Mat ringMask = Mat.ones(surroundRect.height, surroundRect.width, CvType.CV_8UC1);
                ringMask.setTo(new Scalar(255));
                Rect innerInSurround = new Rect(rect.x - sx1, rect.y - sy1, rect.width, rect.height);
                Mat innerSub = ringMask.submat(innerInSurround);
                innerSub.setTo(new Scalar(0));
                innerSub.release();

                Mat surroundValRoi = valMat.submat(surroundRect);
                Mat surroundSatRoi = satMat.submat(surroundRect);
                double surroundMeanV = Core.mean(surroundValRoi, ringMask).val[0];

                Mat darkPixels = new Mat();
                Core.compare(surroundValRoi, new Scalar(110), darkPixels, Core.CMP_LE);
                Core.bitwise_and(darkPixels, ringMask, darkPixels);
                int ringPixels = Math.max(1, Core.countNonZero(ringMask));
                double surroundDarkRatio = (double) Core.countNonZero(darkPixels) / ringPixels;

                // 若灯芯过曝（饱和度偏低），取灯盘与外环最大饱和度作为有效色纯度
                Mat ringColorMask = mask.submat(surroundRect);
                Mat haloMask = new Mat();
                Core.bitwise_and(ringColorMask, ringMask, haloMask);
                double haloMeanS = Core.countNonZero(haloMask) > 0 ? Core.mean(surroundSatRoi, haloMask).val[0] : 0.0;
                double effectiveMeanS = Math.max(lampMeanS, haloMeanS);

                ringMask.release();
                surroundValRoi.release();
                surroundSatRoi.release();
                darkPixels.release();
                ringColorMask.release();
                haloMask.release();

                float confidence = TrafficLightScorer.scoreCandidate(
                        area,
                        workImgArea,
                        rect.width,
                        rect.height,
                        perimeter,
                        hullArea,
                        lampMeanV,
                        effectiveMeanS,
                        surroundDarkRatio,
                        surroundMeanV
                );

                if (confidence > 0f) {
                    int x1 = clampInt((int) Math.round(rect.x / scale), 0, origW);
                    int y1 = clampInt((int) Math.round(rect.y / scale), 0, origH);
                    int x2 = clampInt((int) Math.round((rect.x + rect.width) / scale), x1, origW);
                    int y2 = clampInt((int) Math.round((rect.y + rect.height) / scale), y1, origH);
                    out.add(new TrafficLightScorer.ScoredBox(label, confidence, x1, y1, x2, y2));
                }
            }
        } finally {
            hierarchy.release();
            for (MatOfPoint c : contours) {
                c.release();
            }
        }
    }

    private static int clampInt(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }
}
