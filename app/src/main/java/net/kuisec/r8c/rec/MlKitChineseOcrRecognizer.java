package net.kuisec.r8c.rec;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Point;
import android.graphics.Rect;
import android.os.Looper;

import com.google.android.gms.tasks.Tasks;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.text.Text;
import com.google.mlkit.vision.text.TextRecognition;
import com.google.mlkit.vision.text.TextRecognizer;
import com.google.mlkit.vision.text.chinese.ChineseTextRecognizerOptions;
import com.kuisec.rec.plugin.results.OCRResult;

import net.kuisec.r8c.Utils.LogUtil;

import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.imgproc.Imgproc;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * 基于 Google ML Kit 中文模型的离线文字识别器。
 * 无需外部插件或网络，内置中文印刷体模型，输出兼容原插件协议的 {@link OCRResult}。
 */
public class MlKitChineseOcrRecognizer implements LocalOcrRecognizer {

    private static final long RECOGNIZE_TIMEOUT_MS = 5000L;
    private static final float FALLBACK_CONFIDENCE = 0.90f;

    private final TextRecognizer recognizer;

    public MlKitChineseOcrRecognizer(Context context) {
        this.recognizer = TextRecognition.getClient(new ChineseTextRecognizerOptions.Builder().build());
    }

    @Override
    public List<OCRResult> recognize(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled()) {
            return Collections.emptyList();
        }
        if (Looper.myLooper() == Looper.getMainLooper()) {
            LogUtil.printLog("OCR 警告：禁止在主线程同步调用文字识别");
            return Collections.emptyList();
        }

        Bitmap workBitmap = ensureArgb8888(bitmap);
        boolean copied = workBitmap != bitmap;
        try {
            List<OCRResult> rawResults = runMlKit(workBitmap);
            if (!rawResults.isEmpty()) {
                return rawResults;
            }
            // 对白底浅橙/亮黄等低亮度差彩色文字做饱和度加深重试
            Bitmap enhanced = buildColorInkEnhancedBitmap(workBitmap);
            if (enhanced != null) {
                try {
                    return runMlKit(enhanced);
                } finally {
                    enhanced.recycle();
                }
            }
            return rawResults;
        } finally {
            if (copied && !workBitmap.isRecycled()) {
                workBitmap.recycle();
            }
        }
    }

    private List<OCRResult> runMlKit(Bitmap bitmap) {
        try {
            InputImage inputImage = InputImage.fromBitmap(bitmap, 0);
            Text visionText = Tasks.await(recognizer.process(inputImage), RECOGNIZE_TIMEOUT_MS, TimeUnit.MILLISECONDS);
            if (visionText == null) {
                return Collections.emptyList();
            }

            int imgW = bitmap.getWidth();
            int imgH = bitmap.getHeight();
            List<OcrLineCandidate> candidates = new ArrayList<>();

            for (Text.TextBlock block : visionText.getTextBlocks()) {
                for (Text.Line line : block.getLines()) {
                    String text = line.getText().trim();
                    if (text.isEmpty()) {
                        continue;
                    }
                    float confidence = extractLineConfidence(line);
                    int[][] corners = extractCorners(line.getCornerPoints(), line.getBoundingBox(), imgW, imgH);
                    candidates.add(new OcrLineCandidate(text, confidence, corners));
                }
            }

            return sortAndConvert(candidates);
        } catch (Throwable t) {
            LogUtil.printLog("ML Kit 文字识别异常：" + t.getMessage());
            return Collections.emptyList();
        }
    }

    private static float extractLineConfidence(Text.Line line) {
        Float lineConf = line.getConfidence();
        if (lineConf != null && lineConf > 0f && !Float.isNaN(lineConf)) {
            return clamp01(lineConf);
        }
        float sum = 0f;
        int count = 0;
        for (Text.Element element : line.getElements()) {
            Float elemConf = element.getConfidence();
            if (elemConf != null && elemConf > 0f && !Float.isNaN(elemConf)) {
                sum += elemConf;
                count++;
            }
        }
        if (count > 0) {
            return clamp01(sum / count);
        }
        return FALLBACK_CONFIDENCE;
    }

    private static int[][] extractCorners(Point[] cornerPoints, Rect boundingBox, int imgW, int imgH) {
        if (cornerPoints != null && cornerPoints.length >= 4) {
            return new int[][]{
                    clampPoint(cornerPoints[0].x, cornerPoints[0].y, imgW, imgH),
                    clampPoint(cornerPoints[1].x, cornerPoints[1].y, imgW, imgH),
                    clampPoint(cornerPoints[2].x, cornerPoints[2].y, imgW, imgH),
                    clampPoint(cornerPoints[3].x, cornerPoints[3].y, imgW, imgH)
            };
        }
        if (boundingBox != null) {
            int l = clampInt(boundingBox.left, 0, imgW);
            int t = clampInt(boundingBox.top, 0, imgH);
            int r = clampInt(boundingBox.right, l, imgW);
            int b = clampInt(boundingBox.bottom, t, imgH);
            return new int[][]{
                    {l, t},
                    {r, t},
                    {r, b},
                    {l, b}
            };
        }
        return new int[][]{{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    }

    /**
     * 按自然阅读顺序（自上而下，同行自左向右）排序并转为 {@link OCRResult}。
     */
    static List<OCRResult> sortAndConvert(List<OcrLineCandidate> candidates) {
        if (candidates == null || candidates.isEmpty()) {
            return Collections.emptyList();
        }
        List<OcrLineCandidate> sorted = new ArrayList<>(candidates);
        sorted.sort((a, b) -> {
            int verticalTolerance = Math.max(10, Math.min(a.height, b.height) / 2);
            if (Math.abs(a.centerY - b.centerY) <= verticalTolerance) {
                return Integer.compare(a.left, b.left);
            }
            return Integer.compare(a.centerY, b.centerY);
        });

        List<OCRResult> results = new ArrayList<>(sorted.size());
        for (int i = 0; i < sorted.size(); i++) {
            OcrLineCandidate item = sorted.get(i);
            results.add(new OCRResult(
                    item.text,
                    i,
                    item.confidence,
                    item.corners[0],
                    item.corners[1],
                    item.corners[2],
                    item.corners[3]
            ));
        }
        return results;
    }

    /**
     * 将白底高饱和度彩色字体（如橙黄色字体）增强为深色高对比度文字，仅在原始识别为空时兜底使用。
     */
    private static Bitmap buildColorInkEnhancedBitmap(Bitmap srcBitmap) {
        Mat rgba = new Mat();
        Mat rgb = new Mat();
        Mat hsv = new Mat();
        Mat invSat = new Mat();
        Mat enhancedGray = new Mat();
        Mat enhancedRgba = new Mat();
        List<Mat> channels = new ArrayList<>(3);
        try {
            Utils.bitmapToMat(srcBitmap, rgba);
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB);
            Imgproc.cvtColor(rgb, hsv, Imgproc.COLOR_RGB2HSV);
            Core.split(hsv, channels);
            Mat s = channels.get(1);
            Mat v = channels.get(2);
            Core.subtract(Mat.ones(s.size(), CvType.CV_8UC1).setTo(new Scalar(255)), s, invSat);
            Core.min(v, invSat, enhancedGray);
            Imgproc.cvtColor(enhancedGray, enhancedRgba, Imgproc.COLOR_GRAY2RGBA);
            Bitmap out = Bitmap.createBitmap(srcBitmap.getWidth(), srcBitmap.getHeight(), Bitmap.Config.ARGB_8888);
            Utils.matToBitmap(enhancedRgba, out);
            return out;
        } catch (Throwable ignored) {
            return null;
        } finally {
            rgba.release();
            rgb.release();
            hsv.release();
            invSat.release();
            enhancedGray.release();
            enhancedRgba.release();
            for (Mat ch : channels) {
                ch.release();
            }
        }
    }

    private static Bitmap ensureArgb8888(Bitmap src) {
        if (src.getConfig() == Bitmap.Config.ARGB_8888) {
            return src;
        }
        Bitmap copy = src.copy(Bitmap.Config.ARGB_8888, false);
        return copy != null ? copy : src;
    }

    private static int[] clampPoint(int x, int y, int w, int h) {
        return new int[]{clampInt(x, 0, w), clampInt(y, 0, h)};
    }

    private static int clampInt(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private static float clamp01(float v) {
        return Math.max(0f, Math.min(1f, v));
    }

    @Override
    public void close() {
        recognizer.close();
    }

    static final class OcrLineCandidate {
        final String text;
        final float confidence;
        final int[][] corners;
        final int left;
        final int centerY;
        final int height;

        OcrLineCandidate(String text, float confidence, int[][] corners) {
            this.text = text;
            this.confidence = confidence;
            this.corners = corners;
            int minX = Math.min(Math.min(corners[0][0], corners[1][0]), Math.min(corners[2][0], corners[3][0]));
            int minY = Math.min(Math.min(corners[0][1], corners[1][1]), Math.min(corners[2][1], corners[3][1]));
            int maxY = Math.max(Math.max(corners[0][1], corners[1][1]), Math.max(corners[2][1], corners[3][1]));
            this.left = minX;
            this.height = Math.max(1, maxY - minY);
            this.centerY = (minY + maxY) / 2;
        }
    }
}
