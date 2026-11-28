package net.kuisec.r8c.rec;

import android.content.Context;
import android.graphics.Bitmap;

import com.kuisec.rec.plugin.results.OCRResult;
import com.kuisec.rec.plugin.results.RecResult;

import net.kuisec.r8c.Utils.HandlerUtil;
import net.kuisec.r8c.Utils.ImgPcsUtil;
import net.kuisec.r8c.Utils.LogUtil;

import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * 本地内置模型与算法统一调度引擎。
 * 无外部插件 APK 时自动接管全部 6 项离线识别：OCR / TLR / TSR / VTR / MR / HBR。
 */
public final class LocalRecEngine {

    private static volatile boolean initialized = false;
    private static volatile LocalOcrRecognizer ocrRecognizer;
    private static volatile Yolo11OnnxSession sharedYoloSession;
    private static final Map<String, LocalDetector> detectors = new ConcurrentHashMap<>();

    private LocalRecEngine() {
    }

    /**
     * 初始化全部 6 项本地识别引擎（需在 OpenCV 加载完成后调用）。
     */
    public static synchronized void init(Context context) {
        if (initialized) {
            return;
        }
        Context appContext = context != null ? context.getApplicationContext() : null;

        try {
            ocrRecognizer = new MlKitChineseOcrRecognizer(appContext);
            LogUtil.printLog("本地引擎：中文文字识别（ML Kit OCR）已就绪");
        } catch (Throwable t) {
            LogUtil.printLog("本地引擎：中文文字识别初始化失败 - " + t.getMessage());
        }

        try {
            detectors.put(ImgPcsUtil.TLR, new OpenCvTrafficLightRecognizer());
            LogUtil.printLog("本地引擎：交通灯识别（OpenCV TLR）已就绪");
        } catch (Throwable t) {
            LogUtil.printLog("本地引擎：交通灯识别初始化失败 - " + t.getMessage());
        }

        try {
            detectors.put(ImgPcsUtil.TSR, new OpenCvTsrRecognizer(appContext));
            LogUtil.printLog("本地引擎：交通标志与多边形识别（OpenCV TSR）已就绪");
        } catch (Throwable t) {
            LogUtil.printLog("本地引擎：交通标志与多边形识别初始化失败 - " + t.getMessage());
        }

        if (appContext != null) {
            try {
                sharedYoloSession = new Yolo11OnnxSession(appContext);
                detectors.put(ImgPcsUtil.HBR, CocoYoloDetector.createPersonDetector(sharedYoloSession));
                detectors.put(ImgPcsUtil.VTR, CocoYoloDetector.createVehicleDetector(sharedYoloSession));
                LogUtil.printLog("本地引擎：行人（HBR）与车型识别（VTR · YOLO11n ONNX）已就绪");
            } catch (Throwable t) {
                LogUtil.printLog("本地引擎：YOLO11n ONNX 初始化失败 - " + t.getMessage());
            }

            try {
                detectors.put(ImgPcsUtil.MR, new FaceMaskDnnDetector(appContext));
                LogUtil.printLog("本地引擎：口罩识别（AIZOOTech SSD MR）已就绪");
            } catch (Throwable t) {
                LogUtil.printLog("本地引擎：口罩识别初始化失败 - " + t.getMessage());
            }
        }

        initialized = true;
        HandlerUtil.sendMsg("内置识别引擎全部就绪（OCR/交通灯/标志多边形/车型/口罩/行人）");
    }

    public static boolean supports(String method) {
        if (method == null) {
            return false;
        }
        if (ImgPcsUtil.OCR.equals(method)) {
            return ocrRecognizer != null;
        }
        return detectors.containsKey(method);
    }

    public static List<OCRResult> recognizeOcr(Bitmap bitmap) {
        LocalOcrRecognizer recognizer = ocrRecognizer;
        if (recognizer == null || bitmap == null || bitmap.isRecycled()) {
            return Collections.emptyList();
        }
        return recognizer.recognize(bitmap);
    }

    public static List<RecResult> detect(String method, Bitmap bitmap) {
        if (method == null || bitmap == null || bitmap.isRecycled()) {
            return Collections.emptyList();
        }
        LocalDetector detector = detectors.get(method);
        if (detector == null) {
            return Collections.emptyList();
        }
        return detector.detect(bitmap);
    }

    public static synchronized void release() {
        if (ocrRecognizer != null) {
            try {
                ocrRecognizer.close();
            } catch (Throwable ignored) {
            }
            ocrRecognizer = null;
        }
        for (LocalDetector detector : detectors.values()) {
            try {
                detector.close();
            } catch (Throwable ignored) {
            }
        }
        detectors.clear();
        if (sharedYoloSession != null) {
            try {
                sharedYoloSession.close();
            } catch (Throwable ignored) {
            }
            sharedYoloSession = null;
        }
        initialized = false;
    }
}
