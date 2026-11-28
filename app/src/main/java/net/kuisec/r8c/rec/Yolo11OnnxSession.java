package net.kuisec.r8c.rec;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Rect;

import com.kuisec.rec.plugin.results.RecResult;

import net.kuisec.r8c.Utils.LogUtil;

import java.io.File;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

/**
 * 共享 YOLO11n ONNX Runtime 推理会话（输入 640x480 RGB，同时服务 HBR 行人检测与 VTR 车型识别）。
 */
public class Yolo11OnnxSession {

    private static final String MODEL_ASSET = "models/yolo11n.onnx";
    private static final int INPUT_W = 640;
    private static final int INPUT_H = 480;
    private static final float NMS_IOU = 0.45f;

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String inputName;
    private final int[] pixelBuffer = new int[INPUT_W * INPUT_H];
    private final float[] chwBuffer = new float[3 * INPUT_W * INPUT_H];
    private volatile boolean closed = false;

    public Yolo11OnnxSession(Context context) throws Exception {
        File modelFile = ModelAssetHelper.copyAssetToFilesDir(context, MODEL_ASSET);
        this.env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(Math.min(4, Math.max(1, Runtime.getRuntime().availableProcessors())));
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        this.session = env.createSession(modelFile.getAbsolutePath(), opts);
        this.inputName = session.getInputNames().iterator().next();
    }

    public synchronized List<RecResult> detect(Bitmap bitmap, Map<Integer, String> targetClassMap, float confThreshold) {
        if (closed || bitmap == null || bitmap.isRecycled()) {
            return Collections.emptyList();
        }
        int origW = bitmap.getWidth();
        int origH = bitmap.getHeight();
        if (origW <= 0 || origH <= 0) {
            return Collections.emptyList();
        }

        Bitmap letterboxed = createLetterboxBitmap(bitmap);
        try {
            letterboxed.getPixels(pixelBuffer, 0, INPUT_W, 0, 0, INPUT_W, INPUT_H);
            int planeSize = INPUT_W * INPUT_H;
            for (int i = 0; i < planeSize; i++) {
                int px = pixelBuffer[i];
                chwBuffer[i] = ((px >> 16) & 0xFF) / 255.0f;
                chwBuffer[planeSize + i] = ((px >> 8) & 0xFF) / 255.0f;
                chwBuffer[2 * planeSize + i] = (px & 0xFF) / 255.0f;
            }

            long[] shape = new long[]{1, 3, INPUT_H, INPUT_W};
            try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(chwBuffer), shape);
                 OrtSession.Result output = session.run(Collections.singletonMap(inputName, inputTensor))) {
                Object value = output.get(0).getValue();
                if (!(value instanceof float[][][])) {
                    return Collections.emptyList();
                }
                float[][] raw = ((float[][][]) value)[0];
                List<YoloPostProcessor.DetectionBox> boxes = YoloPostProcessor.decode(
                        raw, INPUT_W, INPUT_H, origW, origH, targetClassMap, confThreshold, NMS_IOU
                );
                List<RecResult> results = new ArrayList<>(boxes.size());
                for (YoloPostProcessor.DetectionBox b : boxes) {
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
            }
        } catch (Throwable t) {
            LogUtil.printLog("YOLO11n ONNX 推理异常：" + t.getMessage());
            return Collections.emptyList();
        } finally {
            letterboxed.recycle();
        }
    }

    private static Bitmap createLetterboxBitmap(Bitmap src) {
        int origW = src.getWidth();
        int origH = src.getHeight();
        double scale = Math.min((double) INPUT_W / origW, (double) INPUT_H / origH);
        int newW = (int) Math.round(origW * scale);
        int newH = (int) Math.round(origH * scale);
        int padX = (INPUT_W - newW) / 2;
        int padY = (INPUT_H - newH) / 2;

        Bitmap canvasBmp = Bitmap.createBitmap(INPUT_W, INPUT_H, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(canvasBmp);
        canvas.drawColor(Color.rgb(114, 114, 114));
        Rect dst = new Rect(padX, padY, padX + newW, padY + newH);
        canvas.drawBitmap(src, null, dst, null);
        return canvasBmp;
    }

    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        try {
            session.close();
        } catch (Throwable ignored) {
        }
    }
}
