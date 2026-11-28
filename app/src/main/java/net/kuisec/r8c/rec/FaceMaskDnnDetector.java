package net.kuisec.r8c.rec;

import android.content.Context;
import android.graphics.Bitmap;

import com.kuisec.rec.plugin.results.RecResult;

import net.kuisec.r8c.Utils.LogUtil;

import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;
import org.opencv.dnn.Net;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * 基于 OpenCV DNN + AIZOOTech FaceMaskDetection SSD 的离线人脸口罩检测器（MR）。
 * 输出标签："face_mask"（佩戴口罩）与 "no_mask"（未佩戴口罩）。
 */
public class FaceMaskDnnDetector implements LocalDetector {

    private static final String PROTO_ASSET = "models/face_mask_detection.prototxt";
    private static final String MODEL_ASSET = "models/face_mask_detection.caffemodel";
    private static final int INPUT_SIZE = 260;
    private static final float CONF_THRESHOLD = 0.40f;
    private static final float IOU_THRESHOLD = 0.40f;

    private final Net net;
    private final List<String> outNames;
    private final float[][] anchors;

    public FaceMaskDnnDetector(Context context) throws Exception {
        File proto = ModelAssetHelper.copyAssetToFilesDir(context, PROTO_ASSET);
        File model = ModelAssetHelper.copyAssetToFilesDir(context, MODEL_ASSET);
        this.net = Dnn.readNetFromCaffe(proto.getAbsolutePath(), model.getAbsolutePath());
        this.outNames = net.getUnconnectedOutLayersNames();
        this.anchors = FaceMaskSsdHelper.generateAnchors();
    }

    @Override
    public synchronized List<RecResult> detect(Bitmap bitmap) {
        if (bitmap == null || bitmap.isRecycled() || bitmap.getWidth() < 8 || bitmap.getHeight() < 8) {
            return Collections.emptyList();
        }
        Mat rgba = new Mat();
        Mat rgb = new Mat();
        Mat blob = null;
        List<Mat> outs = new ArrayList<>();
        try {
            Utils.bitmapToMat(bitmap, rgba);
            Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB);
            blob = Dnn.blobFromImage(rgb, 1.0 / 255.0, new Size(INPUT_SIZE, INPUT_SIZE), new Scalar(0, 0, 0), false, false);
            net.setInput(blob);
            net.forward(outs, outNames);
            if (outs.size() < 2) {
                return Collections.emptyList();
            }

            Mat locMat = null;
            Mat clsMat = null;
            for (Mat m : outs) {
                int lastDim = m.size(m.dims() - 1);
                if (lastDim == 4) {
                    locMat = m;
                } else if (lastDim == 2) {
                    clsMat = m;
                }
            }
            if (locMat == null || clsMat == null) {
                return Collections.emptyList();
            }

            float[] locFlat = new float[(int) locMat.total()];
            float[] clsFlat = new float[(int) clsMat.total()];
            locMat.reshape(1, 1).get(0, 0, locFlat);
            clsMat.reshape(1, 1).get(0, 0, clsFlat);

            List<YoloPostProcessor.DetectionBox> boxes = FaceMaskSsdHelper.decodeAndFilter(
                    anchors, locFlat, clsFlat,
                    bitmap.getWidth(), bitmap.getHeight(),
                    CONF_THRESHOLD, IOU_THRESHOLD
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
        } catch (Throwable t) {
            LogUtil.printLog("口罩识别 DNN 推理异常：" + t.getMessage());
            return Collections.emptyList();
        } finally {
            rgba.release();
            rgb.release();
            if (blob != null) {
                blob.release();
            }
            for (Mat m : outs) {
                m.release();
            }
        }
    }
}
