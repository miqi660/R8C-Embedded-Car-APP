package net.kuisec.r8c.rec;

import android.graphics.Bitmap;

import com.kuisec.rec.plugin.results.RecResult;

import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * 基于共享 {@link Yolo11OnnxSession} 的 COCO 目标检测器适配类（分别注册为 HBR 行人 与 VTR 车型）。
 */
public class CocoYoloDetector implements LocalDetector {

    private final Yolo11OnnxSession sharedSession;
    private final Map<Integer, String> classMap;
    private final float confThreshold;

    public CocoYoloDetector(Yolo11OnnxSession sharedSession, Map<Integer, String> classMap, float confThreshold) {
        this.sharedSession = sharedSession;
        this.classMap = Collections.unmodifiableMap(new HashMap<>(classMap));
        this.confThreshold = confThreshold;
    }

    public static CocoYoloDetector createPersonDetector(Yolo11OnnxSession session) {
        Map<Integer, String> map = new HashMap<>();
        map.put(0, "person");
        return new CocoYoloDetector(session, map, 0.30f);
    }

    public static CocoYoloDetector createVehicleDetector(Yolo11OnnxSession session) {
        Map<Integer, String> map = new HashMap<>();
        map.put(1, "Bicycle");
        map.put(2, "Car");
        map.put(3, "Motorcycle");
        map.put(5, "Truck");
        map.put(7, "Truck");
        return new CocoYoloDetector(session, map, 0.25f);
    }

    @Override
    public List<RecResult> detect(Bitmap bitmap) {
        return sharedSession.detect(bitmap, classMap, confThreshold);
    }
}
