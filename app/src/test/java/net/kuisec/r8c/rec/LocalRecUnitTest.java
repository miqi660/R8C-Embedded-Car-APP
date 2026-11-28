package net.kuisec.r8c.rec;

import com.kuisec.rec.plugin.results.OCRResult;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class LocalRecUnitTest {

    @Test
    public void ocrSort_multiLineStaggered_keepsNaturalReadingOrder() {
        MlKitChineseOcrRecognizer.OcrLineCandidate line2 = new MlKitChineseOcrRecognizer.OcrLineCandidate(
                "百技", 0.94f, new int[][]{{420, 260}, {600, 260}, {600, 340}, {420, 340}}
        );
        MlKitChineseOcrRecognizer.OcrLineCandidate line1 = new MlKitChineseOcrRecognizer.OcrLineCandidate(
                "展行业", 0.91f, new int[][]{{220, 120}, {500, 120}, {500, 200}, {220, 200}}
        );

        List<OCRResult> results = MlKitChineseOcrRecognizer.sortAndConvert(Arrays.asList(line2, line1));
        assertEquals(2, results.size());
        assertEquals("展行业", results.get(0).getLabel());
        assertEquals(0, results.get(0).getLabelIndex());
        assertEquals("百技", results.get(1).getLabel());
        assertEquals(1, results.get(1).getLabelIndex());
    }

    @Test
    public void ocrSort_sameRowWithJitter_sortsLeftToRight() {
        MlKitChineseOcrRecognizer.OcrLineCandidate right = new MlKitChineseOcrRecognizer.OcrLineCandidate(
                "筑梦", 0.96f, new int[][]{{410, 210}, {590, 210}, {590, 290}, {410, 290}}
        );
        MlKitChineseOcrRecognizer.OcrLineCandidate left = new MlKitChineseOcrRecognizer.OcrLineCandidate(
                "匠心", 0.95f, new int[][]{{200, 200}, {380, 200}, {380, 280}, {200, 280}}
        );

        List<OCRResult> results = MlKitChineseOcrRecognizer.sortAndConvert(Arrays.asList(right, left));
        assertEquals(2, results.size());
        assertEquals("匠心", results.get(0).getLabel());
        assertEquals("筑梦", results.get(1).getLabel());
    }

    @Test
    public void trafficLightScorer_litCircularLampInDarkHousing_scoresHigh() {
        double radius = 25.0;
        double area = Math.PI * radius * radius;
        double perimeter = 2.0 * Math.PI * radius;
        float score = TrafficLightScorer.scoreCandidate(
                area, 640.0 * 480.0,
                50.0, 50.0,
                perimeter, area,
                235.0, 210.0,
                0.72, 48.0
        );
        assertTrue("Expected high score for lit circular lamp, got " + score, score >= 0.85f);
    }

    @Test
    public void trafficLightScorer_rejectsSevenSegmentDigitBarAndConcaveShape() {
        // 细长数码管笔划
        float thinBar = TrafficLightScorer.scoreCandidate(
                180.0, 640.0 * 480.0,
                30.0, 6.0,
                72.0, 180.0,
                240.0, 230.0,
                0.80, 40.0
        );
        assertEquals(0f, thinBar, 1e-6f);

        // 凹形数字（如 7 段数字“3”/“5”，低实心度与低圆度）
        float concaveDigit = TrafficLightScorer.scoreCandidate(
                600.0, 640.0 * 480.0,
                28.0, 46.0,
                190.0, 1100.0,
                235.0, 220.0,
                0.75, 45.0
        );
        assertEquals(0f, concaveDigit, 1e-6f);
    }

    @Test
    public void trafficLightScorer_litLedOutranksDimMatteObject() {
        double radius = 20.0;
        double area = Math.PI * radius * radius;
        double perimeter = 2.0 * Math.PI * radius;

        float litLed = TrafficLightScorer.scoreCandidate(
                area, 640.0 * 480.0, 40.0, 40.0, perimeter, area,
                240.0, 190.0, 0.70, 50.0
        );
        float dimMatte = TrafficLightScorer.scoreCandidate(
                area, 640.0 * 480.0, 40.0, 40.0, perimeter, area,
                110.0, 140.0, 0.05, 180.0
        );
        assertTrue("Lit LED (" + litLed + ") should significantly outrank dim matte object (" + dimMatte + ")",
                litLed > dimMatte + 0.30f);
    }

    @Test
    public void trafficLightScorer_nmsSuppressesOverlappingLowerConfidence() {
        TrafficLightScorer.ScoredBox high = new TrafficLightScorer.ScoredBox(
                TrafficLightScorer.LABEL_YELLOW, 0.91f, 100, 100, 150, 150
        );
        TrafficLightScorer.ScoredBox overlapLow = new TrafficLightScorer.ScoredBox(
                TrafficLightScorer.LABEL_RED, 0.62f, 105, 105, 152, 152
        );
        TrafficLightScorer.ScoredBox separate = new TrafficLightScorer.ScoredBox(
                TrafficLightScorer.LABEL_GREEN, 0.75f, 260, 100, 310, 150
        );

        List<TrafficLightScorer.ScoredBox> kept = TrafficLightScorer.applyNms(Arrays.asList(overlapLow, separate, high));
        assertEquals(2, kept.size());
        assertEquals(TrafficLightScorer.LABEL_YELLOW, kept.get(0).label);
        assertEquals(TrafficLightScorer.LABEL_GREEN, kept.get(1).label);
        assertEquals(Collections.emptyList(), TrafficLightScorer.applyNms(Collections.emptyList()));
    }

    @Test
    public void yoloPostProcessor_decodesLetterboxAndFiltersTargetClasses() {
        // 构造 [84, 3] YOLO11 输出，输入 640x480，原图 1280x960（scale = 0.5, pad = 0）
        float[][] raw = new float[84][3];
        // box 0: person (class 0), conf 0.88, center (320, 240), size (100, 200)
        raw[0][0] = 320f; raw[1][0] = 240f; raw[2][0] = 100f; raw[3][0] = 200f;
        raw[4][0] = 0.88f;
        // box 1: overlapping lower-conf person (should be suppressed by NMS)
        raw[0][1] = 325f; raw[1][1] = 242f; raw[2][1] = 98f; raw[3][1] = 196f;
        raw[4][1] = 0.65f;
        // box 2: car (class 2), conf 0.91
        raw[0][2] = 100f; raw[1][2] = 100f; raw[2][2] = 80f; raw[3][2] = 60f;
        raw[6][2] = 0.91f;

        Map<Integer, String> personMap = new HashMap<>();
        personMap.put(0, "person");
        List<YoloPostProcessor.DetectionBox> persons = YoloPostProcessor.decode(
                raw, 640, 480, 1280, 960, personMap, 0.30f, 0.45f
        );
        assertEquals(1, persons.size());
        assertEquals("person", persons.get(0).label);
        assertEquals(540, persons.get(0).x1);
        assertEquals(280, persons.get(0).y1);
        assertEquals(740, persons.get(0).x2);
        assertEquals(680, persons.get(0).y2);

        Map<Integer, String> vehicleMap = new HashMap<>();
        vehicleMap.put(2, "Car");
        List<YoloPostProcessor.DetectionBox> vehicles = YoloPostProcessor.decode(
                raw, 640, 480, 1280, 960, vehicleMap, 0.25f, 0.45f
        );
        assertEquals(1, vehicles.size());
        assertEquals("Car", vehicles.get(0).label);
    }

    @Test
    public void faceMaskSsdHelper_generates5972AnchorsAndDecodesMask() {
        float[][] anchors = FaceMaskSsdHelper.generateAnchors();
        assertEquals(5972, anchors.length);

        float[] loc = new float[5972 * 4];
        float[] cls = new float[5972 * 2];
        // 在第 5000 号锚框（较大尺度）注入一个高置信度 face_mask，第 5970 号注入 no_mask
        cls[5000 * 2] = 0.95f;
        cls[5000 * 2 + 1] = 0.05f;
        cls[5970 * 2] = 0.10f;
        cls[5970 * 2 + 1] = 0.88f;

        List<YoloPostProcessor.DetectionBox> boxes = FaceMaskSsdHelper.decodeAndFilter(
                anchors, loc, cls, 640, 480, 0.40f, 0.40f
        );
        assertEquals(2, boxes.size());
        assertEquals(FaceMaskSsdHelper.LABEL_MASK, boxes.get(0).label);
        assertEquals(FaceMaskSsdHelper.LABEL_NO_MASK, boxes.get(1).label);
        assertTrue(boxes.get(0).confidence >= 0.94f);
    }
}
