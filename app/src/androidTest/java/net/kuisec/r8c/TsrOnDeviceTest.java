package net.kuisec.r8c;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.util.Log;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import com.kuisec.rec.plugin.results.RecResult;

import net.kuisec.r8c.rec.OpenCvTsrRecognizer;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.opencv.android.OpenCVLoader;

import java.io.File;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.Assert.assertTrue;

/**
 * 真机端侧 TSR 多边形识别实测（读取外部私有目录 test_imgs/ 下的参考图与实拍图）。
 */
@RunWith(AndroidJUnit4.class)
public class TsrOnDeviceTest {

    private static final String TAG = "TsrOnDeviceTest";

    @Test
    public void verifyPolygonsOnDevice() {
        assertTrue("OpenCV init failed", OpenCVLoader.initDebug());
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        File testDir = new File(context.getFilesDir(), "test_imgs");
        File[] files = testDir.listFiles();
        if (files == null || files.length == 0) {
            Log.i(TAG, "No files in " + testDir.getAbsolutePath() + ", skipping sample assertions.");
            return;
        }
        Arrays.sort(files);

        OpenCvTsrRecognizer recognizer = new OpenCvTsrRecognizer(context);
        try {
            for (File f : files) {
                if (!f.getName().endsWith(".png") && !f.getName().endsWith(".jpg")) {
                    continue;
                }
                Bitmap bmp = BitmapFactory.decodeFile(f.getAbsolutePath());
                assertTrue("Failed to decode " + f.getName(), bmp != null);
                long t0 = System.currentTimeMillis();
                List<RecResult> results = recognizer.detect(bmp);
                long cost = System.currentTimeMillis() - t0;
                bmp.recycle();

                Map<String, Integer> counts = new LinkedHashMap<>();
                for (RecResult r : results) {
                    counts.put(r.getLabel(), counts.getOrDefault(r.getLabel(), 0) + 1);
                }
                Log.i(TAG, f.getName() + " -> total=" + results.size() + " (" + cost + "ms) " + counts);
                assertTrue(f.getName() + " detected too few shapes: " + results.size() + " " + counts,
                        results.size() >= 12);
                assertTrue(f.getName() + " missed Circle: " + counts,
                        counts.getOrDefault("Circle", 0) >= 2);
            }
        } finally {
            recognizer.close();
        }
    }
}
