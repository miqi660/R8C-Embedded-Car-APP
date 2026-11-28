package net.kuisec.r8c.rec;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;

/**
 * 将 assets/models/ 下的模型与模板文件解包到本地私有目录，供 ONNX Runtime 与 OpenCV DNN 直接加载。
 */
final class ModelAssetHelper {

    private ModelAssetHelper() {
    }

    static File copyAssetToFilesDir(Context context, String assetPath) throws IOException {
        File outFile = new File(context.getFilesDir(), assetPath);
        File parent = outFile.getParentFile();
        if (parent != null && !parent.exists()) {
            //noinspection ResultOfMethodCallIgnored
            parent.mkdirs();
        }

        long expectedLen = -1L;
        try (AssetFileDescriptor afd = context.getAssets().openFd(assetPath)) {
            expectedLen = afd.getLength();
        } catch (IOException ignored) {
            // 压缩资源无法通过 openFd 获取长度时，按非空文件缓存判断
        }

        if (outFile.exists() && outFile.length() > 0 && (expectedLen < 0 || outFile.length() == expectedLen)) {
            return outFile;
        }

        File tmpFile = new File(outFile.getAbsolutePath() + ".tmp");
        try (InputStream is = context.getAssets().open(assetPath);
             FileOutputStream fos = new FileOutputStream(tmpFile)) {
            byte[] buf = new byte[64 * 1024];
            int n;
            while ((n = is.read(buf)) > 0) {
                fos.write(buf, 0, n);
            }
            fos.flush();
        }
        if (outFile.exists()) {
            //noinspection ResultOfMethodCallIgnored
            outFile.delete();
        }
        if (!tmpFile.renameTo(outFile)) {
            throw new IOException("重命名模型缓存文件失败：" + outFile.getAbsolutePath());
        }
        return outFile;
    }

    static Mat loadAssetGrayMat(Context context, String assetPath) throws IOException {
        try (InputStream is = context.getAssets().open(assetPath)) {
            Bitmap bmp = BitmapFactory.decodeStream(is);
            if (bmp == null) {
                throw new IOException("无法解码模板图片：" + assetPath);
            }
            Mat rgba = new Mat();
            Mat gray = new Mat();
            try {
                Utils.bitmapToMat(bmp, rgba);
                Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY);
                return gray;
            } finally {
                rgba.release();
                bmp.recycle();
            }
        }
    }
}
