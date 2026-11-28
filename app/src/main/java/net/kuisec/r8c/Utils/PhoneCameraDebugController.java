package net.kuisec.r8c.Utils;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.os.SystemClock;
import android.util.Size;

import androidx.annotation.NonNull;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.core.content.ContextCompat;
import androidx.lifecycle.LifecycleOwner;

import com.google.common.util.concurrent.ListenableFuture;

import java.nio.ByteBuffer;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 手机摄像头实时取图 DEBUG 控制器（基于 CameraX ImageAnalysis RGBA_8888）。
 * 将手机摄像头实时帧转换为正向 Bitmap，直接供给主界面预览与 {@link ImgPcsUtil} 全套识别流程。
 */
public class PhoneCameraDebugController {

    public interface Callback {
        void onFrame(Bitmap bitmap);

        void onStateChanged(boolean running, boolean frontCamera, boolean frozen);

        void onError(String message);
    }

    private static final long MIN_FRAME_INTERVAL_MS = 50L;

    private final Context appContext;
    private final Callback callback;
    private final ExecutorService analysisExecutor = Executors.newSingleThreadExecutor();

    private ProcessCameraProvider cameraProvider;
    private LifecycleOwner boundLifecycleOwner;
    private volatile boolean running = false;
    private volatile boolean frozen = false;
    private volatile boolean useFrontCamera = false;
    private volatile long lastFrameMs = 0L;

    public PhoneCameraDebugController(@NonNull Context context, @NonNull Callback callback) {
        this.appContext = context.getApplicationContext();
        this.callback = callback;
    }

    public boolean isRunning() {
        return running;
    }

    public boolean isFrozen() {
        return frozen;
    }

    public boolean isUsingFrontCamera() {
        return useFrontCamera;
    }

    public void start(@NonNull LifecycleOwner lifecycleOwner) {
        this.boundLifecycleOwner = lifecycleOwner;
        this.frozen = false;
        ListenableFuture<ProcessCameraProvider> future = ProcessCameraProvider.getInstance(appContext);
        future.addListener(() -> {
            try {
                cameraProvider = future.get();
                bindAnalysis(lifecycleOwner);
            } catch (Throwable t) {
                running = false;
                callback.onError("启动手机摄像头失败：" + t.getMessage());
            }
        }, ContextCompat.getMainExecutor(appContext));
    }

    private void bindAnalysis(@NonNull LifecycleOwner lifecycleOwner) {
        if (cameraProvider == null) {
            return;
        }
        try {
            CameraSelector preferred = useFrontCamera
                    ? CameraSelector.DEFAULT_FRONT_CAMERA
                    : CameraSelector.DEFAULT_BACK_CAMERA;
            CameraSelector selector = preferred;
            if (!cameraProvider.hasCamera(preferred)) {
                CameraSelector fallback = useFrontCamera
                        ? CameraSelector.DEFAULT_BACK_CAMERA
                        : CameraSelector.DEFAULT_FRONT_CAMERA;
                if (cameraProvider.hasCamera(fallback)) {
                    useFrontCamera = !useFrontCamera;
                    selector = fallback;
                } else {
                    running = false;
                    callback.onError("当前设备未检测到可用摄像头");
                    return;
                }
            }

            ImageAnalysis analysis = new ImageAnalysis.Builder()
                    .setTargetResolution(new Size(640, 480))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build();

            analysis.setAnalyzer(analysisExecutor, this::analyzeImage);

            cameraProvider.unbindAll();
            cameraProvider.bindToLifecycle(lifecycleOwner, selector, analysis);
            running = true;
            callback.onStateChanged(true, useFrontCamera, frozen);
        } catch (Throwable t) {
            running = false;
            callback.onError("绑定手机摄像头失败：" + t.getMessage());
        }
    }

    private void analyzeImage(@NonNull ImageProxy image) {
        try {
            if (!running || frozen) {
                return;
            }
            long now = SystemClock.elapsedRealtime();
            if (now - lastFrameMs < MIN_FRAME_INTERVAL_MS) {
                return;
            }
            lastFrameMs = now;

            Bitmap frame = imageProxyRgbaToBitmap(image, useFrontCamera);
            if (frame != null) {
                callback.onFrame(frame);
            }
        } catch (Throwable t) {
            LogUtil.printSystemLog("手机摄像头", "帧解析异常：" + t.getMessage());
        } finally {
            image.close();
        }
    }

    /**
     * 安全将 RGBA_8888 ImageProxy 转为正向 Bitmap（兼容 rowStride 行对齐填充）。
     */
    private static Bitmap imageProxyRgbaToBitmap(@NonNull ImageProxy image, boolean mirrorHorizontal) {
        ImageProxy.PlaneProxy[] planes = image.getPlanes();
        if (planes.length == 0) {
            return null;
        }
        ImageProxy.PlaneProxy plane = planes[0];
        ByteBuffer buffer = plane.getBuffer();
        buffer.rewind();

        int width = image.getWidth();
        int height = image.getHeight();
        int pixelStride = plane.getPixelStride();
        int rowStride = plane.getRowStride();
        if (pixelStride <= 0 || width <= 0 || height <= 0) {
            return null;
        }

        Bitmap raw;
        if (rowStride == width * pixelStride) {
            raw = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
            raw.copyPixelsFromBuffer(buffer);
        } else {
            int paddedWidth = rowStride / pixelStride;
            Bitmap padded = Bitmap.createBitmap(paddedWidth, height, Bitmap.Config.ARGB_8888);
            padded.copyPixelsFromBuffer(buffer);
            raw = Bitmap.createBitmap(padded, 0, 0, width, height);
            padded.recycle();
        }

        int rotation = image.getImageInfo().getRotationDegrees();
        if (rotation == 0 && !mirrorHorizontal) {
            return raw;
        }

        Matrix matrix = new Matrix();
        if (rotation != 0) {
            matrix.postRotate(rotation);
        }
        if (mirrorHorizontal) {
            matrix.postScale(-1f, 1f);
        }
        Bitmap transformed = Bitmap.createBitmap(raw, 0, 0, raw.getWidth(), raw.getHeight(), matrix, true);
        if (transformed != raw) {
            raw.recycle();
        }
        return transformed;
    }

    public void toggleFacing() {
        if (!running || boundLifecycleOwner == null) {
            return;
        }
        useFrontCamera = !useFrontCamera;
        frozen = false;
        bindAnalysis(boundLifecycleOwner);
    }

    public void toggleFreeze() {
        if (!running) {
            return;
        }
        frozen = !frozen;
        callback.onStateChanged(running, useFrontCamera, frozen);
    }

    public void stop() {
        running = false;
        frozen = false;
        if (cameraProvider != null) {
            ContextCompat.getMainExecutor(appContext).execute(() -> {
                if (cameraProvider != null) {
                    cameraProvider.unbindAll();
                }
            });
        }
        callback.onStateChanged(false, useFrontCamera, false);
    }

    public void release() {
        stop();
        analysisExecutor.shutdownNow();
    }
}
