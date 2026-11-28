package net.kuisec.r8c.rec;

import android.graphics.Bitmap;

import com.kuisec.rec.plugin.results.OCRResult;

import java.util.List;

/**
 * 本地离线文字识别器接口。
 */
public interface LocalOcrRecognizer {

    /**
     * 对输入图像执行离线文字识别。
     *
     * @param bitmap 待识别图像
     * @return 按自然阅读顺序排列的识别结果列表
     */
    List<OCRResult> recognize(Bitmap bitmap);

    /**
     * 释放底层资源。
     */
    default void close() {
    }
}
