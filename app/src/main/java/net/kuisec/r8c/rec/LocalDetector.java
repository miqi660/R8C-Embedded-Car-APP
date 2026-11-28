package net.kuisec.r8c.rec;

import android.graphics.Bitmap;

import com.kuisec.rec.plugin.results.RecResult;

import java.util.List;

/**
 * 本地离线目标检测/分类识别器接口。
 */
public interface LocalDetector {

    /**
     * 对输入图像执行离线目标检测。
     *
     * @param bitmap 待识别图像
     * @return 按置信度降序排列的识别结果列表
     */
    List<RecResult> detect(Bitmap bitmap);

    /**
     * 释放底层资源。
     */
    default void close() {
    }
}
