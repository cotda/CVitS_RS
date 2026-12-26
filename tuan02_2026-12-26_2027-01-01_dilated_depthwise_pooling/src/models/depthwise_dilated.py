"""Khối depthwise + Conv 1x1, có thể giãn (dilated) lớp depthwise.

Một khối:
    DepthwiseConv2D(k x k, stride s, dilation d) -> BN -> ReLU     lọc không gian, từng kênh
    Conv2D(1 x 1, filters)                       -> BN -> ReLU     trộn kênh

Dùng cho `separable` (d = 1), `dw_dilated2` (d = 2) và `dw_dilated_mix` (d tăng dần). Dilation không thêm
tham số, nên cả ba có cùng 37.568 tham số lõi và chỉ khác vùng nhìn.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


def depthwise_block(x: tf.Tensor, filters: int, stride: int, dilation: int, kernel_size: int, name: str) -> tf.Tensor:
    """[B, H, W, C] -> [B, H/stride, W/stride, filters]."""
    x = layers.DepthwiseConv2D(kernel_size, strides=stride, dilation_rate=dilation, padding="same",
                               use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(name=f"{name}_dw_relu")(x)
    x = layers.Conv2D(filters, 1, use_bias=False, name=f"{name}_pw")(x)
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    return layers.ReLU(name=f"{name}_pw_relu")(x)
