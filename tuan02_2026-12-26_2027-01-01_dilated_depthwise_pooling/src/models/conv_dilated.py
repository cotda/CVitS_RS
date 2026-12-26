"""Khối Conv2D thường, có thể giãn: Conv2D(k x k, stride s, dilation d) -> BN -> ReLU.

Dùng cho hai model đối chứng `conv2d` (d = 1) và `dilated` (d = 2), giống model cùng tên ở tuần 01.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


def conv_block(x: tf.Tensor, filters: int, stride: int, dilation: int, kernel_size: int, name: str) -> tf.Tensor:
    """[B, H, W, C] -> [B, H/stride, W/stride, filters]."""
    x = layers.Conv2D(filters, kernel_size, strides=stride, dilation_rate=dilation, padding="same",
                      use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)
