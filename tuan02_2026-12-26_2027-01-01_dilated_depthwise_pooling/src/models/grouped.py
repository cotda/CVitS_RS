"""Khối cho mục B: grouped + depthwise, và hai model đối chứng (từng layer đứng riêng).

Depthwise đã chia nhóm ở mức tối đa (mỗi kênh một nhóm), nên chỗ ghép grouped là Conv 1x1 đi sau:

    DepthwiseConv2D -> BN -> ReLU -> Conv 1x1 (groups=g) -> [xáo kênh] -> BN -> ReLU
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


@tf.keras.utils.register_keras_serializable(package="foodai")
class ChannelShuffle(layers.Layer):
    """Xáo kênh kiểu ShuffleNet: mỗi nhóm ở lớp sau nhận được kênh từ mọi nhóm của lớp trước.

    Ví dụ 2 nhóm, kênh [a1 a2 a3 | b1 b2 b3] -> [a1 b1 a2 | b2 a3 b3]. Không có tham số.
    """

    def __init__(self, groups: int, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups

    def call(self, x):
        _, h, w, c = x.shape
        x = tf.reshape(x, (-1, h, w, self.groups, c // self.groups))
        x = tf.transpose(x, (0, 1, 2, 4, 3))
        return tf.reshape(x, (-1, h, w, c))

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return {**super().get_config(), "groups": self.groups}


def depthwise_group_block(x, filters: int, stride: int, dilation: int, kernel_size: int, name: str,
                          groups: int, shuffle: bool):
    """Depthwise rồi Conv 1x1 chia `groups` nhóm, tuỳ chọn xáo kênh."""
    x = layers.DepthwiseConv2D(kernel_size, strides=stride, dilation_rate=dilation, padding="same",
                               use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(name=f"{name}_dw_relu")(x)
    x = layers.Conv2D(filters, 1, groups=groups, use_bias=False, name=f"{name}_pw")(x)
    if shuffle:
        x = ChannelShuffle(groups, name=f"{name}_shuffle")(x)
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    return layers.ReLU(name=f"{name}_pw_relu")(x)


def grouped_block(x, filters: int, stride: int, dilation: int, kernel_size: int, name: str, groups: int):
    """Conv2D(groups=g) -> BN -> ReLU, giống model `grouped` tuần 01."""
    x = layers.Conv2D(filters, kernel_size, strides=stride, dilation_rate=dilation, padding="same",
                      groups=groups, use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def depthwise_only_block(x, filters: int, stride: int, dilation: int, kernel_size: int, name: str):
    """Chỉ DepthwiseConv2D, số kênh tăng qua depth_multiplier, giống model `depthwise` tuần 01."""
    x = layers.DepthwiseConv2D(kernel_size, strides=stride, dilation_rate=dilation, padding="same",
                               depth_multiplier=filters // x.shape[-1], use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)
