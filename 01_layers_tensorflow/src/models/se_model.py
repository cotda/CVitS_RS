"""Model `se`: conv2d + khối Squeeze-and-Excitation (layer mới: `Multiply`).

Sau mỗi khối Conv2D -> BN -> ReLU:
    GlobalAveragePooling2D -> Dense(C / ratio, relu) -> Dense(C, sigmoid) -> Multiply với feature map
Model tự tính 1 trọng số trong (0, 1) cho mỗi kênh rồi nhân vào kênh đó.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model
from .conv2d_model import conv_block


def se_block(x: tf.Tensor, ratio: int, name: str) -> tf.Tensor:
    channels = x.shape[-1]
    w = layers.GlobalAveragePooling2D(keepdims=True, name=f"{name}_se_pool")(x)
    w = layers.Dense(channels // ratio, activation="relu", name=f"{name}_se_reduce")(w)
    w = layers.Dense(channels, activation="sigmoid", name=f"{name}_se_expand")(w)
    return layers.Multiply(name=f"{name}_se_multiply")([x, w])


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """CÙNG `model.conv2d.blocks` như conv2d, thêm SE sau mỗi khối."""
    kernel_size = cfg["model"]["kernel_size"]
    ratio = int(cfg["model"]["se"]["ratio"])
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = conv_block(x, int(filters), int(stride), kernel_size, name=f"se_block{i}")
        x = se_block(x, ratio, name=f"se_block{i}")
    return x


def build_se_model(cfg: dict) -> tf.keras.Model:
    return assemble_model(build_core, cfg, name="se")
