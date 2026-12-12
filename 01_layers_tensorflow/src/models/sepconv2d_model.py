"""Model `sepconv2d`: khối lõi dùng layer có sẵn `tf.keras.layers.SeparableConv2D`.

Một khối:
    SeparableConv2D(filters, k x k, stride s) -> BN -> ReLU

SeparableConv2D = DepthwiseConv2D (k x k, lọc không gian từng kênh) + Conv 1x1 (trộn kênh) gói trong MỘT layer.
Mục đích: đối chiếu với model `separable` (tự ghép DepthwiseConv2D -> BN -> ReLU -> Conv 1x1 -> BN -> ReLU,
51.0% test, 37,568 tham số lõi). Khác biệt duy nhất: layer có sẵn KHÔNG có BN + ReLU ở giữa depthwise và 1x1
(phép biến đổi tuyến tính liền nhau), nên mỗi khối chỉ có 1 BN + 1 ReLU.

Cấu hình mặc định (cùng số kênh / stride với conv2d):

    khối  kênh vào -> ra  kích thước  DW 9*C_in  PW C_in*C_out   BN
    1        32 -> 32     64x64          288       1,024         128
    2        32 -> 64     32x32          288       2,048         256
    3        64 -> 64     32x32          576       4,096         256
    4        64 -> 128    16x16          576       8,192         512
    5       128 -> 128    16x16        1,152      16,384         512
                                       -----      ------       -----
                          tổng lõi:    2,880  +   31,744   +   1,664 = 36,288   (separable: 37,568)
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def sepconv_block(x: tf.Tensor, filters: int, stride: int, kernel_size: int, name: str) -> tf.Tensor:
    """Một khối SeparableConv2D -> BN -> ReLU."""
    x = layers.SeparableConv2D(filters, kernel_size, strides=stride, padding="same",
                               use_bias=False, name=f"{name}_sepconv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: dùng CÙNG `model.conv2d.blocks` (số kênh, stride) như conv2d."""
    kernel_size = cfg["model"]["kernel_size"]
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = sepconv_block(x, int(filters), int(stride), kernel_size, name=f"sepc_block{i}")
    return x


def build_sepconv2d_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="sepconv2d")
