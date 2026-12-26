"""Model `conv2d`: khối lõi dùng Conv2D thường.

Một khối:
    Conv2D(filters, k x k, stride s) -> BN -> ReLU

Để so sánh công bằng với `depthwise`, model này dùng CÙNG số khối, CÙNG stride và
CÙNG số kênh ra mỗi khối (32 -> 64 -> 64 -> 128 -> 128). Hai model chỉ khác nhau đúng
ở loại layer: Conv2D vừa lọc không gian vừa TRỘN KÊNH, DepthwiseConv2D chỉ lọc không gian.

Cấu hình mặc định (stem 32 kênh, k = 3), tính tay để đối chiếu với model.summary():

    khối  filters stride  kênh vào -> ra   kích thước   tham số Conv     tham số BN
    1       32      1        32 -> 32      64x64        3*3*32*32 =   9,216    128
    2       64      2        32 -> 64      32x32        3*3*32*64 =  18,432    256
    3       64      1        64 -> 64      32x32        3*3*64*64 =  36,864    256
    4      128      2        64 -> 128     16x16        3*3*64*128=  73,728    512
    5      128      1       128 -> 128     16x16        3*3*128*128=147,456    512
                                                                   -------  -----
                                                   tổng lõi:       285,696 + 1,664 = 287,360

So với depthwise (lõi 5,408 tham số): nhiều hơn ~53 lần — mỗi khối Conv2D có
k*k*C_in*C_out tham số, còn DepthwiseConv2D chỉ có k*k*C_in*m.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def conv_block(x: tf.Tensor, filters: int, stride: int, kernel_size: int, name: str) -> tf.Tensor:
    """Một khối Conv2D -> BN -> ReLU.

    `use_bias=False` vì BatchNorm ngay sau đã có tham số dịch (beta), giống model depthwise.

    Args:
        x: tensor [B, H, W, C_in].
        filters: số kênh đầu ra C_out.
        stride: 1 giữ kích thước, 2 giảm một nửa.
        kernel_size: kích thước kernel (3 -> 3x3).
        name: tiền tố tên layer, ví dụ "conv_block1".

    Returns:
        Tensor [B, H/stride, W/stride, filters].
    """
    x = layers.Conv2D(
        filters,
        kernel_size,
        strides=stride,
        padding="same",
        use_bias=False,
        name=f"{name}_conv",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: chồng các `conv_block` theo `cfg["model"]["conv2d"]["blocks"]`."""
    kernel_size = cfg["model"]["kernel_size"]
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = conv_block(x, int(filters), int(stride), kernel_size, name=f"conv_block{i}")
    return x


def build_conv2d_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="conv2d")
