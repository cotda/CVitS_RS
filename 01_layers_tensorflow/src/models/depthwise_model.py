"""Model `depthwise`: khối lõi chỉ dùng DepthwiseConv2D (chưa có Conv 1x1).

Một khối:
    DepthwiseConv2D(k x k, stride s, depth_multiplier m) -> BN -> ReLU

Đặc điểm cần nhớ khi phân tích kết quả:
    - DepthwiseConv2D lọc không gian RIÊNG từng kênh, KHÔNG trộn thông tin giữa các kênh.
      Trong model này, chỉ Stem (Conv2D) và Head (Dense) là có trộn kênh.
    - Không có Conv 1x1 nên số kênh chỉ thay đổi qua `depth_multiplier`:
      C_out = C_in * m  (m = 1 giữ nguyên số kênh, m = 2 gấp đôi).
    - Số tham số mỗi khối (bỏ BN): k*k*C_in*m
      So với Conv2D cùng số kênh ra:  k*k*C_in*C_out  -> ít hơn C_in lần.

Cấu hình mặc định (stem 32 kênh, k = 3), tính tay để đối chiếu với model.summary():

    khối   m  stride  kênh vào -> ra   kích thước    tham số DW   tham số BN
    1      1    1        32 -> 32      64x64          288          128
    2      2    2        32 -> 64      32x32          576          256
    3      1    1        64 -> 64      32x32          576          256
    4      2    2        64 -> 128     16x16         1152          512
    5      1    1       128 -> 128     16x16         1152          512
                                                  ------        -----
                                        tổng lõi:   3744   +    1664 = 5408

Để so sánh công bằng, model `conv2d` sau này nên dùng CÙNG số khối, stride và số kênh ra
(32, 64, 64, 128, 128) — khi đó chỉ khác nhau đúng ở loại layer.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def depthwise_block(x: tf.Tensor, depth_multiplier: int, stride: int, kernel_size: int, name: str) -> tf.Tensor:
    """Một khối DepthwiseConv2D -> BN -> ReLU.

    `use_bias=False` vì BatchNorm ngay sau đã có tham số dịch (beta), bias là thừa.

    Args:
        x: tensor [B, H, W, C_in].
        depth_multiplier: số kernel cho mỗi kênh vào; kênh ra = C_in * depth_multiplier.
        stride: stride của DepthwiseConv2D (1 giữ kích thước, 2 giảm một nửa).
        kernel_size: kích thước kernel (3 -> 3x3).
        name: tiền tố tên layer, ví dụ "dw_block1".

    Returns:
        Tensor [B, H/stride, W/stride, C_in * depth_multiplier].
    """
    x = layers.DepthwiseConv2D(
        kernel_size,
        strides=stride,
        depth_multiplier=depth_multiplier,
        padding="same",
        use_bias=False,
        name=f"{name}_dw",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: chồng các `depthwise_block` theo `cfg["model"]["depthwise"]["blocks"]`."""
    kernel_size = cfg["model"]["kernel_size"]
    for i, (multiplier, stride) in enumerate(cfg["model"]["depthwise"]["blocks"], start=1):
        x = depthwise_block(x, int(multiplier), int(stride), kernel_size, name=f"dw_block{i}")
    return x


def build_depthwise_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="depthwise")
