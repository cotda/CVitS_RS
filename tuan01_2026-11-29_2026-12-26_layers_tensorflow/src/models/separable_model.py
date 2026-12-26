"""Model `separable`: DepthwiseConv2D + Conv 1x1 (depthwise separable, khối của MobileNetV1).

Một khối:
    DepthwiseConv2D(k x k, stride s, depth_multiplier 1) -> BN -> ReLU      (lọc không gian, từng kênh)
    Conv2D(1 x 1, filters)                               -> BN -> ReLU      (trộn kênh, đổi số kênh)

Thí nghiệm này trả lời: model `depthwise` thấp hơn `conv2d` ~14 điểm là do THIẾU TRỘN KÊNH?
Thêm Conv 1x1 (pointwise) vào sau mỗi DepthwiseConv2D để trộn kênh, giữ nguyên mọi thứ khác:
CÙNG số khối, stride và số kênh ra (32 -> 64 -> 64 -> 128 -> 128) như `depthwise` và `conv2d`.

Khác `depthwise`: số kênh tăng qua Conv 1x1 (depth_multiplier luôn = 1), không qua depth_multiplier.
Giống `tf.keras.layers.SeparableConv2D` nhưng có BN + ReLU ở giữa DW và 1x1 (như MobileNetV1),
và tách rời 2 layer để thấy rõ từng phần.

Cấu hình mặc định (stem 32 kênh, k = 3), tính tay để đối chiếu với model.summary():

    khối filters stride  kênh vào -> ra  kích thước  DW 3x3*C_in  PW C_in*C_out  BN (2 lớp)   tổng
    1      32      1        32 -> 32     64x64          288         1,024          256       1,568
    2      64      2        32 -> 64     32x32          288         2,048          384       2,720
    3      64      1        64 -> 64     32x32          576         4,096          512       5,184
    4     128      2        64 -> 128    16x16          576         8,192          768       9,536
    5     128      1       128 -> 128    16x16        1,152        16,384        1,024      18,560
                                                     -----        ------        -----      ------
                                         tổng lõi:   2,880   +    31,744   +    2,944  =  37,568

So sánh lõi: depthwise 5,408  <  separable 37,568  <  conv2d 287,360 (~7.6 lần ít hơn conv2d).
Phép nhân-cộng của lõi: DW ~2.5M + PW ~16.8M ~= 19.3M (conv2d ~151M) — phần lớn nằm ở Conv 1x1.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def separable_block(x: tf.Tensor, filters: int, stride: int, kernel_size: int, name: str) -> tf.Tensor:
    """Một khối DepthwiseConv2D -> BN -> ReLU -> Conv 1x1 -> BN -> ReLU.

    `use_bias=False` vì BatchNorm ngay sau đã có tham số dịch (beta), giống 2 model kia.

    Args:
        x: tensor [B, H, W, C_in].
        filters: số kênh đầu ra C_out (do Conv 1x1 quyết định).
        stride: stride của DepthwiseConv2D (1 giữ kích thước, 2 giảm một nửa).
        kernel_size: kích thước kernel depthwise (3 -> 3x3).
        name: tiền tố tên layer, ví dụ "sep_block1".

    Returns:
        Tensor [B, H/stride, W/stride, filters].
    """
    x = layers.DepthwiseConv2D(kernel_size, strides=stride, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(name=f"{name}_dw_relu")(x)
    x = layers.Conv2D(filters, 1, use_bias=False, name=f"{name}_pw")(x)  # Conv 1x1: trộn kênh
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    x = layers.ReLU(name=f"{name}_pw_relu")(x)
    return x


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: chồng các `separable_block` theo `cfg["model"]["separable"]["blocks"]`."""
    kernel_size = cfg["model"]["kernel_size"]
    for i, (filters, stride) in enumerate(cfg["model"]["separable"]["blocks"], start=1):
        x = separable_block(x, int(filters), int(stride), kernel_size, name=f"sep_block{i}")
    return x


def build_separable_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="separable")
