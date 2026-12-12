"""Model `maxpool`: Conv2D, nhưng THU NHỎ bằng MaxPooling2D thay vì Conv2D stride 2.

Ở `conv2d`, khối 2 và 4 thu nhỏ feature map bằng chính lớp conv (stride 2 — "học" cách thu nhỏ).
Ở đây khối đó dùng conv stride 1 rồi `MaxPooling2D(2)`: chia feature map thành ô 2x2 và giữ giá trị LỚN NHẤT
mỗi ô (không có tham số, không học gì — giữ lại đặc trưng nổi bật nhất, bỏ phần còn lại).

Một khối:
    stride 1:  Conv2D(filters, 3x3) -> BN -> ReLU
    stride 2:  Conv2D(filters, 3x3, stride 1) -> BN -> ReLU -> MaxPooling2D(2)

Giữ nguyên số khối, số kênh (32 -> 64 -> 64 -> 128 -> 128) và đầu ra 16x16x128 như conv2d, nên số tham số
GIỐNG HỆT conv2d (287,360) — chỉ khác cách thu nhỏ. Cái giá: ở khối 2 và 4, conv chạy ở độ phân giải TRƯỚC khi
thu nhỏ (gấp 4 lần số điểm) -> phép tính của 2 khối này gấp 4 lần:
    khối 2: 64x64 x 9*32*64  = 75.5M MAC   (conv2d stride 2: 18.9M)
    khối 4: 32x32 x 9*64*128 = 75.5M MAC   (conv2d stride 2: 18.9M)
    -> lõi ~264M MAC so với ~151M của conv2d.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def maxpool_block(x: tf.Tensor, filters: int, stride: int, kernel_size: int, name: str) -> tf.Tensor:
    """Conv 3x3 stride 1 -> BN -> ReLU, rồi MaxPooling2D(stride) nếu khối cần thu nhỏ."""
    x = layers.Conv2D(filters, kernel_size, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    if stride > 1:
        x = layers.MaxPooling2D(pool_size=stride, name=f"{name}_maxpool")(x)
    return x


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: CÙNG `model.conv2d.blocks` (số kênh, vị trí thu nhỏ) như conv2d."""
    kernel_size = cfg["model"]["kernel_size"]
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = maxpool_block(x, int(filters), int(stride), kernel_size, name=f"mp_block{i}")
    return x


def build_maxpool_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="maxpool")
