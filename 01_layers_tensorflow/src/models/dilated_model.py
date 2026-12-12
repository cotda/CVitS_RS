"""Model `dilated`: khối lõi dùng Conv2D giãn (`dilation_rate`).

Một khối:
    Conv2D(filters, 3x3, stride s, dilation d) -> BN -> ReLU

Dilated conv: vẫn 9 trọng số của filter 3x3 nhưng đặt cách nhau d pixel -> phủ vùng (2d+1) x (2d+1)
(d = 2: phủ 5x5) mà KHÔNG thêm tham số, KHÔNG thêm phép tính. Đổi lại: bỏ qua các pixel nằm giữa
(hiệu ứng "lưới" / gridding).

Keras không cho dùng stride > 1 cùng dilation > 1, nên chỉ giãn ở các khối stride 1 (khối 1, 3, 5);
khối stride 2 giữ dilation 1. Số kênh, stride, số tham số GIỐNG HỆT conv2d (287,360) -> chỉ khác vùng nhìn.

Vùng nhìn lý thuyết (receptive field) của điểm ở feature map cuối, tính theo pixel ảnh vào 128x128:
    RF += (k_hiệu_dụng - 1) * jump,   k_hiệu_dụng = d*(k-1) + 1,  jump = tích các stride phía trước
             stem   khối1   khối2   khối3   khối4   khối5
    conv2d:    3  ->   7  ->  11  ->  19  ->  27  ->  43   pixel
    dilated:   3  ->  11  ->  15  ->  31  ->  39  ->  71   pixel
So với vùng nhìn hiệu dụng (ERF) đã đo: conv2d chỉ ~7% diện tích ảnh -> dilated sẽ rộng hơn bao nhiêu?
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def dilated_block(x: tf.Tensor, filters: int, stride: int, kernel_size: int, dilation: int, name: str) -> tf.Tensor:
    """Một khối Conv2D giãn -> BN -> ReLU. Khối stride > 1 tự dùng dilation 1 (Keras không hỗ trợ cả hai)."""
    d = dilation if stride == 1 else 1
    x = layers.Conv2D(filters, kernel_size, strides=stride, dilation_rate=d, padding="same",
                      use_bias=False, name=f"{name}_dconv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: dùng CÙNG `model.conv2d.blocks` (số kênh, stride) như conv2d, chỉ thêm dilation."""
    kernel_size, dilation = cfg["model"]["kernel_size"], int(cfg["model"]["dilated"]["dilation_rate"])
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = dilated_block(x, int(filters), int(stride), kernel_size, dilation, name=f"dil_block{i}")
    return x


def build_dilated_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="dilated")
