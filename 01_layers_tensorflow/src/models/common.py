"""Khung model dùng CHUNG cho mọi thí nghiệm của Phần 01.

Kiến trúc:
    Input(img_size x img_size x 3, dải [0, 255])
      -> Stem          (chuẩn hoá về [0, 1] + Conv 3x3 stride 2 -> BN -> ReLU)
      -> Khối lõi      (THAY ĐỔI giữa các model: Conv2D / DepthwiseConv2D / MHA)
      -> GlobalAvgPool
      -> Dropout
      -> Dense(num_classes, softmax)

Mỗi file model chỉ cần viết hàm `core_fn(x, cfg) -> x` rồi gọi `assemble_model(...)`.
Stem và Head giống hệt nhau giữa các model -> khác biệt kết quả đến từ khối lõi.

Quy ước đặt tên layer (để đếm tham số theo từng phần):
    - layer của Stem bắt đầu bằng "stem_"
    - layer của Head bắt đầu bằng "head_"
    - mọi layer còn lại (trừ Input) thuộc khối lõi
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

CoreFn = Callable[[tf.Tensor, dict], tf.Tensor]

STEM_PREFIX = "stem_"
HEAD_PREFIX = "head_"


def build_stem(x: tf.Tensor, filters: int) -> tf.Tensor:
    """Stem chung: Rescaling(1/255) -> Conv 3x3 stride 2 -> BN -> ReLU.

    Stem giảm kích thước 128x128 -> 64x64 để khối lõi chạy nhẹ hơn
    (đặc biệt quan trọng với attention vì chi phí tăng theo bình phương số token).

    Args:
        x: tensor ảnh [B, H, W, 3], dải [0, 255].
        filters: số kênh đầu ra của stem (`cfg["model"]["stem_filters"]`).

    Returns:
        Tensor [B, H/2, W/2, filters].
    """
    x = layers.Rescaling(1.0 / 255, name="stem_rescale")(x)
    x = layers.Conv2D(filters, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)
    return x


def build_head(x: tf.Tensor, num_classes: int, dropout: float) -> tf.Tensor:
    """Head chung: GlobalAveragePooling -> Dropout -> Dense(num_classes, softmax).

    - Đầu vào 4 chiều [B, H, W, C] (model conv)        -> GlobalAveragePooling2D.
    - Đầu vào 3 chiều [B, N, C] (model attention, token) -> GlobalAveragePooling1D.
    Hai cách này tương đương: đều lấy trung bình theo vị trí không gian.

    Lớp Dense cuối đặt `dtype="float32"` để softmax ổn định khi bật mixed precision.
    """
    rank = len(x.shape)
    if rank == 4:
        x = layers.GlobalAveragePooling2D(name="head_pool")(x)
    elif rank == 3:
        x = layers.GlobalAveragePooling1D(name="head_pool")(x)
    else:
        raise ValueError(f"Head nhận tensor 3 hoặc 4 chiều, nhận được shape {x.shape}")
    x = layers.Dropout(dropout, name="head_dropout")(x)
    return layers.Dense(num_classes, activation="softmax", dtype="float32", name="head_dense")(x)


def assemble_model(core_fn: CoreFn, cfg: dict, name: str) -> tf.keras.Model:
    """Ghép Stem -> core_fn -> Head thành một `tf.keras.Model` (chưa compile).

    Args:
        core_fn: hàm xây khối lõi, nhận (x, cfg) trả về tensor.
        cfg: toàn bộ config.
        name: tên model (dùng cho summary, checkpoint, kết quả).
    """
    img = cfg["data"]["img_size"]
    inputs = tf.keras.Input(shape=(img, img, 3), name="image")
    x = build_stem(inputs, cfg["model"]["stem_filters"])
    x = core_fn(x, cfg)
    outputs = build_head(x, cfg["data"]["num_classes"], cfg["model"]["dropout"])
    return tf.keras.Model(inputs, outputs, name=name)


def _n_weights(weights: list) -> int:
    return int(sum(np.prod(w.shape) for w in weights))


def count_params_by_part(model: tf.keras.Model) -> dict[str, int]:
    """Đếm số tham số theo từng phần (stem / core / head) dựa trên tiền tố tên layer.

    Con số quan trọng nhất để so sánh 3 layer là `core`, vì stem và head giống nhau.

    Returns:
        {"stem", "core", "head", "total", "trainable", "non_trainable"}.
        `non_trainable` chủ yếu là moving mean/variance của BatchNorm.
    """
    parts = {"stem": 0, "core": 0, "head": 0}
    for layer in model.layers:
        n = _n_weights(layer.weights)
        if layer.name.startswith(STEM_PREFIX):
            parts["stem"] += n
        elif layer.name.startswith(HEAD_PREFIX):
            parts["head"] += n
        else:
            parts["core"] += n  # Input layer có 0 tham số nên không ảnh hưởng
    parts["total"] = _n_weights(model.weights)
    parts["trainable"] = _n_weights(model.trainable_weights)
    parts["non_trainable"] = _n_weights(model.non_trainable_weights)
    return parts
