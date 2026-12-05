"""Đăng ký các model của Phần 01.

`MODEL_REGISTRY` ánh xạ tên model (giá trị của `--model`) -> hàm build nhận `cfg` và trả về
`tf.keras.Model` chưa compile.

Thứ tự làm: `depthwise` trước, sau đó mới thêm `conv2d`, `attention`, `effnet`.
"""

from __future__ import annotations

from typing import Callable

import tensorflow as tf

from .attention_model import build_attention_model
from .conv2d_model import build_conv2d_model
from .depthwise_model import build_depthwise_model
from .separable_model import build_separable_model

MODEL_REGISTRY: dict[str, Callable[[dict], tf.keras.Model]] = {
    "depthwise": build_depthwise_model,
    "conv2d": build_conv2d_model,
    "attention": build_attention_model,
    "separable": build_separable_model,  # depthwise + Conv 1x1 (thí nghiệm bổ sung)
    # TODO: "effnet": build_effnet_model,       (src/models/effnet_model.py — EfficientNetB0 pretrain)
}


def get_model(name: str, cfg: dict) -> tf.keras.Model:
    """Build model theo tên.

    Raises:
        ValueError: nếu tên chưa có trong `MODEL_REGISTRY`.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{name}' chưa được đăng ký. Có sẵn: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](cfg)
