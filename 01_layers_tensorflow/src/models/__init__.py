"""Đăng ký các model của Phần 01.

`MODEL_REGISTRY` ánh xạ tên model (giá trị của `--model`) -> hàm build nhận `cfg` và trả về
`tf.keras.Model` chưa compile.

Thứ tự làm: `depthwise` trước, sau đó mới thêm `conv2d`, `attention`, `effnet`.
"""

from __future__ import annotations

from typing import Callable

import tensorflow as tf

from .attention_model import build_attention_model
from .autoencoder_models import build_ae_transpose_model, build_ae_upsample_model
from .conv2d_model import build_conv2d_model
from .deep_models import build_plain_deep_model, build_residual_deep_model
from .depthwise_model import build_depthwise_model
from .dilated_model import build_dilated_model
from .grouped_model import build_grouped_model
from .maxpool_model import build_maxpool_model
from .residual_model import build_residual_model
from .se_model import build_se_model
from .separable_model import build_separable_model
from .sepconv2d_model import build_sepconv2d_model
from .spatialdropout_model import build_spatialdropout_model

MODEL_REGISTRY: dict[str, Callable[[dict], tf.keras.Model]] = {
    "depthwise": build_depthwise_model,
    "conv2d": build_conv2d_model,
    "attention": build_attention_model,
    "separable": build_separable_model,  # depthwise + Conv 1x1 (thí nghiệm bổ sung)
    # Đợt 2: 4 biến thể của Conv2D, CÙNG số khối / stride / số kênh, mỗi model đổi đúng 1 yếu tố
    "grouped": build_grouped_model,      # Conv2D(groups=g)
    "sepconv2d": build_sepconv2d_model,  # layer SeparableConv2D có sẵn của Keras
    "dilated": build_dilated_model,      # Conv2D(dilation_rate=d)
    "residual": build_residual_model,    # Conv2D + nối tắt Add
    # Mạng sâu 18 khối: chỉ khác có / không có nối tắt -> thấy lợi ích của residual khi mạng sâu
    "plain_deep": build_plain_deep_model,
    "residual_deep": build_residual_deep_model,
    # Đợt 3: layer thu nhỏ / phóng to
    "maxpool": build_maxpool_model,      # A: thu nhỏ bằng MaxPooling2D thay vì Conv2D stride 2 (phân loại)
    "ae_transpose": build_ae_transpose_model,  # B: autoencoder phóng to bằng Conv2DTranspose (src/train_ae.py)
    "ae_upsample": build_ae_upsample_model,    # B: autoencoder phóng to bằng UpSampling2D + Conv2D
    # Layer 11, 12: conv2d + 1 layer mới
    "se": build_se_model,                          # Squeeze-and-Excitation (Multiply)
    "spatialdropout": build_spatialdropout_model,  # SpatialDropout2D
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
