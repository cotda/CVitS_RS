"""Model `spatialdropout`: conv2d + `SpatialDropout2D` sau mỗi khối.

Khi train, mỗi bước tắt ngẫu nhiên NGUYÊN một số kênh; khi suy luận layer không làm gì. Không có tham số.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model
from .conv2d_model import conv_block


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """CÙNG `model.conv2d.blocks` như conv2d, thêm SpatialDropout2D sau mỗi khối."""
    kernel_size = cfg["model"]["kernel_size"]
    rate = float(cfg["model"]["spatialdropout"]["rate"])
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = conv_block(x, int(filters), int(stride), kernel_size, name=f"sd_block{i}")
        x = layers.SpatialDropout2D(rate, name=f"sd_block{i}_drop")(x)
    return x


def build_spatialdropout_model(cfg: dict) -> tf.keras.Model:
    return assemble_model(build_core, cfg, name="spatialdropout")
