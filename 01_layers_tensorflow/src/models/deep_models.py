"""Model `plain_deep` và `residual_deep`: cùng một mạng Conv2D SÂU, chỉ khác có / không có nối tắt.

Mục đích: model `residual` (5 khối) có thể không khác conv2d nhiều vì mạng còn nông. Lợi ích chính của
nối tắt là ở mạng SÂU — mạng thường (plain) càng sâu càng khó train: gradient phải nhân qua rất nhiều lớp
nên yếu dần ở các lớp đầu, có khi train accuracy còn THẤP HƠN mạng nông (hiện tượng "degradation" trong
bài báo ResNet). Nối tắt cho gradient đi thẳng qua phép cộng.

Cấu trúc (đọc từ `model.deep` trong config): 3 mức kênh `stage_filters` = [32, 64, 128], mỗi mức
`blocks_per_stage` khối Conv2D 3x3 -> BN -> ReLU; khối đầu của mức 2 và 3 có stride 2 (giống conv2d).
    blocks_per_stage = 6  ->  18 khối conv trong lõi (conv2d chỉ có 5), đầu ra vẫn 16x16x128.
`residual_deep` thêm `+ x` ở mọi khối cùng kích thước (16/18 khối); 2 khối giảm kích thước không có nối tắt,
không dùng nhánh chiếu 1x1 -> số tham số GIỐNG HỆT `plain_deep`.

Số tham số lõi (blocks_per_stage = 6), BN 4 tham số/kênh:
    mức 1: 6 x (9*32*32 + 128)                         =  56,064
    mức 2: (9*32*64 + 256) + 5 x (9*64*64 + 256)       = 204,288
    mức 3: (9*64*128 + 512) + 5 x (9*128*128 + 512)    = 814,080
                                                 tổng  = 1,074,432
"""

from __future__ import annotations

import tensorflow as tf

from .common import assemble_model
from .conv2d_model import conv_block
from .residual_model import residual_block


def deep_blocks(cfg: dict) -> list[tuple[int, int]]:
    """Danh sách (filters, stride) của mạng sâu theo `model.deep`."""
    d = cfg["model"]["deep"]
    blocks = []
    for s, filters in enumerate(d["stage_filters"]):
        for b in range(int(d["blocks_per_stage"])):
            blocks.append((int(filters), 2 if (s > 0 and b == 0) else 1))
    return blocks


def build_plain_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    for i, (filters, stride) in enumerate(deep_blocks(cfg), start=1):
        x = conv_block(x, filters, stride, cfg["model"]["kernel_size"], name=f"plain_block{i}")
    return x


def build_residual_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    for i, (filters, stride) in enumerate(deep_blocks(cfg), start=1):
        x = residual_block(x, filters, stride, cfg["model"]["kernel_size"], name=f"resd_block{i}")
    return x


def build_plain_deep_model(cfg: dict) -> tf.keras.Model:
    """Mạng thường 18 khối: Stem -> 18 x (Conv -> BN -> ReLU) -> Head."""
    return assemble_model(build_plain_core, cfg, name="plain_deep")


def build_residual_deep_model(cfg: dict) -> tf.keras.Model:
    """Cùng mạng 18 khối nhưng có nối tắt Add ở các khối cùng kích thước."""
    return assemble_model(build_residual_core, cfg, name="residual_deep")
