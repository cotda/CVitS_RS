"""Đăng ký model tuần 02. Mỗi model = một loại khối + dilation từng khối (đọc từ `model.variants` trong config)."""

from __future__ import annotations

from functools import partial
from typing import Callable

import tensorflow as tf

from .common import assemble_model
from .conv_dilated import conv_block
from .depthwise_dilated import depthwise_block
from .grouped import depthwise_group_block, depthwise_only_block, grouped_block

BLOCKS = {"depthwise": depthwise_block, "standard": conv_block, "depthwise_group": depthwise_group_block,
          "grouped": grouped_block, "depthwise_only": depthwise_only_block}


def _build(name: str, cfg: dict) -> tf.keras.Model:
    m = cfg["model"]
    variant = m["variants"][name]
    blocks = variant.get("blocks", m["blocks"])
    if len(variant["dilations"]) != len(blocks):
        raise ValueError(f"{name}: cần {len(blocks)} giá trị dilation, nhận {variant['dilations']}")
    block = BLOCKS[variant["conv"]]
    extra = {k: variant[k] for k in ("groups", "shuffle") if k in variant}

    def core(x: tf.Tensor, _: dict) -> tf.Tensor:
        for i, ((filters, stride), d) in enumerate(zip(blocks, variant["dilations"]), start=1):
            if stride > 1 and d > 1:
                raise ValueError(f"{name}, khối {i}: không dùng được stride {stride} cùng dilation {d}")
            x = block(x, filters, stride, d, m["kernel_size"], name=f"block{i}", **extra)
        return x

    return assemble_model(core, cfg, name=name)


MODEL_REGISTRY: dict[str, Callable[[dict], tf.keras.Model]] = {
    name: partial(_build, name) for name in ("separable", "dw_dilated2", "dw_dilated_mix", "conv2d", "dilated",
                                         "dw_group", "dw_group_shuffle", "dw_dilated_group_shuffle", "grouped", "depthwise",
                                         "separable_small")
}


def get_model(name: str, cfg: dict) -> tf.keras.Model:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{name}' chưa được đăng ký. Có sẵn: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](cfg)


def theoretical_rf(name: str, cfg: dict) -> int:
    """Vùng nhìn tối đa (pixel ảnh vào) của một điểm ở feature map cuối, gồm cả Stem (3x3, stride 2)."""
    m = cfg["model"]
    rf, jump = 3, 2
    for (_, stride), d in zip(m["blocks"], m["variants"][name]["dilations"]):
        rf += d * (m["kernel_size"] - 1) * jump
        jump *= stride
    return rf
