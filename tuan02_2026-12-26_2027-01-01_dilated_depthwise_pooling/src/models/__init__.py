"""Đăng ký model tuần 02. Mỗi model = một loại khối + dilation từng khối (đọc từ `model.variants` trong config)."""

from __future__ import annotations

import re
from functools import partial
from typing import Callable

import tensorflow as tf

from .common import assemble_model
from .conv_dilated import conv_block
from .depthwise_dilated import depthwise_block
from .grouped import depthwise_group_block, depthwise_only_block, grouped_block

BLOCKS = {"depthwise": depthwise_block, "standard": conv_block, "depthwise_group": depthwise_group_block,
          "grouped": grouped_block, "depthwise_only": depthwise_only_block}


POOL_LAYERS = {"max": tf.keras.layers.MaxPooling2D, "avg": tf.keras.layers.AveragePooling2D}


def pool_name(method: str, level: int, cfg: dict) -> str:
    """Tên model mục C. Thu nhỏ bằng stride ở mức 16 chính là `separable`, nên dùng lại tên đó."""
    before = cfg["experiment_cd"]["levels"][level]
    if method == "stride":
        strides = [i for i, (_, s) in enumerate(cfg["model"]["blocks"], start=1) if s > 1]
        if before == strides:
            return "separable"
    return f"pool_{method}{level}"


def variant_of(name: str, cfg: dict) -> dict:
    """Mô tả một model: lấy từ `model.variants`, riêng `pool_<cách><mức>` của mục C dựng từ `experiment_cd`."""
    match = re.fullmatch(r"pool_(max|avg|stride)(\d+)", name)
    if not match:
        return cfg["model"]["variants"][name]
    method, before = match[1], cfg["experiment_cd"]["levels"][int(match[2])]
    # cùng số khối và số kênh như model.blocks; chỉ khối nằm trong `before` được thu nhỏ
    blocks = [[f, 2 if method == "stride" and i in before else 1]
              for i, (f, _) in enumerate(cfg["model"]["blocks"], start=1)]
    return {"conv": "depthwise", "dilations": [1] * len(blocks), "blocks": blocks,
            "pool": None if method == "stride" else {"type": method, "before": before}}


def _build(name: str, cfg: dict) -> tf.keras.Model:
    m = cfg["model"]
    variant = variant_of(name, cfg)
    pool = variant.get("pool")
    blocks = variant.get("blocks", m["blocks"])
    if len(variant["dilations"]) != len(blocks):
        raise ValueError(f"{name}: cần {len(blocks)} giá trị dilation, nhận {variant['dilations']}")
    block = BLOCKS[variant["conv"]]
    extra = {k: variant[k] for k in ("groups", "shuffle") if k in variant}

    def core(x: tf.Tensor, _: dict) -> tf.Tensor:
        for i, ((filters, stride), d) in enumerate(zip(blocks, variant["dilations"]), start=1):
            if stride > 1 and d > 1:
                raise ValueError(f"{name}, khối {i}: không dùng được stride {stride} cùng dilation {d}")
            if pool and i in pool["before"]:
                x = POOL_LAYERS[pool["type"]](2, padding="same", name=f"block{i}_pool")(x)
            x = block(x, filters, stride, d, m["kernel_size"], name=f"block{i}", **extra)
        return x

    return assemble_model(core, cfg, name=name)


MODEL_REGISTRY: dict[str, Callable[[dict], tf.keras.Model]] = {
    name: partial(_build, name) for name in ("separable", "dw_dilated2", "dw_dilated_mix", "conv2d", "dilated",
                                         "dw_group", "dw_group_shuffle", "dw_dilated_group_shuffle", "grouped", "depthwise",
                                         "separable_small",
                                         *(f"pool_{m}{n}" for m in ("max", "avg", "stride") for n in (32, 16, 8, 4)))
}


def get_model(name: str, cfg: dict) -> tf.keras.Model:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{name}' chưa được đăng ký. Có sẵn: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](cfg)


def theoretical_rf(name: str, cfg: dict) -> int:
    """Vùng nhìn tối đa (pixel ảnh vào) của một điểm ở feature map cuối, gồm cả Stem (3x3, stride 2)."""
    m, variant = cfg["model"], variant_of(name, cfg)
    pool = variant.get("pool")
    rf, jump = 3, 2
    for i, ((_, stride), d) in enumerate(zip(variant.get("blocks", m["blocks"]), variant["dilations"]), start=1):
        if pool and i in pool["before"]:  # pooling 2x2: rộng thêm một bước nhảy, bước nhảy gấp đôi
            rf += jump
            jump *= 2
        rf += d * (m["kernel_size"] - 1) * jump
        jump *= stride
    return rf
