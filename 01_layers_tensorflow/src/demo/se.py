"""Demo `Multiply` (Squeeze-and-Excitation): trọng số từng kênh mà model ĐÃ TRAIN gán cho một ảnh.

Chạy (cần checkpoint của `python -m src.train --model se`):
    python -m src.demo.se [--checkpoint checkpoints/se.keras] [--image duong_dan_anh]
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/se.keras")
    parser.add_argument("--image", default="figures/demo/sample_food.png")
    parser.add_argument("--out", default="figures/demo/se.png")
    parser.add_argument("--block", type=int, default=1, help="Khối SE cần xem (1 = độ phân giải cao nhất)")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.checkpoint, compile=False)
    size = model.input_shape[1]
    img = np.asarray(Image.open(args.image).convert("RGB").resize((size, size)), dtype="float32")
    name = f"se_block{args.block}"
    probe = tf.keras.Model(model.input, [model.get_layer(f"{name}_relu").output,
                                         model.get_layer(f"{name}_se_expand").output])
    maps, weights = probe(img[None], training=False)
    maps = np.asarray(maps, dtype="float32")[0]
    weights = np.asarray(weights, dtype="float32").reshape(-1)

    order = np.argsort(weights)
    picked = list(order[::-1][:3]) + list(order[:3])  # 3 kênh trọng số cao nhất, 3 kênh thấp nhất
    vmax = float(np.percentile(maps, 99)) or 1.0

    fig = plt.figure(figsize=(14, 7.5))
    grid = fig.add_gridspec(3, 6, height_ratios=[1.3, 1, 1], hspace=0.35)
    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(img / 255.0)
    ax.set_title("Ảnh gốc")
    ax.axis("off")
    ax = fig.add_subplot(grid[0, 1:])
    colors = ["#c7c7c7"] * len(weights)
    for k, c in enumerate(picked):
        colors[c] = "#2ca02c" if k < 3 else "#d62728"
    ax.bar(range(len(weights)), weights, color=colors)
    ax.set_ylim(0, 1)
    ax.set_xlabel("kênh")
    ax.set_title(f"Trọng số model gán cho {len(weights)} kênh (xanh: cao nhất, đỏ: thấp nhất)")
    for k, c in enumerate(picked):
        for row, data, label in [(1, maps[..., c], "trước"), (2, maps[..., c] * weights[c], "sau")]:
            ax = fig.add_subplot(grid[row, k])
            ax.imshow(data, cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(f"kênh {c}, {label}" + (f" (x {weights[c]:.2f})" if row == 2 else ""), fontsize=10)
            ax.axis("off")
    fig.suptitle("Multiply (SE): model tự chấm điểm từng kênh rồi nhân vào", fontsize=15, fontweight="bold")
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"Đã lưu {args.out} | trọng số min {weights.min():.3f} max {weights.max():.3f}")


if __name__ == "__main__":
    main()
