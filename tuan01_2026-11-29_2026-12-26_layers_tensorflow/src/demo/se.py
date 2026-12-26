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


def explain(maps: np.ndarray, weights: np.ndarray, high: int, low: int, out: str) -> None:
    """Ô số: một góc 3x3 của kênh được chấm cao nhất và thấp nhất, nhân với trọng số THẬT của model."""
    h, w, _ = maps.shape
    both = np.minimum(maps[..., high], maps[..., low])
    r, c = max(((i, j) for i in range(2, h - 5) for j in range(2, w - 5)),
               key=lambda p: both[p[0]:p[0] + 3, p[1]:p[1] + 3].sum())  # ô mà cả 2 kênh đều có tín hiệu
    patches = [maps[r:r + 3, c:c + 3, k] for k in (high, low)]
    scale = 9 / max(float(p.max()) for p in patches)  # đổi về thang 0..9 cho dễ đọc
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), gridspec_kw={"width_ratios": [1, 0.8, 1]})
    for row, (k, p, label) in enumerate(zip((high, low), patches, ("cao nhất", "thấp nhất"))):
        v = p * scale
        for col, data, title in [(0, v, f"Kênh {k} (điểm {label}): trước"), (2, v * weights[k], "Sau khi nhân")]:
            axes[row, col].imshow(data, cmap="Oranges", vmin=0, vmax=12)
            for (i, j), n in np.ndenumerate(data):
                axes[row, col].text(j, i, f"{n:.1f}", ha="center", va="center", fontsize=14)
            axes[row, col].set_title(title, fontsize=13)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 1].axis("off")
        axes[row, 1].text(0.5, 0.5, f"× {weights[k]:.2f}", ha="center", va="center", fontsize=26,
                          bbox=dict(fc="#fff3c4", ec="orange", pad=0.6))
    fig.suptitle("Multiply (SE): mỗi kênh có 1 trọng số, nhân vào MỌI ô của kênh đó", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.04, "Trọng số do model đã train tính từ chính ảnh này (trung bình mỗi kênh -> Dense -> sigmoid). "
             "Giá trị kênh đổi về thang 0–9.", ha="center", fontsize=11, color="gray")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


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
    grid = fig.add_gridspec(3, 6, height_ratios=[1.3, 1, 1], hspace=0.55)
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
    explain(maps, weights, int(order[-1]), int(order[0]), args.out.replace(".png", "_explain.png"))
    print(f"Đã lưu {args.out} | trọng số min {weights.min():.3f} max {weights.max():.3f}")


if __name__ == "__main__":
    main()
