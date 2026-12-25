"""Demo MaxPooling2D: ảnh nhỏ đi nhưng tín hiệu mạnh vẫn còn.

Chạy:  python -m src.demo.maxpool [--image duong_dan_anh]
Có TensorFlow thì dùng layer `MaxPooling2D` thật; không có thì tính bằng NumPy (cùng phép toán).
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

try:
    from tensorflow.keras import layers
except ImportError:
    layers = None


def max_pool(x: np.ndarray) -> np.ndarray:
    """MaxPooling 2x2 cho ảnh (H, W) hoặc (H, W, C), H và W chẵn."""
    if layers is not None:
        batch = x[None] if x.ndim == 3 else x[None, ..., None]
        out = layers.MaxPooling2D(pool_size=2)(batch.astype("float32")).numpy()[0]
        return out if x.ndim == 3 else out[..., 0]
    h, w = x.shape[:2]
    return x.reshape(h // 2, 2, w // 2, 2, *x.shape[2:]).max(axis=(1, 3))


def edge_map(rgb: np.ndarray) -> np.ndarray:
    """Bản đồ cạnh bằng kernel Sobel cố định — đóng vai một feature map."""
    g = np.pad(rgb @ np.array([0.299, 0.587, 0.114]), 1, mode="edge")
    gx = (g[:-2, 2:] + 2 * g[1:-1, 2:] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[1:-1, :-2] + g[2:, :-2])
    gy = (g[2:, :-2] + 2 * g[2:, 1:-1] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[:-2, 1:-1] + g[:-2, 2:])
    m = np.hypot(gx, gy)
    return m / m.max()


def pyramid(x: np.ndarray, steps: int = 2) -> list[np.ndarray]:
    out = [x]
    for _ in range(steps):
        out.append(max_pool(out[-1]))
    return out


def draw_numbers(ax, values: np.ndarray, colors: list, title: str) -> None:
    """Vẽ lưới số; ô nào có màu thì tô nền."""
    n = values.shape[0]
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    for r in range(n):
        for c in range(n):
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=colors[r][c] or "white", edgecolor="gray"))
            ax.text(c + 0.5, r + 0.5, f"{values[r, c]:.0f}", ha="center", va="center", fontsize=15)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    ax.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="figures/demo/sample_food.png")
    parser.add_argument("--out", default="figures/demo/maxpool.png")
    args = parser.parse_args()

    img = Image.open(args.image).convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((128, 128))
    rgb = np.asarray(img, dtype="float32") / 255.0

    rows = [("Ảnh gốc", pyramid(rgb), None), ("Đường nét (feature map)", pyramid(edge_map(rgb)), "magma")]

    fig = plt.figure(figsize=(11, 11.5))
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.9], hspace=0.28)
    for r, (label, images, cmap) in enumerate(rows):
        for c, x in enumerate(images):
            ax = fig.add_subplot(grid[r, c])
            ax.imshow(x, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            name = label if c == 0 else f"MaxPooling2D lần {c}"
            ax.set_title(f"{name}\n{x.shape[0]}x{x.shape[1]}", fontsize=12)
            ax.axis("off")

    # Ô ví dụ 4x4: lấy từ vùng có độ chênh lệch lớn nhất của bản đồ cạnh
    edges = np.rint(rows[1][1][0] * 99)
    r0, c0 = max(((i, j) for i in range(0, 128, 4) for j in range(0, 128, 4)),
                 key=lambda p: edges[p[0]:p[0] + 4, p[1]:p[1] + 4].std())
    patch = edges[r0:r0 + 4, c0:c0 + 4]
    pooled = max_pool(patch)
    palette = ["#ffd6a5", "#caffbf", "#bde0fe", "#ffc8dd"]
    colors = [[None] * 4 for _ in range(4)]
    for k in range(4):
        br, bc = divmod(k, 2)
        i, j = divmod(int(patch[2 * br:2 * br + 2, 2 * bc:2 * bc + 2].argmax()), 2)
        colors[2 * br + i][2 * bc + j] = palette[k]
    ax_in = fig.add_subplot(grid[2, 0])
    draw_numbers(ax_in, patch, colors, "Góc 4x4 của feature map")
    ax_in.plot([2, 2], [0, 4], color="black", lw=2.5)
    ax_in.plot([0, 4], [2, 2], color="black", lw=2.5)
    draw_numbers(fig.add_subplot(grid[2, 2]), pooled, [palette[:2], palette[2:]],
                 "Sau pool: số lớn nhất mỗi ô")

    fig.suptitle("MaxPooling2D: giảm kích thước, giữ tín hiệu mạnh nhất (không có tham số)",
                 fontsize=16, fontweight="bold", y=0.96)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"Đã lưu {args.out} (backend: {'TensorFlow' if layers is not None else 'NumPy'})")


if __name__ == "__main__":
    main()
