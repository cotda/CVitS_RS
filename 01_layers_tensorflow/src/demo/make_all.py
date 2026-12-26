"""Dựng hình demo cho các layer (trừ MaxPooling2D ở maxpool.py và SE — cần model đã train).

Chạy:  python -m src.demo.make_all
Các phép toán tính bằng NumPy với kernel đặt sẵn (không cần train). Riêng `attention` cắt từ hình của model
đã train, `residual` vẽ từ lịch sử train thật trong results/.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

OUT = "figures/demo"
RGB = np.asarray(Image.open(f"{OUT}/sample_food.png").convert("RGB"), dtype="float32") / 255.0

K_VERT = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype="float32")
K_HORI = K_VERT.T
K_LAP = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype="float32")


def conv(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Tích chập 3x3 một kênh, giữ kích thước."""
    p = np.pad(x, 1, mode="edge")
    return sum(k[i, j] * p[i:i + x.shape[0], j:j + x.shape[1]] for i in range(3) for j in range(3))


def show(ax, x, title="", cmap=None, signed=False) -> None:
    if signed:
        v = float(np.percentile(np.abs(x), 98)) or 1.0
        ax.imshow(x, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
    elif cmap:
        ax.imshow(x, cmap=cmap, vmin=0, vmax=float(np.percentile(x, 99)) or 1.0, interpolation="nearest")
    else:
        ax.imshow(np.clip(x, 0, 1), interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def numbers(ax, v: np.ndarray, title: str, cmap="Blues") -> None:
    ax.imshow(v, cmap=cmap, vmin=0, vmax=float(v.max()) * 1.5 or 1)
    for (i, j), n in np.ndenumerate(v):
        ax.text(j, i, f"{n:g}", ha="center", va="center", fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])


def save(fig, name: str, title: str) -> None:
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.savefig(f"{OUT}/{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu {OUT}/{name}.png")


def demo_conv2d() -> None:
    kernels = [("Cạnh dọc", [K_VERT] * 3), ("Cạnh ngang", [K_HORI] * 3),
               ("Đỏ hơn xanh lá", [np.ones((3, 3)) / 9, -np.ones((3, 3)) / 9, np.zeros((3, 3))])]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    show(axes[0], RGB, "Ảnh gốc (3 kênh R, G, B)")
    for ax, (name, ks) in zip(axes[1:], kernels):
        show(ax, sum(conv(RGB[..., c], ks[c]) for c in range(3)), f"1 kernel: {name}", signed=True)
    save(fig, "conv2d", "Conv2D: mỗi kernel đọc CẢ 3 kênh cùng lúc và tìm một loại đặc trưng")


def demo_depthwise() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.4))
    for c, (name, cmap) in enumerate([("R", "Reds"), ("G", "Greens"), ("B", "Blues")]):
        show(axes[0, c], RGB[..., c], f"Kênh vào {name}", cmap="gray")
        show(axes[1, c], np.abs(conv(RGB[..., c], K_LAP)), f"Kênh ra {name}: chỉ từ kênh {name}", cmap=cmap)
    save(fig, "depthwise", "DepthwiseConv2D: mỗi kênh có kernel riêng, KHÔNG trộn kênh")


def demo_separable() -> None:
    mid = [conv(RGB[..., c], K_LAP) for c in range(3)]
    mix = [0.6, 0.3, 0.1]
    fig, axes = plt.subplots(3, 3, figsize=(10, 9.6), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for c, name in enumerate("RGB"):
        show(axes[c, 0], RGB[..., c], f"Kênh vào {name}", cmap="gray")
        show(axes[c, 1], np.abs(mid[c]), f"Bước 1: lọc riêng (x {mix[c]})", cmap="magma")
        axes[c, 2].axis("off")
    show(axes[1, 2], np.abs(sum(w * m for w, m in zip(mix, mid))), "Bước 2: Conv 1x1 trộn 3 kênh", cmap="magma")
    axes[2, 2].text(0.5, 0.5, "Tham số khi 64 kênh vào, 128 kênh ra:\nConv2D 3x3: 73,728\n"
                    "Separable: 576 + 8,192 = 8,768\n(ít hơn 8.4 lần)", ha="center", va="center", fontsize=12)
    save(fig, "separable", "SeparableConv2D: lọc từng kênh trước, rồi mới trộn bằng 1x1")


@plt.rc_context({"font.size": 14, "axes.titlesize": 15})
def demo_grouped() -> None:
    n = 8
    masks = [("Conv2D (groups=1)", np.ones((n, n)), 9 * n * n),
             ("Grouped (groups=4)", np.kron(np.eye(4), np.ones((2, 2))), 9 * n * n // 4),
             ("Depthwise (groups=8)", np.eye(n), 9 * n)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for ax, (name, m, params) in zip(axes, masks):
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1.4)
        ax.set_title(f"{name}\n{params} tham số", fontsize=15)
        ax.set_xlabel("kênh vào")
        ax.set_ylabel("kênh ra")
        ax.set_xticks(range(n), range(1, n + 1))
        ax.set_yticks(range(n), range(1, n + 1))
        for i in range(n + 1):
            ax.axhline(i - 0.5, color="white", lw=1)
            ax.axvline(i - 0.5, color="white", lw=1)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "grouped", "Grouped conv: ô xanh = kênh ra CÓ đọc kênh vào đó (chỉ trong cùng nhóm)")


def demo_dilated() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.4))
    for r, d in enumerate((1, 2)):
        grid = np.zeros((7, 7))
        grid[3 - d:4 + d:d, 3 - d:4 + d:d] = 1
        axes[r, 0].imshow(grid, cmap="Blues", vmin=0, vmax=1.4)
        axes[r, 0].set_title(f"dilation_rate={d}: 9 trọng số", fontsize=11)
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
        for c, depth in enumerate((3, 8), start=1):
            side = 1 + 2 * d * depth
            show(axes[r, c], RGB, f"{depth} lớp chồng: nhìn {side}x{side} pixel")
            axes[r, c].add_patch(Rectangle((64 - side / 2, 64 - side / 2), side, side, fill=False, ec="cyan", lw=3))
    save(fig, "dilated", "Dilated conv: cùng số tham số, chừa khoảng trống để nhìn rộng hơn")


def demo_upsampling() -> None:
    small = RGB[::8, ::8]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.4))
    show(axes[0, 0], small, "Vào: 16x16")
    for ax, (name, mode) in zip(axes[0, 1:], [("nearest (lặp pixel)", Image.NEAREST),
                                              ("bilinear (nội suy)", Image.BILINEAR)]):
        big = Image.fromarray((small * 255).astype("uint8")).resize((128, 128), mode)
        show(ax, np.asarray(big) / 255.0, f"Ra 128x128: {name}")
    x = np.array([[1, 2], [3, 4]])
    numbers(axes[1, 0], x, "Vào 2x2")
    numbers(axes[1, 1], x.repeat(2, 0).repeat(2, 1), "UpSampling2D(2): ra 4x4")
    axes[1, 2].axis("off")
    axes[1, 2].text(0.5, 0.5, "0 tham số\nKhông thêm chi tiết mới", ha="center", va="center", fontsize=13)
    save(fig, "upsampling", "UpSampling2D: phóng to bằng quy tắc cố định, không học gì")


def demo_transpose() -> None:
    """Conv2DTranspose(3x3, stride 2) với kernel toàn số 1: mỗi pixel vào đóng một 'con dấu' 3x3 lên ảnh ra."""
    n = 4
    stamp = np.zeros((2 * n + 1, 2 * n + 1))
    for i in range(n):
        for j in range(n):
            stamp[2 * i:2 * i + 3, 2 * j:2 * j + 3] += 1
    one = np.zeros((5, 5))
    one[0:3, 0:3] += 1
    two = one.copy()
    two[0:3, 2:5] += 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    numbers(axes[0], one, "1 pixel vào: đóng dấu 3x3")
    numbers(axes[1], two, "2 pixel: dấu chồng lên nhau")
    numbers(axes[2], stamp[:2 * n, :2 * n], "Cả ảnh 4x4: số lần chồng không đều")
    save(fig, "conv2dtranspose",
         "Conv2DTranspose: phóng to bằng kernel HỌC ĐƯỢC (minh hoạ cơ chế với kernel toàn số 1)")


def demo_spatialdropout() -> None:
    gray = RGB @ np.array([0.299, 0.587, 0.114])
    maps = np.stack([np.abs(conv(gray, K_VERT)), np.abs(conv(gray, K_HORI)), np.abs(conv(gray, K_LAP)),
                     RGB[..., 0], RGB[..., 1], RGB[..., 2]])
    maps /= maps.max(axis=(1, 2), keepdims=True)
    rng = np.random.default_rng(42)
    pixel = maps * (rng.random(maps.shape) > 0.3)
    keep = np.ones(len(maps))
    keep[[1, 3]] = 0  # chọn cố định 2/6 kênh để minh hoạ (khi train thì chọn ngẫu nhiên mỗi bước)
    channel = maps * keep[:, None, None]
    fig, axes = plt.subplots(3, 6, figsize=(13, 7.2))
    for r, (name, data) in enumerate([("Gốc", maps), ("Dropout", pixel), ("SpatialDropout2D", channel)]):
        for c in range(6):
            axes[r, c].imshow(data[c], cmap="magma", vmin=0, vmax=0.8)
            axes[r, c].set_title(f"kênh {c + 1}", fontsize=10)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(name, fontsize=12)
    save(fig, "spatialdropout", "SpatialDropout2D: khi train, tắt NGUYÊN KÊNH thay vì từng điểm")


@plt.rc_context({"font.size": 15, "axes.titlesize": 16, "legend.fontsize": 14})
def demo_residual() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for model, label in [("plain_deep", "18 khối, không nối tắt"), ("residual_deep", "18 khối + Add")]:
        with open(f"results/history_{model}.json", encoding="utf-8") as f:
            h = json.load(f)
        h = h.get("history", h)
        for ax, key, title in [(axes[0], "accuracy", "Train accuracy"), (axes[1], "val_accuracy", "Val accuracy")]:
            ax.plot(range(1, len(h[key]) + 1), h[key], label=label, lw=2)
            ax.set_title(title)
            ax.set_xlabel("epoch")
            ax.legend()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "residual", "Add (nối tắt): cùng tham số, mạng sâu học được tốt hơn (test 54.5% so với 48.4%)")


def demo_attention() -> None:
    """Cắt 2 hàng từ figures/attention_maps.png (model attention đã train)."""
    src = Image.open("figures/attention_maps.png").convert("RGB")
    w, h = src.size
    rows = [(int(h * a), int(h * b)) for a, b in ((0.297, 0.525), (0.762, 0.975))]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.6))
    for ax, (top, bottom) in zip(axes, rows):
        ax.imshow(src.crop((0, top, w, bottom)))
        ax.axis("off")
    axes[0].set_title("trái: ảnh gốc  |  giữa: lớp 1  |  phải: lớp 2", fontsize=11)
    save(fig, "attention", "MultiHeadAttention: điểm giữa ảnh (chấm trắng) tự chọn chỗ để chú ý, kể cả ở xa")


if __name__ == "__main__":
    for fn in [demo_conv2d, demo_depthwise, demo_separable, demo_grouped, demo_dilated, demo_upsampling,
               demo_transpose, demo_spatialdropout, demo_residual, demo_attention]:
        fn()
