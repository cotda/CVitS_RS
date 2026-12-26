"""Hình giải thích TỪNG BƯỚC bằng số cho Conv2D, Depthwise, Attention, Separable, Dilated, Add, Grouped.

Chạy:  python -m src.demo.explain
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

OUT = "figures/demo"
RGB = np.asarray(Image.open(f"{OUT}/sample_food.png").convert("RGB"), dtype="float32") / 255.0
KERNEL = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
NAMES, CMAPS = ["Đỏ (R)", "Xanh lá (G)", "Xanh dương (B)"], ["Reds", "Greens", "Blues"]
DIGITS = np.rint(RGB * 9).astype(int)  # làm tròn về 0..9 cho dễ tính nhẩm


def best_patch() -> tuple[int, int]:
    """Vị trí ô 3x3 mà phép tính ở cả 3 kênh đều ra số dương rõ (cạnh tối -> sáng)."""
    def score(p):
        return min((DIGITS[p[0]:p[0] + 3, p[1]:p[1] + 3, c] * KERNEL).sum() for c in range(3))
    return max(((i, j) for i in range(20, 105) for j in range(20, 105)), key=score)


def grid(ax, v, title, cmap, vmax=9) -> None:
    ax.imshow(v, cmap=cmap, vmin=0 if cmap != "RdBu_r" else -vmax, vmax=vmax * 1.4)
    for (i, j), n in np.ndenumerate(v):
        ax.text(j, i, f"{n}", ha="center", va="center", fontsize=14)
    ax.set_title(title, fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])


def text(ax, s, size=16, **kw) -> None:
    ax.axis("off")
    ax.text(0.5, 0.5, s, ha="center", va="center", fontsize=size, transform=ax.transAxes, **kw)


def conv_like(name: str, mix: bool, title: str) -> None:
    r, c = best_patch()
    sums = [int((DIGITS[r:r + 3, c:c + 3, k] * KERNEL).sum()) for k in range(3)]
    fig = plt.figure(figsize=(15, 8))
    g = fig.add_gridspec(3, 5, width_ratios=[1.8, 1, 1, 1.1, 1.6], hspace=0.35, wspace=0.25)
    ax = fig.add_subplot(g[:, 0])
    ax.imshow(RGB, interpolation="nearest")
    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 3, 3, fill=False, ec="cyan", lw=2))
    ax.add_patch(matplotlib.patches.Circle((c + 1, r + 1), 9, fill=False, ec="cyan", lw=3))
    ax.set_title("① Lấy một ô 3x3 (trong vòng tròn)", fontsize=13)
    ax.axis("off")
    for k in range(3):
        grid(fig.add_subplot(g[k, 1]), DIGITS[r:r + 3, c:c + 3, k], f"② Kênh {NAMES[k]}", CMAPS[k])
        grid(fig.add_subplot(g[k, 2]), KERNEL,
             "× phần kernel cho kênh này" if mix else f"× kernel riêng của {'RGB'[k]}", "RdBu_r", vmax=2)
        text(fig.add_subplot(g[k, 3]), f"③ nhân rồi cộng\n= {sums[k]}")
    if mix:
        text(fig.add_subplot(g[:, 4]), f"④ CỘNG 3 kênh\n\n{sums[0]} + {sums[1]} + {sums[2]}\n\n= {sum(sums)}\n\n"
             "→ 1 pixel ra,\nchứa thông tin\ncủa cả 3 màu", bbox=dict(fc="#fff3c4", ec="orange", pad=1))
    else:
        for k, col in enumerate(["#ffd6d6", "#d9f7d9", "#d6e8ff"]):
            text(fig.add_subplot(g[k, 4]), f"④ giữ riêng\nkênh ra {'RGB'[k]} = {sums[k]}", bbox=dict(fc=col, ec="gray"))
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.text(0.5, 0.04, "Giá trị pixel làm tròn về 0–9; kernel đặt sẵn (tìm cạnh tối → sáng). "
             "Khi train, model tự học các số trong kernel.", ha="center", fontsize=11, color="gray")
    fig.savefig(f"{OUT}/{name}_explain.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def attention() -> None:
    """Ví dụ đơn giản hoá: 'độ giống' tính từ màu trung bình; model thật học cách so sánh (Q, K, V)."""
    spots = [("A", 44, 56), ("B", 20, 60), ("C", 108, 60), ("D", 76, 28)]  # (tên, hàng, cột)
    colors = np.array([RGB[r - 6:r + 6, c - 6:c + 6].mean((0, 1)) for _, r, c in spots])
    scores = -8 * np.linalg.norm(colors - colors[0], axis=1)
    w = np.exp(scores) / np.exp(scores).sum()
    pct = np.rint(w * 100).astype(int)
    out = w @ colors

    fig = plt.figure(figsize=(15, 8))
    g = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.5, 1], height_ratios=[1, 0.12], wspace=0.3)
    ax = fig.add_subplot(g[0, 0])
    ax.imshow(RGB, interpolation="nearest")
    for (n, r, c), p in zip(spots, pct):
        ax.add_patch(Rectangle((c - 6, r - 6), 12, 12, fill=False, ec="cyan", lw=2.5))
        ax.text(c, r, n, color="white", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_title("① Chia ảnh thành vùng. Đang xét vùng A", fontsize=13)
    ax.axis("off")
    ax = fig.add_subplot(g[0, 1])
    ax.barh(range(4), pct, color=colors, edgecolor="black")
    ax.set_yticks(range(4), [f"Vùng {n}" for n, _, _ in spots], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, pct.max() * 1.25)
    for i, p in enumerate(pct):
        ax.text(p + 1, i, f"{p}%", va="center", fontsize=14)
    ax.set_title("② A nhìn mọi vùng: càng giống, trọng số càng cao", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax = fig.add_subplot(g[0, 2])
    ax.imshow(np.full((10, 10, 3), out))
    ax.set_title("③ A mới = trộn theo trọng số\n" + " + ".join(f"{p}%·{n}" for (n, _, _), p in zip(spots, pct)),
                 fontsize=12)
    ax.axis("off")
    text(fig.add_subplot(g[1, :]), "Ví dụ đơn giản hoá: ở đây 'giống' = giống màu. Model thật tự học cách so sánh "
         "(Q, K, V), làm cho mọi vùng cùng lúc, và 'multi-head' là nhiều kiểu so sánh song song.", size=11, color="gray")
    fig.suptitle("MultiHeadAttention: mỗi vùng hỏi mọi vùng khác rồi gộp thông tin lại", fontsize=17, fontweight="bold")
    fig.savefig(f"{OUT}/attention_explain.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def finish(fig, name: str, title: str, note: str) -> None:
    fig.suptitle(title, fontsize=17, fontweight="bold")
    fig.text(0.5, 0.03, note, ha="center", fontsize=11, color="gray")
    fig.savefig(f"{OUT}/{name}_explain.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


YELLOW = dict(fc="#fff3c4", ec="orange", pad=1)


def separable() -> None:
    r, c = best_patch()
    sums = [int((DIGITS[r:r + 3, c:c + 3, k] * KERNEL).sum()) for k in range(3)]
    mix = [0.5, 0.3, 0.2]
    fig = plt.figure(figsize=(15, 8))
    g = fig.add_gridspec(3, 4, width_ratios=[1, 1.5, 1.5, 1.6], hspace=0.35)
    for k, col in enumerate(["#ffd6d6", "#d9f7d9", "#d6e8ff"]):
        grid(fig.add_subplot(g[k, 0]), DIGITS[r:r + 3, c:c + 3, k], f"Kênh {NAMES[k]}", CMAPS[k])
        text(fig.add_subplot(g[k, 1]), f"Bước 1: lọc riêng\n(như Depthwise)\n= {sums[k]}", bbox=dict(fc=col, ec="gray"))
        text(fig.add_subplot(g[k, 2]), f"× trọng số 1x1: {mix[k]}\n= {sums[k] * mix[k]:.1f}")
    total = sum(m * v for m, v in zip(mix, sums))
    parts = " + ".join(f"{m * v:.1f}" for m, v in zip(mix, sums))
    text(fig.add_subplot(g[:, 3]), f"Bước 2: cộng lại\n\n{parts}\n\n= {total:.1f}", bbox=YELLOW)
    finish(fig, "separable", "SeparableConv2D: lọc riêng từng kênh, SAU ĐÓ mới trộn bằng trọng số 1x1",
           "Trọng số 0.5 / 0.3 / 0.2 là ví dụ; model tự học. Tiết kiệm vì mỗi kênh ra mới chỉ cần thêm vài trọng số 1x1.")


def dilated() -> None:
    r, c = best_patch()
    patch = DIGITS[r - 1:r + 4, c - 1:c + 4, 0]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    for row, d in enumerate((1, 2)):
        idx = [2 - d, 2, 2 + d]
        picked = patch[np.ix_(idx, idx)]
        grid(axes[row, 0], patch, f"dilation_rate={d}: khung xanh = pixel được đọc", "Reds")
        for i in idx:
            for j in idx:
                axes[row, 0].add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec="cyan", lw=3))
        grid(axes[row, 1], picked, "9 số lấy ra", "Reds")
        text(axes[row, 2], f"× kernel cạnh dọc\n= {int((picked * KERNEL).sum())}\n\nphủ vùng {2 * d + 1}x{2 * d + 1}",
             bbox=YELLOW)
    finish(fig, "dilated", "Dilated conv: vẫn 9 trọng số, nhưng đọc pixel CÁCH QUÃNG",
           "Kênh đỏ của cùng ảnh. Cùng kernel, chỉ khác vị trí lấy pixel.")


def residual() -> None:
    r, c = best_patch()
    x = DIGITS[r:r + 3, c:c + 3, 0]
    around = DIGITS[r - 1:r + 4, c - 1:c + 4, 0]
    lap = 4 * x - around[:-2, 1:-1] - around[2:, 1:-1] - around[1:-1, :-2] - around[1:-1, 2:]
    fig, axes = plt.subplots(1, 5, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 0.3, 1, 0.3, 1]})
    grid(axes[0], x, "Đầu vào x", "Reds")
    text(axes[1], "+", 40)
    grid(axes[2], lap, "F(x): phần khối conv tính ra", "RdBu_r", vmax=max(1, int(np.abs(lap).max())))
    text(axes[3], "=", 40)
    grid(axes[4], x + lap, "Đầu ra: x + F(x)", "Reds", vmax=max(9, int((x + lap).max())))
    finish(fig, "residual", "Add (residual): giữ nguyên đầu vào, khối conv chỉ cần học PHẦN THAY ĐỔI",
           "F(x) ở đây dùng kernel làm nét đặt sẵn. Nếu F(x) toàn số 0, đầu ra đúng bằng đầu vào: thêm khối không làm hỏng gì.")


def grouped() -> None:
    r, c = best_patch()
    patches = [DIGITS[r:r + 3, c:c + 3, k] for k in range(3)]
    patches.append(np.rint(sum(patches) / 3).astype(int))  # kênh thứ 4 để chia đều 2 nhóm
    sums = [int((p * KERNEL).sum()) for p in patches]
    names, cmaps = ["1 (R)", "2 (G)", "3 (B)", "4 (xám)"], CMAPS + ["Greys"]
    fig = plt.figure(figsize=(14, 9))
    g = fig.add_gridspec(4, 3, width_ratios=[1, 1.4, 1.8], hspace=0.4)
    for k in range(4):
        grid(fig.add_subplot(g[k, 0]), patches[k], f"Kênh {names[k]}", cmaps[k])
        text(fig.add_subplot(g[k, 1]), f"nhân kernel = {sums[k]}")
    for n, col in enumerate(["#ffe3b3", "#cfe8ff"]):
        a, b = 2 * n, 2 * n + 1
        text(fig.add_subplot(g[a:b + 1, 2]), f"Nhóm {n + 1}: chỉ cộng kênh {a + 1} và {b + 1}\n\n"
             f"{sums[a]} + {sums[b]} = {sums[a] + sums[b]}", bbox=dict(fc=col, ec="gray", pad=1))
    finish(fig, "grouped", "Grouped conv (groups=2): chia kênh thành nhóm, nhóm nào cộng nhóm đó",
           "Ví dụ 4 kênh, 2 nhóm, mỗi nhóm 1 kênh ra. Model trong thí nghiệm dùng 4 nhóm.")


def spatialdropout() -> None:
    r, c = best_patch()
    patches = [DIGITS[r:r + 3, c:c + 3, k] for k in range(3)]
    patches.append(np.rint(sum(patches) / 3).astype(int))
    x = np.stack(patches)
    rng = np.random.default_rng(3)
    cells = np.zeros(x.size, dtype=bool)
    cells[rng.permutation(x.size)[: x.size // 2]] = True  # Dropout: nửa số Ô, rải rác
    cells = cells.reshape(x.shape)
    channels = np.zeros(x.shape, dtype=bool)
    channels[[1, 3]] = True  # SpatialDropout: nửa số KÊNH
    rows = [("Đầu vào\n4 kênh", x, None), ("Dropout\nthường", np.where(cells, 0, x * 2), cells),
            ("Spatial\nDropout2D", np.where(channels, 0, x * 2), channels)]
    notes = ["", "Kênh nào cũng còn vài số\n→ model vẫn đọc được\nđủ cả 4 đặc trưng",
             "Kênh 2 và 4 mất sạch\n→ model buộc phải dùng\nkênh 1 và 3"]
    fig, axes = plt.subplots(3, 6, figsize=(15, 8.2), gridspec_kw={"width_ratios": [0.8, 1, 1, 1, 1, 1.9]})
    for i, (label, data, off) in enumerate(rows):
        text(axes[i, 0], label, 15, fontweight="bold")
        for k in range(4):
            ax = axes[i, k + 1]
            grid(ax, data[k], f"kênh {k + 1}" if i == 0 else "", "Oranges", vmax=18)
            if off is not None:
                for (a, b), dead in np.ndenumerate(off[k]):
                    if dead:
                        ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, color="#444444"))
                        ax.text(b, a, "0", color="white", ha="center", va="center", fontsize=14)
        if notes[i]:
            text(axes[i, 5], notes[i], 14, bbox=YELLOW)
        else:
            axes[i, 5].axis("off")
    finish(fig, "spatialdropout", "Dropout tắt từng ô, SpatialDropout2D tắt CẢ KÊNH (ví dụ tỉ lệ 50%)",
           "Số còn lại được nhân 2 để bù phần bị tắt. Chỉ xảy ra khi train; lúc dự đoán dữ liệu đi qua nguyên vẹn.")


if __name__ == "__main__":
    spatialdropout()
    separable()
    dilated()
    residual()
    grouped()
    conv_like("conv2d", True, "Conv2D: nhân từng kênh với kernel rồi CỘNG cả 3 kênh thành 1 số")
    conv_like("depthwise", False, "DepthwiseConv2D: cũng nhân từng kênh, nhưng KHÔNG cộng lại")
    attention()
    print("Xong")
