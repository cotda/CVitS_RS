"""Minh hoạ trực quan sự khác nhau giữa 3 layer (Conv2D / DepthwiseConv2D / MultiHeadAttention).

Cách dùng (chạy từ thư mục tuan01_2026-11-29_2026-12-26_layers_tensorflow/, sau khi đã có checkpoint):
    python -m src.visualize --models depthwise conv2d attention
    python -m src.visualize --models depthwise conv2d attention --checkpoint-dir /kaggle/input --data-dir /tmp/tfds

Tạo 3 hình (dùng ảnh tập TEST):

1. figures/predictions_grid.png — "Mỗi model đoán gì?"
   Cùng một bộ ảnh (mỗi ảnh một lớp khác nhau), mỗi model hiện top-3 dự đoán kèm xác suất.
   Xanh = đúng, đỏ = top-1 sai.

2. figures/receptive_field.png — "Mỗi model NHÌN vùng nào của ảnh?" (effective receptive field)
   Lấy 1 điểm ở GIỮA feature map cuối của khối lõi, tính gradient của nó theo từng pixel ảnh vào,
   lấy trung bình trên nhiều ảnh. Pixel sáng = pixel ảnh hưởng mạnh tới điểm đó.
     - Conv2D / DepthwiseConv2D: vùng sáng gọn ở giữa -> nhìn CỤC BỘ (mỗi lớp chỉ thấy k x k).
     - MultiHeadAttention: vùng sáng trải khắp ảnh -> nhìn TOÀN CỤC ngay từ lớp đầu.
   Kèm số đo: % diện tích ảnh chứa 90% tổng ảnh hưởng.

3. figures/attention_maps.png — "Attention chú ý vào đâu?" (chỉ model attention)
   Token ở giữa ảnh (chấm trắng) phân bổ trọng số attention lên 256 token như thế nào,
   ở từng lớp encoder (trung bình các head). Khác conv: trọng số phụ thuộc NỘI DUNG từng ảnh.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, models, utils  # noqa: F401 — import models để đăng ký layer tuỳ biến trước khi load_model

MODEL_CHOICES = ["conv2d", "depthwise", "separable", "attention", "grouped", "sepconv2d", "dilated", "residual", "plain_deep", "residual_deep", "maxpool", "se", "spatialdropout", "effnet"]
LABELS = {"depthwise": "DepthwiseConv2D", "conv2d": "Conv2D", "separable": "Depthwise + Conv 1x1", "attention": "MultiHeadAttention", "grouped": "Grouped Conv2D (g=4)", "sepconv2d": "SeparableConv2D", "dilated": "Dilated Conv2D (d=2)", "residual": "Conv2D + Residual", "maxpool": "Conv2D + MaxPooling2D", "plain_deep": "Conv2D 18 khối", "residual_deep": "Conv2D 18 khối + Residual", "se": "Conv2D + SE (Multiply)", "spatialdropout": "Conv2D + SpatialDropout2D", "effnet": "EfficientNetB0"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minh hoạ trực quan 3 layer")
    parser.add_argument("--models", nargs="+", required=True, choices=MODEL_CHOICES)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint-dir", default=None, help="Thư mục chứa <model>.keras, tìm SAU paths.checkpoint_dir (vd /kaggle/input)")
    parser.add_argument("--data-dir", default=None, help="Ghi đè paths.data_dir")
    parser.add_argument("--n-images", type=int, default=8, help="Số ảnh trong hình dự đoán")
    parser.add_argument("--n-erf", type=int, default=64, help="Số ảnh lấy trung bình cho receptive field")
    parser.add_argument("--tag", default="",
                        help="Hậu tố tên file đầu ra (vd 'dot2' -> receptive_field_dot2.png) để không ghi đè hình cũ")
    parser.add_argument("--smoke", action="store_true",
                        help="Chạy thử trên ảnh ngẫu nhiên, không cần dữ liệu (kiểm tra code trước khi tải Food-101)")
    return parser.parse_args()


# --------------------------------------------------------------------------- chọn ảnh
def pick_images(test_ds: tf.data.Dataset, n: int, distinct: bool) -> tuple[np.ndarray, np.ndarray]:
    """Lấy `n` ảnh đầu của tập test (thứ tự cố định). distinct=True -> mỗi ảnh một lớp khác nhau."""
    imgs, labels, seen = [], [], set()
    for x, y in test_ds.unbatch():
        y = int(y)
        if distinct and y in seen:
            continue
        seen.add(y)
        imgs.append(x.numpy())
        labels.append(y)
        if len(imgs) == n:
            break
    return np.stack(imgs), np.array(labels)


# --------------------------------------------------------------------------- 1. dự đoán
def plot_predictions(models_: dict, images: np.ndarray, labels: np.ndarray, class_names: list[str], out: Path,
                     suffix: str = "") -> Path:
    import matplotlib.pyplot as plt

    probs = {m: model(images, training=False).numpy() for m, model in models_.items()}
    n, cols = len(images), 1 + len(models_)
    fig, axes = plt.subplots(n, cols, figsize=(3.6 * cols, 2.0 * n), squeeze=False)
    for i in range(n):
        ax = axes[i, 0]
        ax.imshow(np.clip(images[i], 0, 255).astype("uint8"))
        ax.set_title(f"đúng: {class_names[labels[i]]}", fontsize=9)
        ax.axis("off")
        for j, (m, p) in enumerate(probs.items(), start=1):
            ax = axes[i, j]
            top3 = np.argsort(p[i])[::-1][:3]
            colors = ["tab:green" if c == labels[i] else ("tab:red" if r == 0 else "lightgray") for r, c in enumerate(top3)]
            ax.barh([2, 1, 0], p[i][top3], color=colors)
            ax.set_yticks([2, 1, 0], [class_names[c] for c in top3], fontsize=8)
            ax.set_xlim(0, 1)
            ax.tick_params(axis="x", labelsize=7)
            if i == 0:
                ax.set_title(LABELS.get(m, m), fontsize=11, fontweight="bold")
    fig.suptitle("Top-3 dự đoán của từng model trên cùng ảnh test (xanh = đúng, đỏ = top-1 sai)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))  # chừa chỗ cho tiêu đề, tránh đè lên tên cột
    path = out / f"predictions_grid{suffix}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 2. receptive field
def core_output_layer(model: tf.keras.Model) -> tf.keras.layers.Layer:
    """Layer cuối của khối lõi = layer ngay trước `head_pool` (quy ước đặt tên trong common.py)."""
    names = [layer.name for layer in model.layers]
    return model.layers[names.index("head_pool") - 1]


def effective_receptive_field(model: tf.keras.Model, images: np.ndarray) -> tuple[np.ndarray, float]:
    """Bản đồ |gradient| của điểm GIỮA feature map cuối (tổng mọi kênh) theo từng pixel ảnh vào.

    Returns:
        (erf, center_px): erf là mảng [H, W] chuẩn hoá về [0, 1], trung bình trên các ảnh;
        center_px là toạ độ pixel (ở ảnh vào) của tâm ô feature map được chọn.
    """
    sub = tf.keras.Model(model.inputs, core_output_layer(model).output)
    x = tf.convert_to_tensor(images, tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x)
        f = tf.cast(sub(x, training=False), tf.float32)
        if len(f.shape) == 4:  # [B, H, W, C] — model conv
            side = f.shape[1]
            center = f[:, side // 2, side // 2, :]
        else:  # [B, N, C] — chuỗi token của model attention (N = side x side)
            side = int(round(f.shape[1] ** 0.5))
            center = f[:, (side // 2) * side + side // 2, :]
        target = tf.reduce_sum(center)
    grad = tape.gradient(target, x)
    erf = tf.reduce_mean(tf.reduce_sum(tf.abs(grad), axis=-1), axis=0).numpy()
    center_px = (side // 2 + 0.5) * images.shape[1] / side
    return erf / (erf.max() + 1e-12), center_px


def area_for_mass(erf: np.ndarray, mass: float = 0.9) -> float:
    """% diện tích ảnh (số pixel ít nhất) chứa `mass` tổng ảnh hưởng — càng lớn = nhìn càng rộng."""
    v = np.sort(erf.ravel())[::-1]
    k = int(np.searchsorted(np.cumsum(v) / v.sum(), mass)) + 1
    return 100.0 * k / v.size


def plot_receptive_fields(models_: dict, images: np.ndarray, out: Path, suffix: str = "") -> tuple[Path, dict]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    erfs = {m: effective_receptive_field(model, images) for m, model in models_.items()}
    areas = {m: area_for_mass(e) for m, (e, _) in erfs.items()}
    # PowerNorm (gamma < 1) nén độ sáng: nếu dùng thang tuyến tính, ô patch của chính token
    # (đi thẳng qua nhánh residual) sáng át hết, làm vùng ảnh hưởng trải rộng của attention bị tối đen.
    norm = PowerNorm(gamma=0.3, vmin=0, vmax=1)
    fig, axes = plt.subplots(1, len(erfs), figsize=(4.2 * len(erfs), 4.6), squeeze=False)
    for ax, (m, (e, c)) in zip(axes[0], erfs.items()):
        im = ax.imshow(e, cmap="inferno", norm=norm)
        ax.plot(c, c, "c+", ms=12, mew=2)
        ax.set_title(f"{LABELS.get(m, m)}\n90% ảnh hưởng trong {areas[m]:.1f}% ảnh", fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="|gradient| chuẩn hoá (thang nén gamma 0.3)")
    fig.suptitle("Vùng ảnh ảnh hưởng tới điểm GIỮA feature map cuối (+) — effective receptive field", fontsize=12)
    path = out / f"receptive_field{suffix}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path, areas


# --------------------------------------------------------------------------- 3. attention map
def attention_maps(model: tf.keras.Model, images: np.ndarray) -> tuple[dict[str, np.ndarray], int]:
    """Trọng số attention của token GIỮA lên mọi token, ở từng lớp encoder (trung bình các head).

    Gọi lại chính layer MultiHeadAttention đã train với `return_attention_scores=True`
    trên đầu vào của nó (đầu ra LayerNorm `_ln1` của cùng lớp).

    Returns:
        ({tên lớp: mảng [B, side, side]}, side)
    """
    blocks = sorted({layer.name[: -len("_mha")] for layer in model.layers if layer.name.endswith("_mha")})
    maps, side = {}, 0
    for b in blocks:
        sub = tf.keras.Model(model.inputs, model.get_layer(f"{b}_ln1").output)
        h = sub(images, training=False)
        _, scores = model.get_layer(f"{b}_mha")(h, h, return_attention_scores=True, training=False)
        s = tf.cast(scores, tf.float32).numpy()  # [B, heads, N, N]
        side = int(round(s.shape[-1] ** 0.5))
        q = (side // 2) * side + side // 2
        maps[b] = s[:, :, q, :].mean(axis=1).reshape(-1, side, side)
    return maps, side


def plot_attention_maps(model: tf.keras.Model, images: np.ndarray, labels: np.ndarray, class_names: list[str], out: Path) -> Path:
    import matplotlib.pyplot as plt

    maps, side = attention_maps(model, images)
    img_size = images.shape[1]
    scale = img_size / side  # mỗi token phủ scale x scale pixel ảnh
    qy = qx = (side // 2) * scale + scale / 2
    n, cols = len(images), 1 + len(maps)
    fig, axes = plt.subplots(n, cols, figsize=(3.0 * cols, 3.0 * n), squeeze=False)
    for i in range(n):
        img = np.clip(images[i], 0, 255).astype("uint8")
        axes[i, 0].imshow(img)
        axes[i, 0].plot(qx, qy, "wo", ms=7, mec="k")
        axes[i, 0].set_title(class_names[labels[i]], fontsize=9)
        for j, (b, m) in enumerate(maps.items(), start=1):
            ax = axes[i, j]
            ax.imshow(img)
            ax.imshow(np.kron(m[i], np.ones((int(scale), int(scale)))), cmap="jet", alpha=0.5)
            ax.plot(qx, qy, "wo", ms=7, mec="k")
            if i == 0:
                ax.set_title(f"{b.replace('attn_', '')}", fontsize=10, fontweight="bold")
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle("Token GIỮA ảnh (chấm trắng) chú ý vào đâu — từng lớp encoder, trung bình các head", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out / "attention_maps.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    cfg = utils.load_config(args.config)
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = args.data_dir
    utils.set_seed(cfg["seed"], cfg.get("deterministic", False))
    out = Path(cfg["paths"]["figures_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # checkpoints/ của chính lần chạy trước (model vừa train), rồi tới --checkpoint-dir (vd dataset Kaggle)
    ckpt_root = [cfg["paths"]["checkpoint_dir"], args.checkpoint_dir]

    models_ = {m: tf.keras.models.load_model(utils.find_checkpoint(ckpt_root, m)) for m in args.models}

    if args.smoke:
        # Ảnh ngẫu nhiên, ghi ra thư mục tạm -> không ghi đè hình thật
        k, size = cfg["data"]["num_classes"], cfg["data"]["img_size"]
        class_names = [f"lớp_{i}" for i in range(k)]
        rng = np.random.default_rng(0)
        images = rng.uniform(0, 255, (args.n_images, size, size, 3)).astype("float32")
        labels = rng.integers(0, k, args.n_images)
        erf_images = images
        out = out / "_smoke"
        out.mkdir(parents=True, exist_ok=True)
    else:
        _, _, test_ds, class_names = data.get_datasets(cfg)
        images, labels = pick_images(test_ds, args.n_images, distinct=True)
        erf_images, _ = pick_images(test_ds, args.n_erf, distinct=False)

    suffix = f"_{args.tag}" if args.tag else ""
    print("Đã lưu:", plot_predictions(models_, images, labels, class_names, out, suffix), flush=True)
    path, areas = plot_receptive_fields(models_, erf_images, out, suffix)
    print("Đã lưu:", path, "| % diện tích chứa 90% ảnh hưởng:", {m: round(a, 1) for m, a in areas.items()}, flush=True)

    if "attention" in models_:
        print("Đã lưu:", plot_attention_maps(models_["attention"], images[:4], labels[:4], class_names, out), flush=True)
    if not args.smoke:
        utils.save_json({"receptive_field_area_90pct": areas}, Path(cfg["paths"]["results_dir"]) / f"visualize_summary{suffix}.json")


if __name__ == "__main__":
    main()
