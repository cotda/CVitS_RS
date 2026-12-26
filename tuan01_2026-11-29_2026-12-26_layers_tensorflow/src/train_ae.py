"""Thí nghiệm B: so sánh Conv2DTranspose và UpSampling2D trên bài TÁI TẠO ẢNH (autoencoder).

Model phải tái tạo lại chính ảnh đầu vào (không dùng nhãn) -> bắt buộc phóng to 16x16 -> 128x128.
Hai model giống hệt nhau (encoder = model conv2d, cùng số kênh decoder, cùng đầu ra), chỉ khác layer phóng to
(xem src/models/autoencoder_models.py).

Điều kiện giống model phân loại: cùng dữ liệu (20 lớp Food-101, 128x128, cùng augmentation trên tập train),
cùng seed, AdamW cùng learning rate / weight decay, cùng số epoch, cùng batch, mixed precision.
Khác: loss = MSE giữa ảnh tái tạo và ảnh vào (đưa về [0, 1]); checkpoint chọn theo val_loss nhỏ nhất;
tập test chỉ dùng ở bước đánh giá cuối.

Đo trên tập test:
    - MSE, PSNR (dB, càng cao càng giống ảnh gốc)
    - Năng lượng ở tần số Nyquist (vân lặp chu kỳ 2 pixel = vân bàn cờ) của ảnh tái tạo so với ảnh gốc:
      tỉ lệ > 1 nghĩa là ảnh tái tạo có vân bàn cờ nhiều hơn ảnh thật.
    - Tham số encoder / decoder, MAC, tốc độ suy luận ms/ảnh (GPU, batch 1 và 64)

Cách dùng (chạy từ tuan01_2026-11-29_2026-12-26_layers_tensorflow/):
    python -m src.train_ae --models ae_transpose ae_upsample --dry-run     # build + lưu/load, không cần dữ liệu
    python -m src.train_ae --models ae_transpose ae_upsample --data-dir /tmp/tfds

Đầu ra:
    checkpoints/<model>.keras
    results/ae_<model>.json, results/train_log_<model>.csv
    figures/ae_history.png, figures/ae_reconstructions.png
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, utils
from .evaluate import measure_inference_speed
from .models import get_model
from .models.common import count_macs
from .train import _gpu_name, build_optimizer, setup

AE_CHOICES = ["ae_transpose", "ae_upsample"]
LABELS = {"ae_transpose": "Conv2DTranspose", "ae_upsample": "UpSampling2D + Conv2D"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Thí nghiệm B: Conv2DTranspose vs UpSampling2D (autoencoder)")
    p.add_argument("--models", nargs="+", default=AE_CHOICES, choices=AE_CHOICES)
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--data-dir", default=None, help="Ghi đè paths.data_dir")
    p.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch (để chạy thử)")
    p.add_argument("--dry-run", action="store_true", help="Chỉ build + summary + lưu/load, không cần dữ liệu")
    return p.parse_args()


def to_reconstruction(ds: tf.data.Dataset) -> tf.data.Dataset:
    """(ảnh [0,255], nhãn) -> (ảnh [0,255], ảnh [0,1]): đích là chính ảnh vào (sau augmentation nếu có)."""
    return ds.map(lambda x, y: (x, x / 255.0), num_parallel_calls=tf.data.AUTOTUNE)


def psnr(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """PSNR (dB) cho ảnh trong [0, 1]."""
    return tf.image.psnr(tf.cast(y_true, tf.float32), tf.cast(y_pred, tf.float32), max_val=1.0)


def params_by_part(model: tf.keras.Model) -> dict[str, int]:
    """Tham số encoder (stem + 5 khối conv) / decoder (`dec_*`) / đầu ra (`head_*`)."""
    parts = {"encoder": 0, "decoder": 0, "head": 0}
    for layer in model.layers:
        n = int(sum(np.prod(w.shape) for w in layer.weights))
        key = "decoder" if layer.name.startswith("dec_") else "head" if layer.name.startswith("head_") else "encoder"
        parts[key] += n
    parts["total"] = sum(parts.values())
    return parts


def nyquist_energy(images: np.ndarray) -> float:
    """Biên độ phổ trung bình ở 3 tần số Nyquist (chu kỳ 2 pixel theo dọc / ngang / chéo) — dấu hiệu vân bàn cờ.

    images: [B, H, W, 3] trong [0, 1]. Dùng ảnh xám, bỏ thành phần trung bình.
    """
    gray = images.mean(axis=-1)
    gray = gray - gray.mean(axis=(1, 2), keepdims=True)
    f = np.abs(np.fft.fft2(gray))
    h, w = gray.shape[1] // 2, gray.shape[2] // 2
    return float((f[:, h, 0] + f[:, 0, w] + f[:, h, w]).mean() / 3)


def evaluate_test(model: tf.keras.Model, test_ds: tf.data.Dataset) -> dict:
    """MSE, PSNR trung bình trên từng ảnh test + tỉ lệ năng lượng Nyquist (tái tạo / gốc)."""
    infer = tf.function(lambda x: model(x, training=False))
    mses, psnrs, ny_pred, ny_true = [], [], [], []
    for x, target in test_ds:
        pred = infer(x)
        mses.append(tf.reduce_mean(tf.square(pred - target), axis=[1, 2, 3]).numpy())
        psnrs.append(psnr(target, pred).numpy())
        ny_pred.append(nyquist_energy(pred.numpy()))
        ny_true.append(nyquist_energy(target.numpy()))
    return {
        "n_test": int(sum(len(m) for m in mses)),
        "mse": float(np.concatenate(mses).mean()),
        "psnr_db": float(np.concatenate(psnrs).mean()),
        "nyquist_ratio": float(np.mean(ny_pred) / np.mean(ny_true)),
    }


def train_one(name: str, cfg: dict, train_ds, val_ds, test_ds) -> dict:
    tcfg, paths, e = cfg["train"], cfg["paths"], cfg["eval"]
    utils.set_seed(cfg["seed"], cfg.get("deterministic", False))  # cùng khởi tạo cho mọi model
    model = get_model(name, cfg)
    model.summary()
    model.compile(optimizer=build_optimizer(tcfg), loss="mse", metrics=[psnr])
    ckpt = Path(paths["checkpoint_dir"]) / f"{name}.keras"
    timer = utils.EpochTimeCallback()
    hist = model.fit(
        train_ds, validation_data=val_ds, epochs=tcfg["epochs"], verbose=2,
        callbacks=[
            timer,
            tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", mode="min", save_best_only=True),
            tf.keras.callbacks.CSVLogger(str(Path(paths["results_dir"]) / f"train_log_{name}.csv")),
        ],
    )
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    best = tf.keras.models.load_model(ckpt, compile=False)
    test = evaluate_test(best, test_ds)
    speed = {f"bs{b}": measure_inference_speed(best, cfg["data"]["img_size"], b, e["speed_warmup"], e["speed_runs"])
             for b in e["speed_batch_sizes"]}
    result = {
        "model": name,
        "upsampling_layer": LABELS[name],
        "params": params_by_part(best),
        "macs": count_macs(best),
        "test": test,
        "speed_gpu": speed,
        "best_epoch": int(np.argmin(h["val_loss"])) + 1,
        "best_val_loss": float(min(h["val_loss"])),
        "mean_epoch_time_s": timer.mean_epoch_time(skip_first=True),
        "history": h,
        "env": {"tensorflow": tf.__version__, "gpu": _gpu_name()},
        "config": {"train": tcfg, "autoencoder": cfg["autoencoder"], "seed": cfg["seed"]},
    }
    utils.save_json(result, Path(paths["results_dir"]) / f"ae_{name}.json")
    print(f"\n[{name}] test MSE = {test['mse']:.5f} | PSNR = {test['psnr_db']:.2f} dB | Nyquist = {test['nyquist_ratio']:.2f}"
          f" | tham số decoder = {result['params']['decoder']:,} | MAC decoder = {result['macs'].get('decoder', 0):,} | "
          + " | ".join(f"{k}: {v['median_ms_per_img']:.3f} ms/ảnh" for k, v in speed.items()), flush=True)
    return result | {"_model": best}


def plot_history(results: dict, out: Path) -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, r in results.items():
        h = r["history"]
        ep = range(1, len(h["loss"]) + 1)
        axes[0].plot(ep, h["val_loss"], label=f"{LABELS[name]} (val)")
        axes[0].plot(ep, h["loss"], "--", alpha=0.6, label=f"{LABELS[name]} (train)")
        axes[1].plot(ep, h["val_psnr"], label=f"{LABELS[name]} (val)")
    axes[0].set(title="MSE", xlabel="epoch", yscale="log")
    axes[1].set(title="PSNR (dB, càng cao càng tốt)", xlabel="epoch")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = out / "ae_history.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_reconstructions(models_: dict, images: np.ndarray, out: Path, crop: int = 32) -> Path:
    """Ảnh gốc + ảnh tái tạo của từng model; nửa phải là vùng giữa phóng to (thấy rõ vân bàn cờ / độ mờ)."""
    import matplotlib.pyplot as plt

    preds = {m: model(images, training=False).numpy() for m, model in models_.items()}
    originals = images / 255.0
    cols = [("Ảnh gốc", originals)] + [(LABELS[m], p) for m, p in preds.items()]
    n, k = len(images), len(cols)
    s = images.shape[1] // 2 - crop // 2
    fig, axes = plt.subplots(n, 2 * k, figsize=(2.2 * 2 * k, 2.3 * n), squeeze=False)
    for i in range(n):
        for j, (title, arr) in enumerate(cols):
            axes[i, j].imshow(np.clip(arr[i], 0, 1))
            axes[i, k + j].imshow(np.clip(arr[i, s:s + crop, s:s + crop], 0, 1), interpolation="nearest")
            if i == 0:
                axes[i, j].set_title(title, fontsize=9, fontweight="bold")
                axes[i, k + j].set_title(f"{title}\n(giữa {crop}x{crop}, phóng to)", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Tái tạo ảnh test: Conv2DTranspose vs UpSampling2D (cùng encoder, cùng số tham số decoder)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out / "ae_reconstructions.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def dry_run(names: list[str], cfg: dict) -> None:
    """Build + summary + chạy thử + lưu/load .keras + đếm tham số / MAC — không cần dữ liệu."""
    img = cfg["data"]["img_size"]
    x = tf.random.uniform((2, img, img, 3), 0, 255)
    for name in names:
        model = get_model(name, cfg)
        model.summary()
        y = model(x, training=False)
        with tempfile.TemporaryDirectory() as tmp:
            model.save(f"{tmp}/{name}.keras")
            diff = float(tf.reduce_max(tf.abs(tf.keras.models.load_model(f"{tmp}/{name}.keras")(x, training=False) - y)))
        print(f"[{name}] {tuple(x.shape)} -> {tuple(y.shape)} | tham số {params_by_part(model)} | MAC {count_macs(model)}"
              f" | lưu/load sai khác {diff:.2e}", flush=True)


def main() -> None:
    args = parse_args()
    cfg = utils.load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = args.data_dir
    setup(cfg)
    if args.dry_run:
        dry_run(args.models, cfg)
        return

    train_ds, val_ds, test_ds, _ = data.get_datasets(cfg)
    train_ds, val_ds, test_ds = map(to_reconstruction, (train_ds, val_ds, test_ds))
    results = {m: train_one(m, cfg, train_ds, val_ds, test_ds) for m in args.models}

    out = Path(cfg["paths"]["figures_dir"])
    print("Đã lưu:", plot_history(results, out))
    n = int(cfg["autoencoder"]["n_show"])
    images = next(iter(test_ds.unbatch().batch(64)))[0].numpy()[::64 // n][:n]  # rải đều trong batch đầu
    print("Đã lưu:", plot_reconstructions({m: r["_model"] for m, r in results.items()}, images, out))

    print("\n===== TỔNG HỢP (tập test) =====")
    print(f"{'model':<14}{'MSE':>10}{'PSNR':>9}{'Nyquist':>9}{'tham số dec':>13}{'MAC dec':>14}{'ms bs1':>9}{'ms bs64':>9}")
    for m, r in results.items():
        t, sp = r["test"], r["speed_gpu"]
        print(f"{m:<14}{t['mse']:>10.5f}{t['psnr_db']:>9.2f}{t['nyquist_ratio']:>9.2f}{r['params']['decoder']:>13,}"
              f"{r['macs'].get('decoder', 0):>14,}{sp['bs1']['median_ms_per_img']:>9.3f}{sp['bs64']['median_ms_per_img']:>9.3f}")


if __name__ == "__main__":
    main()
