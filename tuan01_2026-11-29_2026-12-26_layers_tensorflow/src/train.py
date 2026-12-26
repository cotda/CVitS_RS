"""Huấn luyện MỘT model theo tên, với điều kiện train giống nhau cho mọi model.

Cách dùng (chạy từ thư mục tuan01_2026-11-29_2026-12-26_layers_tensorflow/):
    python -m src.train --model depthwise --dry-run       # chỉ build model, in tham số (không cần dữ liệu)
    python -m src.train --model depthwise --epochs 2      # chạy thử nhanh
    python -m src.train --model depthwise                 # chạy đủ theo config

Tên model hợp lệ: conv2d | depthwise | attention | effnet
(hiện mới có `depthwise` trong MODEL_REGISTRY).

Những gì được giữ GIỐNG NHAU cho mọi model (để so sánh công bằng):
    - seed, cách chia train/val/test, 20 lớp, kích thước ảnh, augmentation
    - Stem và Head (src/models/common.py)
    - AdamW cùng learning rate & weight decay, cùng batch size, cùng số epoch
    - KHÔNG dùng EarlyStopping -> model nào cũng train đủ số epoch
    - checkpoint tốt nhất được chọn theo val_accuracy (KHÔNG nhìn tập test)
    - mixed precision bật/tắt như nhau

Đầu ra:
    checkpoints/<model>.keras         model có val_accuracy cao nhất
    results/train_log_<model>.csv     log từng epoch (kèm epoch_time)
    results/history_<model>.json      history + tham số + thời gian + môi trường + config
    figures/history_<model>.png       đường cong loss/accuracy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, utils
from .models import get_model
from .models.common import count_params_by_part

MODEL_CHOICES = ["conv2d", "depthwise", "separable", "attention", "grouped", "sepconv2d", "dilated", "residual", "plain_deep", "residual_deep", "maxpool", "se", "spatialdropout", "effnet"]


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Train 1 model của Phần 01")
    parser.add_argument("--model", required=True, choices=MODEL_CHOICES, help="Tên model cần train")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn file config")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch (để chạy thử)")
    parser.add_argument("--data-dir", default=None, help="Ghi đè paths.data_dir (ví dụ /kaggle/working/data)")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ build model + in số tham số, không train")
    parser.add_argument("--seed", type=int, default=None,
                        help="Ghi đè seed (lặp lại thí nghiệm). Kết quả lưu tên <model>_s<seed> để không ghi đè lần chính")
    return parser.parse_args()


def build_optimizer(train_cfg: dict) -> tf.keras.optimizers.Optimizer:
    """AdamW với learning rate CỐ ĐỊNH và weight decay lấy từ config.

    Khi bật mixed precision, Keras tự bọc optimizer bằng LossScaleOptimizer lúc compile.
    """
    return tf.keras.optimizers.AdamW(
        learning_rate=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )


def build_callbacks(model_name: str, cfg: dict) -> tuple[utils.EpochTimeCallback, list[tf.keras.callbacks.Callback]]:
    """Tạo callback: EpochTimeCallback (đứng đầu), ModelCheckpoint, CSVLogger.

    Returns:
        (timer_cb, callbacks) — trả riêng timer_cb để đọc thời gian sau khi train.
    """
    paths = cfg["paths"]
    timer_cb = utils.EpochTimeCallback()
    callbacks = [
        timer_cb,  # phải đứng trước CSVLogger để `epoch_time` được ghi vào log
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(Path(paths["checkpoint_dir"]) / f"{model_name}.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.CSVLogger(str(Path(paths["results_dir"]) / f"train_log_{model_name}.csv")),
    ]
    return timer_cb, callbacks


def _gpu_name() -> str:
    """Tên GPU đang dùng (để ghi vào kết quả), hoặc "CPU" nếu không có GPU."""
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        return "CPU"
    return tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")


def _print_params(model_name: str, params: dict[str, int]) -> None:
    print(f"\n[{model_name}] Số tham số:")
    for key in ["stem", "core", "head", "total", "trainable", "non_trainable"]:
        print(f"  {key:<14}{params[key]:>12,}")


def setup(cfg: dict) -> None:
    """Đặt seed + mixed precision + tạo thư mục đầu ra. Gọi TRƯỚC khi build dữ liệu/model."""
    utils.set_seed(cfg["seed"], cfg.get("deterministic", False))
    if cfg["train"].get("mixed_precision"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    for key in ("checkpoint_dir", "results_dir", "figures_dir"):
        Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)


def train(model_name: str, cfg: dict, run_name: str | None = None) -> dict:
    """Train một model và trả về tóm tắt kết quả.

    Returns:
        dict gồm: model, params, epochs, epoch_times_s, mean_epoch_time_s,
        best_val_accuracy, best_epoch, history, env, config, ...
    `run_name`: tên dùng cho file đầu ra (mặc định = model_name; khi lặp seed: <model>_s<seed>).
    """
    run_name = run_name or model_name
    setup(cfg)
    tcfg, paths = cfg["train"], cfg["paths"]

    # 1. Dữ liệu (tập test KHÔNG dùng ở đây)
    train_ds, val_ds, _, class_names = data.get_datasets(cfg)

    # 2. Model
    model = get_model(model_name, cfg)
    model.summary()
    params = count_params_by_part(model)
    _print_params(run_name, params)

    model.compile(
        optimizer=build_optimizer(tcfg),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # 3. Train
    timer_cb, callbacks = build_callbacks(run_name, cfg)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=tcfg["epochs"],
        callbacks=callbacks,
        verbose=2,  # 1 dòng / epoch, dễ đọc khi chạy qua `!python` trong notebook
    )

    # 4. Tổng hợp & lưu
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_idx = int(np.argmax(hist["val_accuracy"]))
    summary = {
        "model": run_name,
        "base_model": model_name,
        "seed": cfg["seed"],
        "params": params,
        "epochs": tcfg["epochs"],
        "epoch_times_s": timer_cb.epoch_times,
        "first_epoch_time_s": timer_cb.epoch_times[0],
        "mean_epoch_time_s": timer_cb.mean_epoch_time(skip_first=True),
        "best_val_accuracy": hist["val_accuracy"][best_idx],
        "best_epoch": best_idx + 1,
        "train_accuracy_at_best": hist["accuracy"][best_idx],
        "class_names": class_names,
        "history": hist,
        "env": {
            "tensorflow": tf.__version__,
            "gpu": _gpu_name(),
            "mixed_precision": bool(tcfg.get("mixed_precision")),
        },
        "config": cfg,
    }
    utils.save_json(summary, Path(paths["results_dir"]) / f"history_{run_name}.json")
    utils.plot_history(hist, run_name, paths["figures_dir"])
    return summary


def dry_run(model_name: str, cfg: dict) -> dict[str, int]:
    """Kiểm tra nhanh, không cần dữ liệu (chạy được cả trên CPU):

    build model -> in số tham số -> chạy thử 1 batch ảnh ngẫu nhiên
    -> lưu .keras rồi load lại (bắt lỗi layer tuỳ biến không serialize được).
    """
    import tempfile

    setup(cfg)
    model = get_model(model_name, cfg)
    model.summary()
    params = count_params_by_part(model)
    _print_params(model_name, params)

    img = cfg["data"]["img_size"]
    x = tf.random.uniform((2, img, img, 3), 0, 255)
    y = model(x, training=False)
    print(f"Chạy thử: input {tuple(x.shape)} -> output {tuple(y.shape)}, tổng xác suất = {float(tf.reduce_sum(y[0])):.3f}")

    with tempfile.TemporaryDirectory() as tmp:
        path = f"{tmp}/{model_name}.keras"
        model.save(path)
        reloaded = tf.keras.models.load_model(path)
        diff = float(tf.reduce_max(tf.abs(reloaded(x, training=False) - y)))
    print(f"Lưu/load .keras: OK (sai khác output sau khi load = {diff:.2e})")
    return params


def main() -> None:
    """Điểm vào CLI."""
    args = parse_args()
    cfg = utils.load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = args.data_dir

    if args.dry_run:
        dry_run(args.model, cfg)
        return

    run_name = None
    if args.seed is not None and args.seed != cfg["seed"]:
        cfg["seed"] = args.seed
        run_name = f"{args.model}_s{args.seed}"
    s = train(args.model, cfg, run_name)
    print(
        f"\n[{s['model']}] xong {s['epochs']} epoch | "
        f"best val_acc = {s['best_val_accuracy']:.4f} (epoch {s['best_epoch']}) | "
        f"train_acc lúc đó = {s['train_accuracy_at_best']:.4f} | "
        f"thời gian/epoch (bỏ epoch 1) = {s['mean_epoch_time_s']:.1f}s | "
        f"tham số lõi = {s['params']['core']:,}"
    )


if __name__ == "__main__":
    main()
