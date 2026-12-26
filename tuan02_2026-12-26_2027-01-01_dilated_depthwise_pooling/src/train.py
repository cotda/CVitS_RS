"""Train toàn bộ mục A: mọi tổ hợp bộ dữ liệu x model x seed.

    python -m src.train --dry-run                              # chỉ build model, in tham số và vùng nhìn
    python -m src.train                                        # đủ theo config (30 lần train)
    python -m src.train --datasets resisc45 --seeds 42         # một phần
    python -m src.train --datasets resisc45 --img-size 256 --models separable dw_dilated2

Lần chạy nào đã có kết quả thì bỏ qua, nên bị ngắt giữa chừng thì chạy lại lệnh cũ là được.
Tập test KHÔNG dùng ở đây; checkpoint chọn theo val_accuracy. Không EarlyStopping. Learning rate giảm theo cosine, chung cho mọi model.

Đầu ra mỗi lần train: checkpoints/<lần chạy>.keras và results/runs/<lần chạy>.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, utils
from .models import get_model, theoretical_rf
from .models.common import count_macs, count_params_by_part


class EpochTimer(tf.keras.callbacks.Callback):
    """Ghi thời gian từng epoch (gồm validation)."""

    def on_train_begin(self, logs=None):
        self.times: list[float] = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(time.perf_counter() - self._t0)


def set_policy(cfg: dict) -> None:
    tf.keras.mixed_precision.set_global_policy("mixed_float16" if cfg["train"]["mixed_precision"] else "float32")


def train_one(dataset: str, splits: dict, model_name: str, seed: int, cfg: dict) -> dict:
    """Train một model với một seed, lưu checkpoint tốt nhất theo val và file kết quả."""
    name = utils.run_name(dataset, cfg["data"]["img_size"], model_name, seed)
    ckpt = Path(cfg["paths"]["checkpoint_dir"]) / f"{name}.keras"
    out = Path(cfg["paths"]["results_dir"]) / "runs" / f"{name}.json"
    if out.exists() and ckpt.exists():
        print(f"[{name}] đã có kết quả, bỏ qua")
        return utils.load_json(out)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    if cfg.get("deterministic"):
        tf.config.experimental.enable_op_determinism()
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    t = cfg["train"]
    model = get_model(model_name, cfg)
    lr = t["learning_rate"]
    if t["lr_schedule"] == "cosine":  # giảm theo từng bước train, về 0 ở cuối epoch cuối
        steps = int(np.ceil(len(splits["train"][1]) / cfg["data"]["batch_size"]))
        lr = tf.keras.optimizers.schedules.CosineDecay(lr, decay_steps=steps * t["epochs"])
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=t["weight_decay"]),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"],
    )
    timer = EpochTimer()
    print(f"\n===== {name} =====", flush=True)
    hist = model.fit(
        data.make_dataset(splits["train"], cfg, seed=seed),
        validation_data=data.make_dataset(splits["val"], cfg),
        epochs=t["epochs"], verbose=2,
        callbacks=[timer, tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy", mode="max",
                                                            save_best_only=True)],
    ).history
    hist = {k: [float(v) for v in vals] for k, vals in hist.items()}
    best = int(np.argmax(hist["val_accuracy"]))
    result = {
        "run": name, "dataset": dataset, "model": model_name, "seed": seed, "img_size": cfg["data"]["img_size"],
        "params_core": count_params_by_part(model)["core"], "macs_core": count_macs(model)["core"],
        "theoretical_rf": theoretical_rf(model_name, cfg),
        "best_epoch": best + 1, "best_val_accuracy": hist["val_accuracy"][best],
        "train_accuracy_at_best": hist["accuracy"][best],
        "epoch_time_s": float(np.mean(timer.times[1:] or timer.times)),  # bỏ epoch đầu (biên dịch graph)
        "history": hist, "tensorflow": tf.__version__, "config": cfg,
    }
    utils.save_json(result, out)
    print(f"[{name}] val tốt nhất = {result['best_val_accuracy']:.4f} (epoch {best + 1}/{t['epochs']}), "
          f"{result['epoch_time_s']:.1f} s/epoch", flush=True)
    return result


def dry_run(cfg: dict) -> None:
    """Không cần dữ liệu: build, chạy 1 batch, lưu rồi load lại từng model."""
    import tempfile

    size = cfg["data"]["img_size"]
    x = tf.random.uniform((2, size, size, 3), 0, 255)
    print(f"{'model':<16}{'tham số lõi':>12}{'MAC lõi':>14}{'vùng nhìn':>11}")
    for name in cfg["experiment"]["models"]:
        model = get_model(name, cfg)
        y = model(x, training=False)
        with tempfile.TemporaryDirectory() as tmp:
            model.save(f"{tmp}/m.keras")
            diff = float(tf.reduce_max(tf.abs(tf.keras.models.load_model(f"{tmp}/m.keras")(x, training=False) - y)))
        if diff > 1e-3:
            raise RuntimeError(f"{name}: output sau khi load lại khác {diff}")
        print(f"{name:<16}{count_params_by_part(model)['core']:>12,}{count_macs(model)['core']:>14,}"
              f"{theoretical_rf(name, cfg):>8} px")


def run(cfg: dict) -> None:
    set_policy(cfg)
    exp = cfg["experiment"]
    for dataset in exp["datasets"]:
        splits, _ = data.load_arrays(dataset, cfg)
        for seed in exp["seeds"]:  # xong trọn một seed rồi mới sang seed sau -> dừng sớm vẫn so sánh được
            for model_name in exp["models"]:
                train_one(dataset, splits, model_name, seed, cfg)


def main() -> None:
    p = argparse.ArgumentParser(description="Train mục A")
    utils.add_common_args(p)
    p.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch (chạy thử)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    cfg = utils.config_from_args(args)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.dry_run:
        set_policy(cfg)
        dry_run(cfg)
    else:
        run(cfg)


if __name__ == "__main__":
    main()
