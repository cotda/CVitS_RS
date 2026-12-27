"""Train toàn bộ mục A: mọi tổ hợp bộ dữ liệu x model x seed.

    python -m src.train --dry-run                              # chỉ build model, in tham số và vùng nhìn
    python -m src.train                                        # đủ theo config (30 lần train)
    python -m src.train --datasets resisc45 --seeds 42         # một phần
    python -m src.train --datasets resisc45 --img-size 256 --models separable dw_dilated2

Bị ngắt giữa chừng thì chạy lại lệnh cũ: lần train đã có kết quả được bỏ qua, lần đang dở train tiếp từ epoch
đã xong gần nhất (lưu ở checkpoints/resume/). Cần còn nguyên thư mục checkpoints/.
Phần train tiếp không trùng khít từng số với train liền mạch (thứ tự xáo ảnh và dropout khởi động lại).
Tập test KHÔNG dùng ở đây; checkpoint chọn theo val_accuracy. Không EarlyStopping. Learning rate giảm theo cosine, chung cho mọi model.

Đầu ra mỗi lần train: checkpoints/<lần chạy>.keras và results/runs/<lần chạy>.json
"""

from __future__ import annotations

import argparse
import shutil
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


class ResumeSaver(tf.keras.callbacks.Callback):
    """Sau mỗi epoch lưu model (kèm optimizer) và state.json, đủ để train tiếp nếu bị ngắt.

    Model được ghi ra file mới rồi state.json mới trỏ sang, nên ngắt giữa lúc đang ghi vẫn còn bản trước.
    """

    def __init__(self, folder: Path, state: dict, timer: EpochTimer):
        super().__init__()
        self.folder, self.state, self.timer = folder, state, timer

    def on_epoch_end(self, epoch, logs=None):
        self.folder.mkdir(parents=True, exist_ok=True)
        for key, value in logs.items():
            self.state["history"].setdefault(key, []).append(float(value))
        self.state["times"].append(self.timer.times[-1])
        self.state.update(epoch=epoch + 1, model=f"epoch{epoch + 1}.keras")
        self.model.save(self.folder / self.state["model"])
        utils.save_json(self.state, self.folder / "state.json")
        for old in self.folder.glob("epoch*.keras"):
            if old.name != self.state["model"]:
                old.unlink()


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
    steps = int(np.ceil(len(splits["train"][1]) / cfg["data"]["batch_size"]))
    resume = Path(cfg["paths"]["checkpoint_dir"]) / "resume" / name
    setup = {"train": t, "data": cfg["data"], "model": cfg["model"], "augmentation": cfg["augmentation"]}
    state = utils.load_json(resume / "state.json") if (resume / "state.json").exists() else None
    if state and state["setup"] != setup:
        print(f"[{name}] config đã đổi so với lần train dở, train lại từ đầu")
        state = None
    print(f"\n===== {name} =====", flush=True)
    if state:
        model = tf.keras.models.load_model(resume / state["model"])  # gồm cả optimizer
        done = int(model.optimizer.iterations)
        if done != state["epoch"] * steps:
            raise RuntimeError(f"{name}: optimizer ở bước {done}, đáng lẽ {state['epoch'] * steps}. "
                               f"Xoá {resume} để train lại từ đầu.")
        print(f"[{name}] train tiếp từ epoch {state['epoch'] + 1}/{t['epochs']}", flush=True)
    else:
        shutil.rmtree(resume, ignore_errors=True)
        state = {"setup": setup, "epoch": 0, "history": {}, "times": []}
        model = get_model(model_name, cfg)
        lr = t["learning_rate"]
        if t["lr_schedule"] == "cosine":  # giảm theo từng bước train, về 0 ở cuối epoch cuối
            lr = tf.keras.optimizers.schedules.CosineDecay(lr, decay_steps=steps * t["epochs"])
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=t["weight_decay"]),
            loss="sparse_categorical_crossentropy", metrics=["accuracy"],
        )
    timer = EpochTimer()
    best_so_far = max(state["history"].get("val_accuracy", []), default=None)  # không ghi đè bằng bản kém hơn
    model.fit(
        data.make_dataset(splits["train"], cfg, seed=seed),
        validation_data=data.make_dataset(splits["val"], cfg),
        initial_epoch=state["epoch"], epochs=t["epochs"], verbose=2,
        callbacks=[timer,
                   tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy", mode="max",
                                                      save_best_only=True, initial_value_threshold=best_so_far),
                   ResumeSaver(resume, state, timer)],
    )
    hist = state["history"]
    best = int(np.argmax(hist["val_accuracy"]))
    result = {
        "run": name, "dataset": dataset, "model": model_name, "seed": seed, "img_size": cfg["data"]["img_size"],
        "params_core": count_params_by_part(model)["core"], "macs_core": count_macs(model)["core"],
        "theoretical_rf": theoretical_rf(model_name, cfg),
        "best_epoch": best + 1, "best_val_accuracy": hist["val_accuracy"][best],
        "train_accuracy_at_best": hist["accuracy"][best],
        "epoch_time_s": float(np.mean(state["times"][1:] or state["times"])),  # bỏ epoch đầu (biên dịch graph)
        "history": hist, "tensorflow": tf.__version__, "config": cfg,
    }
    utils.save_json(result, out)
    shutil.rmtree(resume, ignore_errors=True)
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
