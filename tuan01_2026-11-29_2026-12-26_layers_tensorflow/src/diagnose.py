"""Chẩn đoán sau khi train: pipeline có lỗi không, và cái gì chi phối thời gian/epoch.

Cách dùng (chạy từ thư mục tuan01_2026-11-29_2026-12-26_layers_tensorflow/, SAU khi đã train):
    python -m src.diagnose --model depthwise --data-dir /tmp/tfds

KHÔNG dùng tập test (test chỉ dành cho evaluate.py, để giữ công bằng).

Các kiểm tra:
    1. Số ảnh mỗi lớp trong train / val -> chia tập có cân bằng không.
    2. Accuracy trên train KHÔNG augment, chế độ suy luận (training=False), so với val:
         - train_noaug cao, val thấp -> overfit (hoặc val lệch phân phối so với train)
         - cả hai cùng thấp          -> model học kém / thống kê BatchNorm chưa ổn định
    3. Phân bố dự đoán trên val -> model có bị dồn vào 1-2 lớp không.
    4. Thời gian 1 lượt đọc train_ds (có augment, KHÔNG có model) so với thời gian/epoch:
         gần bằng nhau -> thời gian/epoch bị pipeline dữ liệu chi phối, không phản ánh layer.

Đầu ra: results/diagnose_<model>.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, models, utils  # noqa: F401 — import models để đăng ký layer tuỳ biến trước khi load_model


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Chẩn đoán 1 model đã train")
    parser.add_argument("--model", required=True, help="Tên model đã train")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn file config")
    parser.add_argument("--checkpoint", default=None, help="Mặc định: checkpoints/<model>.keras")
    parser.add_argument("--data-dir", default=None, help="Ghi đè paths.data_dir")
    return parser.parse_args()


def label_counts(ds: tf.data.Dataset, num_classes: int) -> list[int]:
    """Đếm số ảnh mỗi lớp. Chỉ đọc nhãn, không giải mã ảnh nên nhanh."""
    counts = np.zeros(num_classes, dtype=np.int64)
    for y in ds.map(lambda x, y: y).batch(4096).as_numpy_iterator():
        counts += np.bincount(y, minlength=num_classes)
    return counts.tolist()


def predict_stats(model: tf.keras.Model, ds: tf.data.Dataset, num_classes: int) -> dict:
    """Dự đoán trên `ds` (chế độ suy luận) -> accuracy, phân bố dự đoán, accuracy từng lớp."""
    y_true, y_pred = [], []
    for x, y in ds:
        probs = model(x, training=False)
        y_pred.append(np.argmax(probs.numpy(), axis=-1))
        y_true.append(y.numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    per_class = [
        float(np.mean(y_pred[y_true == c] == c)) if np.any(y_true == c) else None for c in range(num_classes)
    ]
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "pred_counts": np.bincount(y_pred, minlength=num_classes).tolist(),
        "per_class_accuracy": per_class,
    }


def time_pipeline(ds: tf.data.Dataset, passes: int = 2) -> list[float]:
    """Thời gian đọc hết `ds` mỗi lượt (giây). Lượt 1 gồm nạp cache, lượt 2 đọc từ cache."""
    times = []
    for _ in range(passes):
        with utils.Timer() as t:
            for _ in ds:
                pass
        times.append(t.elapsed)
    return times


def main() -> None:
    """Chạy các kiểm tra, in tóm tắt và lưu JSON."""
    args = parse_args()
    cfg = utils.load_config(args.config)
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = args.data_dir
    utils.set_seed(cfg["seed"], cfg.get("deterministic", False))

    d, seed, paths = cfg["data"], cfg["seed"], cfg["paths"]
    k = d["num_classes"]

    # Dựng lại đúng các split như lúc train
    splits, info = data.load_food101(paths["data_dir"], d["val_fraction"])
    class_ids = data.select_classes(info, k, d.get("class_names"))
    all_names = info.features["label"].names
    class_names = [all_names[i] for i in class_ids]
    train_raw = data.filter_and_remap(splits["train"], class_ids)
    val_raw = data.filter_and_remap(splits["val"], class_ids)

    common = dict(
        img_size=d["img_size"],
        batch_size=d["batch_size"],
        cache=d.get("cache", True),
        seed=seed,
        deterministic=cfg.get("deterministic", False),
    )
    train_aug = data.make_dataset(
        train_raw,
        training=True,
        augment=data.build_augmentation(cfg["augmentation"], seed),
        shuffle_buffer=d["shuffle_buffer"],
        **common,
    )
    train_noaug = data.make_dataset(train_raw, training=False, **common)
    val_ds = data.make_dataset(val_raw, training=False, **common)

    report: dict = {"model": args.model, "class_names": class_names}

    # 1. Phân bố nhãn
    report["label_counts"] = {"train": label_counts(train_raw, k), "val": label_counts(val_raw, k)}

    # 4. Thời gian pipeline (không có model)
    first, cached = time_pipeline(train_aug)
    report["pipeline_pass_time_s"] = {"first_pass": first, "cached_pass": cached}
    hist_path = Path(paths["results_dir"]) / f"history_{args.model}.json"
    if hist_path.exists():
        report["train_mean_epoch_time_s"] = utils.load_json(hist_path)["mean_epoch_time_s"]

    # 2 & 3. Dự đoán bằng checkpoint tốt nhất
    ckpt = args.checkpoint or str(Path(paths["checkpoint_dir"]) / f"{args.model}.keras")
    model = tf.keras.models.load_model(ckpt)
    report["train_noaug"] = predict_stats(model, train_noaug, k)
    report["val"] = predict_stats(model, val_ds, k)

    utils.save_json(report, Path(paths["results_dir"]) / f"diagnose_{args.model}.json")

    # Tóm tắt
    print(f"\n===== CHẨN ĐOÁN [{args.model}] =====")
    print(f"Số ảnh/lớp  train: min {min(report['label_counts']['train'])} max {max(report['label_counts']['train'])}"
          f" | val: min {min(report['label_counts']['val'])} max {max(report['label_counts']['val'])}")
    print(f"Accuracy    train (không augment): {report['train_noaug']['accuracy']:.4f}"
          f" | val: {report['val']['accuracy']:.4f}")
    print(f"Dự đoán trên val (số ảnh mỗi lớp): {report['val']['pred_counts']}")
    print(f"Pipeline 1 lượt train (từ cache, có augment, không model): {cached:.1f}s"
          + (f" | thời gian/epoch khi train: {report['train_mean_epoch_time_s']:.1f}s"
             if "train_mean_epoch_time_s" in report else ""))


if __name__ == "__main__":
    main()
