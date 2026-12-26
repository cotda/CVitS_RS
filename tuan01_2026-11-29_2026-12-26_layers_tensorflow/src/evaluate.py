"""Đánh giá các model đã train trên tập TEST — bước cuối, dùng để báo cáo kết quả.

Cách dùng (chạy từ thư mục tuan01_2026-11-29_2026-12-26_layers_tensorflow/):
    python -m src.evaluate --models depthwise conv2d attention
    python -m src.evaluate --models depthwise conv2d attention --checkpoint-dir /kaggle/input --data-dir /tmp/tfds

Nên đánh giá TẤT CẢ model trong CÙNG một lần chạy (cùng máy, cùng GPU) để số đo tốc độ
so sánh được với nhau.

Đo:
    - Top-1 accuracy trên tập test (split "validation" của tfds) — tập này KHÔNG được dùng
      khi train hay chọn checkpoint, nên đây là con số khách quan để so sánh.
    - Số tham số (stem / lõi / head).
    - Tốc độ suy luận (ms/ảnh) ở batch 1 (độ trễ 1 ảnh) và batch lớn (thông lượng).
      Chỉ đo model, không gồm đọc dữ liệu -> phản ánh đúng chi phí tính toán của layer.
    - Các cặp lớp hay bị nhầm nhất + accuracy từng lớp.
    - Lưới ảnh phân loại sai.

Đầu ra:
    results/eval_<model>.json
    results/results.csv                 (1 dòng / model — để điền bảng trong README)
    figures/misclassified_<model>.png
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, models, utils  # noqa: F401 — import models để đăng ký layer tuỳ biến trước khi load_model
from .models.common import count_params_by_part

MODEL_CHOICES = ["conv2d", "depthwise", "separable", "attention", "grouped", "sepconv2d", "dilated", "residual", "plain_deep", "residual_deep", "maxpool", "se", "spatialdropout", "effnet"]


def _model_name(name: str) -> str:
    """Tên model hợp lệ: một trong MODEL_CHOICES, hoặc <model>_s<seed> (checkpoint của lần lặp seed)."""
    base = re.sub(r"_s\d+$", "", name)
    if base not in MODEL_CHOICES:
        raise argparse.ArgumentTypeError(f"'{name}' không hợp lệ. Có: {MODEL_CHOICES} (hoặc <model>_s<seed>)")
    return name


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Đánh giá các model của Phần 01 trên tập test")
    parser.add_argument("--models", nargs="+", required=True, type=_model_name,
                        help="Các model cần đánh giá; lần lặp seed viết <model>_s<seed> (vd conv2d_s1)")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn file config")
    parser.add_argument("--checkpoint-dir", default=None, help="Thư mục chứa <model>.keras, tìm SAU paths.checkpoint_dir (vd /kaggle/input)")
    parser.add_argument("--data-dir", default=None, help="Ghi đè paths.data_dir")
    return parser.parse_args()


def predict_all(model: tf.keras.Model, ds: tf.data.Dataset, max_wrong: int = 25) -> dict:
    """Dự đoán toàn bộ `ds` (chế độ suy luận), giữ lại tối đa `max_wrong` ảnh bị đoán sai.

    Returns:
        dict: y_true, y_pred, confidence (xác suất của lớp dự đoán), wrong_images,
        wrong_true, wrong_pred, wrong_conf.
    """
    infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    y_true, y_pred, conf = [], [], []
    wrong_img, wrong_true, wrong_pred, wrong_conf = [], [], [], []
    for x, y in ds:
        probs = infer(x).numpy()
        pred, yt = probs.argmax(-1), y.numpy()
        y_true.append(yt)
        y_pred.append(pred)
        conf.append(probs.max(-1))
        if len(wrong_img) < max_wrong:
            idx = np.where(pred != yt)[0][: max_wrong - len(wrong_img)]
            wrong_img.extend(x.numpy()[idx])
            wrong_true.extend(yt[idx])
            wrong_pred.extend(pred[idx])
            wrong_conf.extend(probs.max(-1)[idx])
    return {
        "y_true": np.concatenate(y_true),
        "y_pred": np.concatenate(y_pred),
        "confidence": np.concatenate(conf),
        "wrong_images": np.array(wrong_img),
        "wrong_true": np.array(wrong_true, dtype=int),
        "wrong_pred": np.array(wrong_pred, dtype=int),
        "wrong_conf": np.array(wrong_conf),
    }


def measure_inference_speed(
    model: tf.keras.Model,
    img_size: int,
    batch_size: int = 1,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[str, float]:
    """Đo tốc độ suy luận (ms/ảnh) trên ảnh ngẫu nhiên, chỉ tính phần model.

    - Bọc model trong `tf.function` (đồ thị đã biên dịch, giống khi triển khai).
    - Warm-up `n_warmup` lần (không tính) để loại thời gian biên dịch / khởi động GPU.
    - Mỗi lần đo gọi `.numpy()` để chờ GPU tính xong rồi mới dừng đồng hồ
      (GPU chạy bất đồng bộ, không chờ thì sẽ đo sai).
    """
    x = tf.random.uniform((batch_size, img_size, img_size, 3), 0, 255)
    infer = tf.function(lambda t: model(t, training=False))
    for _ in range(n_warmup):
        infer(x).numpy()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        infer(x).numpy()
        times.append(time.perf_counter() - t0)
    per_img = np.array(times) * 1000 / batch_size
    return {
        "batch_size": batch_size,
        "mean_ms_per_img": float(per_img.mean()),
        "median_ms_per_img": float(np.median(per_img)),
        "std_ms_per_img": float(per_img.std()),
        "images_per_s": float(1000 / np.median(per_img)),
    }


def confusion_pairs(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], top_k: int = 10) -> list[dict]:
    """Liệt kê `top_k` cặp (lớp đúng -> lớp đoán) bị nhầm nhiều nhất."""
    k = len(class_names)
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    np.fill_diagonal(cm, 0)
    order = np.argsort(cm, axis=None)[::-1][:top_k]
    pairs = []
    for flat in order:
        t, p = divmod(int(flat), k)
        if cm[t, p] == 0:
            break
        pairs.append({
            "true": class_names[t],
            "pred": class_names[p],
            "count": int(cm[t, p]),
            "pct_of_true_class": float(cm[t, p] / max(1, np.sum(y_true == t))),
        })
    return pairs


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict[str, float]:
    return {name: float(np.mean(y_pred[y_true == c] == c)) for c, name in enumerate(class_names) if np.any(y_true == c)}


def evaluate_model(name: str, ckpt: Path, test_ds: tf.data.Dataset, class_names: list[str], cfg: dict) -> dict:
    """Đánh giá 1 model: Top-1, tham số, tốc độ, cặp nhầm, ảnh sai. Trả về dict kết quả."""
    e, paths = cfg["eval"], cfg["paths"]
    print(f"\n===== {name} ({ckpt}) =====", flush=True)
    model = tf.keras.models.load_model(ckpt)
    params = count_params_by_part(model)

    pred = predict_all(model, test_ds, max_wrong=e["num_misclassified"])
    top1 = float(np.mean(pred["y_true"] == pred["y_pred"]))

    speed = {
        f"bs{b}": measure_inference_speed(model, cfg["data"]["img_size"], b, e["speed_warmup"], e["speed_runs"])
        for b in e["speed_batch_sizes"]
    }

    result = {
        "model": name,
        "checkpoint": str(ckpt),
        "top1_test": top1,
        "n_test": int(len(pred["y_true"])),
        "params": params,
        "speed": speed,
        "per_class_accuracy": per_class_accuracy(pred["y_true"], pred["y_pred"], class_names),
        "top_confusions": confusion_pairs(pred["y_true"], pred["y_pred"], class_names),
        "mean_confidence_correct": float(pred["confidence"][pred["y_true"] == pred["y_pred"]].mean()),
        "mean_confidence_wrong": float(pred["confidence"][pred["y_true"] != pred["y_pred"]].mean()),
        "env": {"tensorflow": tf.__version__},
    }
    utils.save_json(result, Path(paths["results_dir"]) / f"eval_{name}.json")
    utils.plot_misclassified(
        pred["wrong_images"], pred["wrong_true"], pred["wrong_pred"], class_names, name, paths["figures_dir"]
    )

    # Gộp thêm số liệu lúc train (nếu có) vào bảng tổng
    row = {
        "model": name,
        "top1_test": round(top1, 4),
        "params_core": params["core"],
        "params_total": params["total"],
    }
    hist_path = Path(paths["results_dir"]) / f"history_{name}.json"
    if hist_path.exists():
        h = utils.load_json(hist_path)
        row.update(best_val_accuracy=round(h["best_val_accuracy"], 4), mean_epoch_time_s=round(h["mean_epoch_time_s"], 1))
    for key, s in speed.items():
        row[f"ms_per_img_{key}"] = round(s["median_ms_per_img"], 3)
    utils.append_results_csv(row, Path(paths["results_dir"]) / "results.csv")

    print(f"Top-1 test = {top1:.4f} | tham số lõi = {params['core']:,} | "
          + " | ".join(f"{k}: {v['median_ms_per_img']:.3f} ms/ảnh" for k, v in speed.items()), flush=True)
    return result


def main() -> None:
    """Điểm vào CLI: đánh giá lần lượt các model trên cùng tập test, cùng GPU."""
    args = parse_args()
    cfg = utils.load_config(args.config)
    if args.data_dir is not None:
        cfg["paths"]["data_dir"] = args.data_dir
    utils.set_seed(cfg["seed"], cfg.get("deterministic", False))
    Path(cfg["paths"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["figures_dir"]).mkdir(parents=True, exist_ok=True)
    # checkpoints/ của chính lần chạy trước (model vừa train), rồi tới --checkpoint-dir (vd dataset Kaggle)
    ckpt_root = [cfg["paths"]["checkpoint_dir"], args.checkpoint_dir]

    _, _, test_ds, class_names = data.get_datasets(cfg)

    results = [
        evaluate_model(m, utils.find_checkpoint(ckpt_root, m), test_ds, class_names, cfg) for m in args.models
    ]

    print("\n===== TỔNG HỢP (tập test) =====")
    print(f"{'model':<11}{'top1':>8}{'tham số lõi':>14}" + "".join(f"{'ms/ảnh ' + k:>16}" for k in results[0]["speed"]))
    for r in results:
        print(f"{r['model']:<11}{r['top1_test'] * 100:>7.2f}%{r['params']['core']:>14,}"
              + "".join(f"{s['median_ms_per_img']:>16.3f}" for s in r["speed"].values()))


if __name__ == "__main__":
    main()
