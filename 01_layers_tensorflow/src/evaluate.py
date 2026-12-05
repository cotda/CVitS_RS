"""Đánh giá một model đã train trên tập TEST.

Cách dùng (chạy từ thư mục 01_layers_tensorflow/):
    python -m src.evaluate --model depthwise --config configs/config.yaml
    python -m src.evaluate --model depthwise --checkpoint checkpoints/depthwise.keras

Đo:
    - Top-1 accuracy trên tập test (split "validation" của tfds).
    - Số tham số (trainable / non-trainable / tổng).
    - Tốc độ suy luận (ms/ảnh): có warm-up, đo nhiều lần, lấy trung bình/median.
    - Ảnh phân loại sai: lưu lưới ảnh vào figures/.

Đầu ra:
    results/eval_<model>.json
    results/results.csv   (gộp tất cả model — để điền bảng trong README)
    figures/misclassified_<model>.png
"""

from __future__ import annotations

import argparse

import numpy as np
import tensorflow as tf

MODEL_CHOICES = ["conv2d", "depthwise", "attention", "effnet"]


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""
    parser = argparse.ArgumentParser(description="Đánh giá 1 model của Phần 01")
    parser.add_argument("--model", required=True, choices=MODEL_CHOICES, help="Tên model")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn file config")
    parser.add_argument("--checkpoint", default=None, help="Mặc định: checkpoints/<model>.keras")
    return parser.parse_args()


def evaluate_top1(model: tf.keras.Model, test_ds: tf.data.Dataset) -> float:
    """Tính Top-1 accuracy trên tập test (0..1)."""
    # TODO: model.evaluate(test_ds, return_dict=True)["accuracy"]
    raise NotImplementedError("TODO: evaluate_top1")


def count_parameters(model: tf.keras.Model) -> dict[str, int]:
    """Đếm tham số: {"trainable": ..., "non_trainable": ..., "total": ...}."""
    # TODO: dùng model.trainable_weights / non_trainable_weights + tf.size
    raise NotImplementedError("TODO: count_parameters")


def measure_inference_speed(
    model: tf.keras.Model,
    img_size: int,
    batch_size: int = 1,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[str, float]:
    """Đo tốc độ suy luận (ms/ảnh) trên ảnh ngẫu nhiên.

    Gợi ý:
        - Bọc `model` trong `tf.function` (hoặc gọi `model(x, training=False)`).
        - Chạy warm-up `n_warmup` lần (không tính).
        - Mỗi lần đo: gọi model rồi ép đồng bộ GPU (ví dụ `.numpy()`) trước khi dừng timer.
        - ms/ảnh = thời gian mỗi lần / batch_size * 1000.

    Returns:
        {"mean_ms_per_img": ..., "median_ms_per_img": ..., "std_ms": ..., "batch_size": ...}
    """
    # TODO: hiện thực
    raise NotImplementedError("TODO: measure_inference_speed")


def collect_misclassified(
    model: tf.keras.Model, test_ds: tf.data.Dataset, max_images: int = 25
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Duyệt tập test, lấy tối đa `max_images` ảnh bị đoán sai.

    Returns:
        (images [N, H, W, 3], y_true [N], y_pred [N]).
    """
    # TODO: lặp qua batch, so sánh argmax với nhãn, gom ảnh sai
    raise NotImplementedError("TODO: collect_misclassified")


def confusion_pairs(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], top_k: int = 10) -> list[dict]:
    """(Tuỳ chọn) Liệt kê các cặp lớp hay bị nhầm nhất — phục vụ phần nhận xét."""
    # TODO: dùng tf.math.confusion_matrix, sắp xếp các ô ngoài đường chéo
    raise NotImplementedError("TODO: confusion_pairs")


def main() -> None:
    """Điểm vào CLI: load checkpoint -> đo tất cả chỉ số -> lưu JSON/CSV/hình."""
    args = parse_args()
    # TODO: cfg = utils.load_config(args.config); utils.set_seed(cfg["seed"])
    # TODO: _, _, test_ds, class_names = data.get_datasets(cfg)
    # TODO: model = tf.keras.models.load_model(args.checkpoint or f"checkpoints/{args.model}.keras")
    # TODO: top1, params, speed, misclassified -> utils.save_json, utils.append_results_csv,
    #       utils.plot_misclassified
    # TODO: đọc thêm mean_epoch_time_s từ results/history_<model>.json để ghi chung vào results.csv
    raise NotImplementedError("TODO: main")


if __name__ == "__main__":
    main()
