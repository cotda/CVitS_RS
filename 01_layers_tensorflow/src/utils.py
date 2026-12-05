"""Tiện ích dùng chung: config, seed, đo thời gian, lưu kết quả, vẽ biểu đồ.

Gồm:
    - load_config        : đọc YAML.
    - set_seed           : cố định seed (python, numpy, tensorflow) để tái lập.
    - Timer              : context manager đo thời gian.
    - EpochTimeCallback  : Keras callback ghi thời gian mỗi epoch.
    - save_json / append_results_csv : lưu kết quả vào `results/`.
    - plot_history / plot_compare_histories : vẽ đường cong train -> `figures/`.
    - plot_misclassified : vẽ lưới ảnh phân loại sai -> `figures/`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


# --------------------------------------------------------------------------- config & seed
def load_config(path: str | Path) -> dict:
    """Đọc file YAML cấu hình và trả về dict."""
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Cố định seed cho random, numpy, tensorflow.

    Args:
        seed: giá trị seed (lấy từ config).
        deterministic: True -> bật `enable_op_determinism` để các phép tính trên GPU
            cho kết quả giống hệt nhau giữa các lần chạy. Chậm hơn, nên nếu bật thì
            phải bật cho mọi model để thời gian/epoch còn so sánh được.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Một lệnh đặt seed cho cả `random`, `numpy` và `tensorflow`.
    tf.keras.utils.set_random_seed(seed)
    if deterministic:
        tf.config.experimental.enable_op_determinism()


# --------------------------------------------------------------------------- đo thời gian
class Timer:
    """Context manager đo thời gian thực thi (giây).

    Ví dụ:
        with Timer() as t:
            ...
        print(t.elapsed)
    """

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self.start


class EpochTimeCallback(tf.keras.callbacks.Callback):
    """Ghi thời gian mỗi epoch (giây, GỒM cả bước validation) vào `self.epoch_times`.

    Epoch đầu tiên luôn chậm hơn vì phải: đọc + giải mã + resize ảnh rồi đưa vào cache,
    và TensorFlow biên dịch graph. Vì vậy khi so sánh tốc độ giữa các model,
    dùng `mean_epoch_time(skip_first=True)`.

    Đặt callback này ĐẦU danh sách callbacks để `epoch_time` có mặt trong `logs`
    trước khi CSVLogger ghi ra file.
    """

    def on_train_begin(self, logs: dict | None = None) -> None:
        self.epoch_times: list[float] = []

    def on_epoch_begin(self, epoch: int, logs: dict | None = None) -> None:
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        elapsed = time.perf_counter() - self._start
        self.epoch_times.append(elapsed)
        if logs is not None:
            logs["epoch_time"] = elapsed

    def mean_epoch_time(self, skip_first: bool = True) -> float:
        """Thời gian trung bình mỗi epoch; bỏ epoch đầu nếu có từ 2 epoch trở lên."""
        times = self.epoch_times[1:] if skip_first and len(self.epoch_times) > 1 else self.epoch_times
        return float(np.mean(times)) if times else float("nan")


def find_checkpoint(roots: str | Path | list, model_name: str) -> Path:
    """Tìm file `<model_name>.keras` trong một hoặc nhiều thư mục (tìm cả thư mục con), theo thứ tự.

    Dùng được cả với `checkpoints/` lúc train lẫn dataset Kaggle gắn vào `/kaggle/input`
    (đường dẫn gắn dataset có thể khác nhau giữa các phiên bản Kaggle). Truyền nhiều thư mục
    khi trong cùng một kernel vừa train model mới (checkpoints/) vừa dùng checkpoint cũ (dataset).
    """
    roots = [roots] if isinstance(roots, (str, Path)) else [r for r in roots if r]
    for root in map(Path, roots):
        if not root.exists():
            continue
        direct = root / f"{model_name}.keras"
        if direct.exists():
            return direct
        found = sorted(root.rglob(f"{model_name}.keras"))
        if found:
            return found[0]
    raise FileNotFoundError(f"Không tìm thấy {model_name}.keras trong {roots}")


# --------------------------------------------------------------------------- lưu kết quả
def _to_builtin(obj: Any) -> Any:
    """Chuyển kiểu numpy / Path sang kiểu Python thường để ghi JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Không ghi được kiểu {type(obj)} ra JSON")


def save_json(data: dict, path: str | Path) -> None:
    """Lưu dict ra JSON (UTF-8, indent=2, giữ nguyên tiếng Việt). Tự tạo thư mục cha."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_to_builtin)


def load_json(path: str | Path) -> dict:
    """Đọc file JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def append_results_csv(row: dict, path: str | Path) -> None:
    """Thêm 1 dòng kết quả (1 model) vào `results/results.csv`.

    Nếu model đã có dòng trong file thì dòng cũ bị thay bằng dòng mới
    (chạy lại model nào thì cập nhật model đó).
    """
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[old["model"] != row["model"]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


# --------------------------------------------------------------------------- biểu đồ
def plot_history(history: dict, model_name: str, out_dir: str | Path) -> Path:
    """Vẽ đường cong train/val loss & accuracy theo epoch.

    Khoảng cách giữa đường train và val cho biết mức overfit của model.

    Args:
        history: `History.history` (dict tên chỉ số -> list giá trị theo epoch).
        model_name: tên model (tiêu đề + tên file).
        out_dir: thư mục `figures/`.

    Returns:
        Đường dẫn file PNG, ví dụ `figures/history_depthwise.png`.
    """
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in [(axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")]:
        ax.plot(epochs, history[metric], marker="o", ms=3, label="train")
        if f"val_{metric}" in history:
            ax.plot(epochs, history[f"val_{metric}"], marker="o", ms=3, label="val")
        ax.set_title(f"{model_name} — {title}")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()

    out = Path(out_dir) / f"history_{model_name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_compare_histories(histories: dict[str, dict], out_dir: str | Path, metric: str = "val_accuracy") -> Path:
    """Vẽ `metric` (mặc định val accuracy) của nhiều model trên cùng một biểu đồ.

    Args:
        histories: {tên model: History.history}.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, hist in histories.items():
        ax.plot(range(1, len(hist[metric]) + 1), hist[metric], marker="o", ms=3, label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric)
    ax.set_title(f"So sánh {metric}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out = Path(out_dir) / f"compare_{metric}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def plot_misclassified(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    model_name: str,
    out_dir: str | Path,
) -> Path:
    """Vẽ lưới ảnh phân loại sai, tiêu đề mỗi ảnh: "đúng: X / đoán: Y".

    Args:
        images: mảng ảnh [N, H, W, 3] dải [0, 255].
        y_true, y_pred: nhãn đúng / nhãn dự đoán [N].
    """
    import matplotlib.pyplot as plt

    n = len(images)
    cols = int(np.ceil(np.sqrt(max(n, 1))))
    rows = int(np.ceil(n / cols)) if n else 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.9 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= n:
            continue
        ax.imshow(np.clip(images[i], 0, 255).astype("uint8"))
        ax.set_title(f"đúng: {class_names[y_true[i]]}\nđoán: {class_names[y_pred[i]]}", fontsize=8)
    fig.suptitle(f"{model_name} — ảnh phân loại sai")
    fig.tight_layout()

    out = Path(out_dir) / f"misclassified_{model_name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
