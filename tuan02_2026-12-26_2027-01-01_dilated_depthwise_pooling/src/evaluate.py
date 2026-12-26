"""Đánh giá mục A trên tập TEST (chạy sau src.train).

    python -m src.evaluate --data-dir /tmp/data

Với mỗi lần train: Top-1, Top-1 từng lớp và từng nhóm lớp, Top-1 khi ảnh "xa dần", và vùng nhìn thực đo.

Đầu ra (src.plot chỉ cần hai file này để vẽ, không cần TensorFlow hay dữ liệu):
    results/a_eval_<bộ dữ liệu>_<cỡ ảnh>.json
    results/a_erf_<bộ dữ liệu>_<cỡ ảnh>.npz      bản đồ vùng nhìn + ảnh minh hoạ
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, utils
from .train import set_policy


def predict(model: tf.keras.Model, x: np.ndarray, batch: int = 128) -> np.ndarray:
    infer = tf.function(lambda t: model(t, training=False), reduce_retracing=True)
    return np.concatenate([infer(tf.constant(x[i:i + batch], tf.float32)).numpy().argmax(-1)
                           for i in range(0, len(x), batch)])


def effective_receptive_field(model: tf.keras.Model, x: np.ndarray, batch: int = 16) -> np.ndarray:
    """|gradient| của điểm GIỮA feature map cuối theo từng pixel ảnh vào, trung bình trên các ảnh, max = 1.

    Tính ở float32 để gradient nhỏ không bị mất do float16.
    """
    names = [layer.name for layer in model.layers]
    sub = tf.keras.Model(model.inputs, model.layers[names.index("head_pool") - 1].output)
    total = np.zeros(x.shape[1:3])
    for i in range(0, len(x), batch):
        t = tf.constant(x[i:i + batch], tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(t)
            f = tf.cast(sub(t, training=False), tf.float32)
            target = tf.reduce_sum(f[:, f.shape[1] // 2, f.shape[2] // 2, :])
        total += tf.reduce_sum(tf.abs(tape.gradient(target, t)), axis=(0, -1)).numpy()
    return total / max(total.max(), 1e-12)


def area_for_mass(erf: np.ndarray, mass: float = 0.9) -> float:
    """% diện tích ảnh nhỏ nhất chứa `mass` tổng ảnh hưởng. Càng lớn = nhìn càng rộng."""
    v = np.sort(erf.ravel())[::-1]
    return 100.0 * (int(np.searchsorted(np.cumsum(v) / v.sum(), mass)) + 1) / v.size


def load_float32(ckpt: Path, model_name: str, cfg: dict) -> tf.keras.Model:
    """Dựng lại model ở float32 rồi nạp trọng số từ checkpoint."""
    from .models import get_model

    tf.keras.mixed_precision.set_global_policy("float32")
    model = get_model(model_name, cfg)
    model.set_weights(tf.keras.models.load_model(ckpt, compile=False).get_weights())
    return model


def evaluate_dataset(dataset: str, cfg: dict) -> dict:
    exp, size, paths = cfg["experiment"], cfg["data"]["img_size"], cfg["paths"]
    splits, names = data.load_arrays(dataset, cfg)
    x, y = splits["test"]
    groups = {} if dataset == "food101" else cfg["data"]["resisc45"]["groups"]
    far = {str(s): data.simulate_distance(x, s) for s in cfg["eval"]["distance_scales"]}

    # Ảnh đo vùng nhìn: rải đều trên tập test. Ảnh minh hoạ: ảnh đầu tiên của các lớp chọn sẵn, không lựa ảnh đẹp.
    erf_x = x[np.linspace(0, len(x) - 1, min(len(x), cfg["eval"]["erf_images"]), dtype=int)]
    shown = [c for c in cfg["eval"]["erf_examples"] if c in names] or names[:3]
    maps = {"examples": np.stack([x[np.flatnonzero(y == names.index(c))[0]] for c in shown]),
            "example_names": np.array(shown)}
    i0 = int(np.flatnonzero(y == names.index(shown[0]))[0])
    for s, arr in far.items():
        maps[f"far_{s}"] = arr[i0]

    runs = []
    for model_name in exp["models"]:
        erfs = []
        for seed in exp["seeds"]:
            name = utils.run_name(dataset, size, model_name, seed)
            tf.keras.backend.clear_session()
            model = load_float32(Path(paths["checkpoint_dir"]) / f"{name}.keras", model_name, cfg)
            info = utils.load_json(Path(paths["results_dir"]) / "runs" / f"{name}.json")
            pred = {s: predict(model, arr) for s, arr in far.items()}
            hit = pred[str(cfg["eval"]["distance_scales"][0])] == y
            per_class = {c: float(hit[y == i].mean()) for i, c in enumerate(names)}
            erfs.append(effective_receptive_field(model, erf_x))
            runs.append({
                "model": model_name, "seed": seed, "top1": float(hit.mean()),
                "distance": {s: float((p == y).mean()) for s, p in pred.items()},
                "groups": {g: float(np.mean([per_class[c] for c in cs])) for g, cs in groups.items()},
                "per_class": per_class, "erf_area90": area_for_mass(erfs[-1]),
                **{k: info[k] for k in ("params_core", "macs_core", "theoretical_rf", "best_val_accuracy",
                                        "train_accuracy_at_best", "epoch_time_s")},
            })
            r = runs[-1]
            print(f"{name:<38} top1 {r['top1'] * 100:5.1f}%  vùng nhìn {r['erf_area90']:5.1f}% ảnh  "
                  + "  ".join(f"x{s}: {v * 100:.1f}" for s, v in r["distance"].items()), flush=True)
        maps[f"erf_{model_name}"] = np.mean(erfs, axis=0)

    result = {"dataset": dataset, "img_size": size, "n_test": len(y), "seeds": exp["seeds"], "models": exp["models"],
              "baseline": exp["baseline"], "class_names": names, "runs": runs}
    tag = f"{dataset}_{size}"
    utils.save_json(result, Path(paths["results_dir"]) / f"a_eval_{tag}.json")
    np.savez_compressed(Path(paths["results_dir"]) / f"a_erf_{tag}.npz", **maps)
    return result


def run(cfg: dict) -> None:
    for dataset in cfg["experiment"]["datasets"]:
        evaluate_dataset(dataset, cfg)
    set_policy(cfg)


def main() -> None:
    p = argparse.ArgumentParser(description="Đánh giá mục A trên tập test")
    utils.add_common_args(p)
    run(utils.config_from_args(p.parse_args()))


if __name__ == "__main__":
    main()
