"""Đánh giá và vẽ hình mục B: grouped + depthwise (chạy sau src.train).

    python -m src.evaluate_b --data-dir /tmp/data

Với mỗi model: Top-1 test, tham số, MAC, thời gian suy luận 1 ảnh trên GPU và CPU, và bảng
"kênh vào nào ảnh hưởng tới kênh ra nào" sau 2 khối đầu (đo bằng gradient trên model đã train).

Đầu ra:
    results/b_eval_<bộ>_<cỡ>.json, results/b_influence_<bộ>_<cỡ>.npz, results/b_summary.md
    figures/b1_so_do_nhom.png           sơ đồ màu: các nhóm có trộn được với nhau không
    figures/b2_anh_huong_kenh_<bộ>.png  bảng ảnh hưởng kênh vào -> kênh ra đo trên model thật
    figures/b3_danh_doi_<bộ>.png        tham số / MAC đổi lấy độ chính xác
    figures/b4_duong_val_<bộ>.png       đường val theo epoch
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, plot, utils
from .evaluate import load_float32, predict
from .train import set_policy

plt = plot.plt
LABELS = {"conv2d": "Conv2D thường", "separable": "Depthwise + 1x1", "separable_small": "Depthwise + 1x1\nthu nhỏ", "dw_group": "1x1 chia 4 nhóm\nkhông xáo",
          "dw_group_shuffle": "1x1 chia 4 nhóm\ncó xáo", "dw_dilated_group_shuffle": "Giãn + chia nhóm\n+ xáo",
          "grouped": "Chỉ Grouped", "depthwise": "Chỉ Depthwise"}
COLORS = {"conv2d": "#000000", "separable": "#8a8a8a", "separable_small": "#8c564b", "dw_group": "#d62728", "dw_group_shuffle": "#2ca02c",
          "dw_dilated_group_shuffle": "#1f77b4", "grouped": "#9467bd", "depthwise": "#ff7f0e"}
plot.LABELS.update(LABELS)  # để plot_history dùng được tên model mục B


def influence(model: tf.keras.Model, x: np.ndarray) -> np.ndarray:
    """Ma trận [kênh sau Stem, kênh sau khối 2]: |gradient| trung bình, mỗi cột chuẩn hoá về max = 1.

    Lấy đầu ra trước ReLU cuối của khối 2 để kênh ra không bị ReLU tắt mất.
    """
    names = [layer.name for layer in model.layers]
    last = model.get_layer("block2_pw_bn" if "block2_pw_bn" in names else "block2_bn")
    stem_out = model.get_layer("stem_relu").output
    stem = tf.keras.Model(model.inputs, stem_out)
    body = tf.keras.Model(stem_out, last.output)
    features = stem(tf.constant(x, tf.float32), training=False)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(features)
        y = body(features, training=False)
        targets = [tf.reduce_sum(tf.abs(y[..., c])) for c in range(y.shape[-1])]
    matrix = np.stack([tf.reduce_sum(tf.abs(tape.gradient(t, features)), axis=(0, 1, 2)).numpy() for t in targets], 1)
    return matrix / np.maximum(matrix.max(axis=0, keepdims=True), 1e-12)


def latency_ms(model: tf.keras.Model, device: str, size: int, runs: int = 100) -> float:
    """Thời gian suy luận 1 ảnh (trung vị, ms)."""
    with tf.device(device):
        # Trọng số của model đang nằm trên GPU, CPU không đọc được -> dựng bản sao trên đúng thiết bị cần đo
        copy = tf.keras.models.clone_model(model)
        copy.set_weights(model.get_weights())
        infer = tf.function(lambda t: copy(t, training=False))
        x = tf.zeros((1, size, size, 3))
        for _ in range(10):  # làm nóng
            infer(x).numpy()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            infer(x).numpy()
            times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)


def evaluate_dataset(dataset: str, cfg: dict) -> dict:
    exp, size, paths = cfg["experiment"], cfg["data"]["img_size"], cfg["paths"]
    splits, _ = data.load_arrays(dataset, cfg)
    x, y = splits["test"]
    sample = x[np.linspace(0, len(x) - 1, min(len(x), 32), dtype=int)]
    gpu = bool(tf.config.list_physical_devices("GPU"))
    runs, maps = [], {}
    for name in exp["models"]:
        for seed in exp["seeds"]:
            run = utils.run_name(dataset, size, name, seed)
            tf.keras.backend.clear_session()
            model = load_float32(Path(paths["checkpoint_dir"]) / f"{run}.keras", name, cfg)
            info = utils.load_json(Path(paths["results_dir"]) / "runs" / f"{run}.json")
            r = {"model": name, "seed": seed, "top1": float((predict(model, x) == y).mean()),
                 **{k: info[k] for k in ("params_core", "macs_core", "epoch_time_s")}}
            if seed == exp["seeds"][0]:  # cấu trúc giống nhau giữa các seed, đo một lần
                maps[name] = influence(model, sample)
                r["connected_pct"] = float((maps[name] > 1e-6).mean() * 100)
                r["gpu_ms"] = latency_ms(model, "/GPU:0", size) if gpu else None
                r["cpu_ms"] = latency_ms(model, "/CPU:0", size)
            runs.append(r)
            print(f"{run:<40} top1 {r['top1'] * 100:5.1f}%", flush=True)
    result = {"dataset": dataset, "img_size": size, "n_test": len(y), "seeds": exp["seeds"],
              "models": exp["models"], "runs": runs}
    tag = f"{dataset}_{size}"
    utils.save_json(result, Path(paths["results_dir"]) / f"b_eval_{tag}.json")
    np.savez_compressed(Path(paths["results_dir"]) / f"b_influence_{tag}.npz", **maps)
    return result


def plot_diagram(out: Path) -> None:
    """Sơ đồ màu 16 kênh, 4 nhóm: hai lớp 1x1 chia nhóm liên tiếp, không xáo và có xáo."""
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.2))
    for ax, shuffle in zip(axes, (False, True)):
        # kênh i sau lớp 1 thuộc nhóm i // 4; xáo kênh đưa nó tới vị trí mới trước lớp 2
        dest = [(i % 4) * 4 + i // 4 if shuffle else i for i in range(16)]
        for i in range(16):
            ax.add_patch(plt.Circle((i, 2), 0.32, color=colors[i // 4]))
            ax.plot([i, dest[i]], [1.68, 0.92], color=colors[i // 4], lw=2)
            ax.add_patch(plt.Circle((dest[i], 0.6), 0.32, color=colors[i // 4]))
        for g in range(4):
            inside = sorted({i // 4 for i in range(16) if dest[i] // 4 == g})
            ax.add_patch(plt.Rectangle((4 * g - 0.45, -0.75), 3.9, 0.7, fill=False, lw=1.5))
            for k, c in enumerate(inside):
                ax.add_patch(plt.Rectangle((4 * g - 0.4 + k * 3.8 / len(inside), -0.7), 3.8 / len(inside), 0.6,
                                           color=colors[c]))
        ax.text(7.5, 2.55, "Đầu ra lớp 1 (mỗi màu một nhóm)", ha="center", fontsize=10)
        ax.text(7.5, -1.1, "Mỗi nhóm ở lớp 2 nhìn thấy những màu nào", ha="center", fontsize=10)
        ax.set_title("Có xáo kênh: các nhóm trộn với nhau" if shuffle else "Không xáo: nhóm nào ở yên nhóm đó",
                     fontweight="bold")
        ax.set_xlim(-0.8, 15.8)
        ax.set_ylim(-1.4, 2.8)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    plot.save(fig, out)


def plot_influence(ev: dict, maps, out: Path) -> None:
    models = ev["models"]
    cols = min(3, len(models))
    rows = int(np.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, m in zip(axes.flat, models):
        r = next(r for r in ev["runs"] if r["model"] == m and "connected_pct" in r)
        ax.axis("on")
        ax.imshow(maps[m] ** 0.4, cmap="viridis", aspect="auto", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{LABELS[m].replace(chr(10), ' ')}\n{r['connected_pct']:.0f}% cặp kênh có liên hệ", fontsize=10)
        ax.set_xlabel("kênh ra (sau 2 khối)")
        ax.set_ylabel("kênh vào (sau Stem)")
    fig.suptitle("Ô sáng = kênh vào có ảnh hưởng tới kênh ra", fontsize=13)
    fig.tight_layout()
    plot.save(fig, out)


def mean_std(ev: dict, model: str, key: str) -> tuple[float, float]:
    v = plot.values(ev, model, lambda r: r[key])
    return float(v.mean()), plot.spread(v)


def plot_tradeoff(ev: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, key, label in zip(axes, ("params_core", "macs_core"), ("Tham số khối lõi", "Phép nhân-cộng khối lõi (MAC)")):
        for m in ev["models"]:
            r = next(r for r in ev["runs"] if r["model"] == m)
            top, std = mean_std(ev, m, "top1")
            ax.errorbar(r[key], top * 100, yerr=std * 100, fmt="o", ms=9, capsize=3, color=COLORS[m],
                        label=LABELS[m].replace("\n", " "))
        ax.set_xscale("log")
        ax.set_xlabel(label + " — thang log, càng trái càng nhẹ")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Top-1 test (%) — càng cao càng tốt")
    axes[1].legend(fontsize=8)
    fig.suptitle(plot.title(ev))
    fig.tight_layout()
    plot.save(fig, out)


def summary(evals: list[dict]) -> str:
    def vn(x: float) -> str:
        return f"{x:.1f}".replace(".", ",")

    lines = ["# Mục B — tổng hợp trên tập test", ""]
    for ev in evals:
        lines += [f"## {plot.title(ev)} ({ev['n_test']} ảnh test, {len(ev['seeds'])} seed)", "",
                  "| Model | Top-1 (%) | Tham số lõi | MAC lõi (triệu) | Cặp kênh có liên hệ (%) | GPU (ms/ảnh) "
                  "| CPU (ms/ảnh) | s/epoch |", "|---|---|---|---|---|---|---|---|"]
        for m in ev["models"]:
            r = next(r for r in ev["runs"] if r["model"] == m and "connected_pct" in r)
            top, std = mean_std(ev, m, "top1")
            lines.append(f"| `{m}` | {vn(top * 100)} ± {vn(std * 100)} | {format(r['params_core'], ',').replace(',', '.')} "
                         f"| {vn(r['macs_core'] / 1e6)} | {vn(r['connected_pct'])} "
                         f"| {'—' if r['gpu_ms'] is None else vn(r['gpu_ms'])} | {vn(r['cpu_ms'])} "
                         f"| {vn(mean_std(ev, m, 'epoch_time_s')[0])} |")
        lines.append("")
    lines += ["Ít seed thì chênh lệch nhỏ (1–2 điểm) chưa đủ để kết luận.", ""]
    return "\n".join(lines)


def run(cfg: dict) -> None:
    res, fig = Path(cfg["paths"]["results_dir"]), Path(cfg["paths"]["figures_dir"])
    evals = [evaluate_dataset(d, cfg) for d in cfg["experiment"]["datasets"]]
    plot_diagram(fig / "b1_so_do_nhom.png")
    for ev in evals:
        tag = f"{ev['dataset']}_{ev['img_size']}"
        with np.load(res / f"b_influence_{tag}.npz") as maps:
            plot_influence(ev, maps, fig / f"b2_anh_huong_kenh_{tag}.png")
        plot_tradeoff(ev, fig / f"b3_danh_doi_{tag}.png")
        plot.plot_history(ev, res / "runs", fig / f"b4_duong_val_{tag}.png")
    (res / "b_summary.md").write_text(summary(evals), encoding="utf-8")
    print("Đã ghi", res / "b_summary.md")
    set_policy(cfg)


def main() -> None:
    p = argparse.ArgumentParser(description="Đánh giá mục B")
    utils.add_common_args(p)
    args = p.parse_args()
    cfg = utils.config_from_args(args)
    if not args.models:
        cfg["experiment"]["models"] = cfg["experiment_b"]["models"]
    run(cfg)


if __name__ == "__main__":
    main()
