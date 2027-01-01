"""Đánh giá và vẽ hình mục C, D trên tập TEST (chạy sau src.run_cd, cùng tham số).

    python -m src.evaluate_cd --data-dir /tmp/data

Đầu ra:
    results/c_summary.md, results/d_summary.md, results/cd_eval.json
    figures/c1_muc_pooling.png    Top-1 theo cỡ feature map cuối, và ba cách thu nhỏ ở mức được chọn
    figures/c2_nhom_lop.png       (ảnh vệ tinh) nhóm vật thể và nhóm bố cục theo mức pooling
    figures/d1_co_anh.png         Top-1 theo cỡ ảnh vào
    figures/d2_tung_lop_<bộ>.png  Top-1 từng lớp ở 32 / 64 / 128
    figures/d3_vi_du_<bộ>.png     cùng một ảnh ở ba cỡ kèm dự đoán
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, plot, utils
from .evaluate import load_float32, predict
from .evaluate_b import latency_ms
from .models import pool_name
from .run_cd import config_cd, parser, with_size

plt = plot.plt
METHODS = {"max": "MaxPooling", "avg": "AveragePooling", "stride": "Conv stride 2"}
DATA_COLORS = {"resisc45": "#1f77b4", "food101": "#d95f02", "synthetic": "#8a8a8a"}


def vn(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def measure(dataset: str, name: str, cfg: dict, test: tuple, names: list[str]) -> dict:
    """Trung bình qua các seed của một model ở một cỡ ảnh."""
    x, y = test
    size, paths, seeds = cfg["data"]["img_size"], cfg["paths"], cfg["experiment_cd"]["seeds"]
    top1, per_class, times, preds = [], [], [], None
    extra = {}
    for seed in seeds:
        run = utils.run_name(dataset, size, name, seed)
        tf.keras.backend.clear_session()
        model = load_float32(Path(paths["checkpoint_dir"]) / f"{run}.keras", name, cfg)
        info = utils.load_json(Path(paths["results_dir"]) / "runs" / f"{run}.json")
        pred = predict(model, x)
        top1.append(float((pred == y).mean()))
        per_class.append([float((pred[y == c] == c).mean()) for c in range(len(names))])
        times.append(info["epoch_time_s"])
        if preds is None:  # cấu trúc và thời gian suy luận đo một lần
            preds = pred
            gpu = bool(tf.config.list_physical_devices("GPU"))
            extra = {"params_core": info["params_core"], "macs_core": info["macs_core"],
                     "final_map": int(model.get_layer("head_pool").input.shape[1]),
                     "gpu_ms": latency_ms(model, "/GPU:0", size) if gpu else None,
                     "cpu_ms": latency_ms(model, "/CPU:0", size)}
        print(f"{run:<40} top1 {top1[-1] * 100:5.1f}%", flush=True)
    classes = np.mean(per_class, axis=0)
    groups = {} if dataset == "food101" else cfg["data"]["resisc45"]["groups"]
    return {"model": name, "img_size": size, "top1": float(np.mean(top1)), "std": plot.spread(np.array(top1)),
            "per_class": classes.tolist(),
            "groups": {g: float(classes[[names.index(c) for c in members]].mean()) for g, members in groups.items()},
            "epoch_time_s": float(np.mean(times)), "pred": preds.tolist(), **extra}


def evaluate_dataset(dataset: str, cfg: dict, parts: list[str]) -> dict:
    cd, res = cfg["experiment_cd"], Path(cfg["paths"]["results_dir"])
    out = {}
    if "d" in parts:
        out["d"], out["examples"] = {}, None
        for size in cd["sizes"]:
            sized = with_size(cfg, size)
            splits, names = data.load_arrays(dataset, sized)
            x, y = splits["test"]
            r = measure(dataset, "separable", sized, splits["test"], names)
            out["d"][size] = r
            shown = [c for c in cd["examples"].get(dataset, []) if c in names] or names[:4]
            idx = [int(np.flatnonzero(y == names.index(c))[0]) for c in shown]
            if out["examples"] is None:
                out["examples"] = {"true": shown, "images": {}, "pred": {}}
            out["examples"]["images"][size] = x[idx]
            out["examples"]["pred"][size] = [names[r["pred"][i]] for i in idx]
            out["class_names"] = names
    if "c" in parts:
        plan = utils.load_json(res / f"c_plan_{dataset}_{cfg['data']['img_size']}.json")
        splits, names = data.load_arrays(dataset, cfg)
        cache = {}

        def get(name: str) -> dict:
            if name not in cache:
                cache[name] = measure(dataset, name, cfg, splits["test"], names)
            return cache[name]

        out["c"] = {"level": plan["level"],
                    "levels": {int(lv): get(pool_name("max", lv, cfg)) for lv in cd["levels"]},
                    "methods": {m: get(name) for m, name in plan["methods"].items()}}
        out["class_names"] = names
    return out


# --------------------------------------------------------------------------- hình
def plot_c(results: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ds, r in results.items():
        levels = sorted(r["c"]["levels"], reverse=True)
        axes[0].errorbar(range(len(levels)), [r["c"]["levels"][v]["top1"] * 100 for v in levels],
                         yerr=[r["c"]["levels"][v]["std"] * 100 for v in levels], marker="o", capsize=3,
                         color=DATA_COLORS[ds], label=plot.DATASETS[ds])
        axes[0].set_xticks(range(len(levels)), [f"{v}x{v}" for v in levels])
    width = 0.8 / len(results)
    for k, (ds, r) in enumerate(results.items()):
        pos = np.arange(len(METHODS)) + (k - (len(results) - 1) / 2) * width
        vals = [r["c"]["methods"][m]["top1"] * 100 for m in METHODS]
        bars = axes[1].bar(pos, vals, width, color=DATA_COLORS[ds],
                           label=f"{plot.DATASETS[ds]} (ở {r['c']['level']}x{r['c']['level']})")
        axes[1].bar_label(bars, fmt="%.1f", fontsize=8)
    axes[1].set_xticks(range(len(METHODS)), list(METHODS.values()))
    axes[0].set_xlabel("cỡ feature map cuối (càng sang phải càng thu nhỏ nhiều)")
    axes[0].set_ylabel("Top-1 test (%)")
    axes[0].set_title("Thu nhỏ tới đâu (MaxPooling)")
    axes[1].set_title("Cách thu nhỏ")
    for ax in axes:
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    plot.save(fig, out)


def plot_c_groups(r: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    levels = sorted(r["c"]["levels"], reverse=True)
    for group, color in (("vat_the", "#d62728"), ("bo_cuc", "#2ca02c")):
        ax.plot(range(len(levels)), [r["c"]["levels"][v]["groups"][group] * 100 for v in levels], marker="o",
                color=color, label=plot.GROUPS[group])
    ax.set_xticks(range(len(levels)), [f"{v}x{v}" for v in levels])
    ax.set_xlabel("cỡ feature map cuối")
    ax.set_ylabel("Top-1 test (%)")
    ax.set_title("Ảnh vệ tinh: hai nhóm lớp")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    plot.save(fig, out)


def plot_d(results: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for ds, r in results.items():
        sizes = sorted(r["d"])
        ax.errorbar(range(len(sizes)), [r["d"][s]["top1"] * 100 for s in sizes],
                    yerr=[r["d"][s]["std"] * 100 for s in sizes], marker="o", capsize=3, color=DATA_COLORS[ds],
                    label=plot.DATASETS[ds])
        ax.set_xticks(range(len(sizes)), [f"{s}x{s}" for s in sizes])
    ax.set_xlabel("cỡ ảnh đưa vào")
    ax.set_ylabel("Top-1 test (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    plot.save(fig, out)


def plot_classes(ds: str, r: dict, out: Path) -> None:
    sizes, names = sorted(r["d"]), r["class_names"]
    acc = np.array([r["d"][s]["per_class"] for s in sizes]) * 100
    order = np.argsort(acc[-1] - acc[0])  # lớp chịu được ảnh nhỏ nằm trên cùng
    fig, ax = plt.subplots(figsize=(3 + 1.3 * len(sizes), 0.34 * len(names) + 1.4))
    ax.imshow(acc[:, order].T, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    for i, c in enumerate(order):
        for j in range(len(sizes)):
            ax.text(j, i, f"{acc[j, c]:.0f}", ha="center", va="center", fontsize=8,
                    color="black" if acc[j, c] > 60 else "white")
    ax.set_xticks(range(len(sizes)), [f"{s}x{s}" for s in sizes])
    ax.set_yticks(range(len(names)), [names[c] for c in order], fontsize=8)
    ax.set_title(f"{plot.DATASETS[ds]}\nTop-1 từng lớp (%), trên: ít mất nhất khi ảnh nhỏ", fontsize=10)
    fig.tight_layout()
    plot.save(fig, out)


def plot_examples(ds: str, r: dict, out: Path) -> None:
    ex, sizes = r["examples"], sorted(r["d"])
    n = len(ex["true"])
    fig, axes = plt.subplots(n, len(sizes), figsize=(2.8 * len(sizes), 3 * n), squeeze=False)
    for i, true in enumerate(ex["true"]):
        for j, s in enumerate(sizes):
            pred = ex["pred"][s][i]
            axes[i, j].imshow(ex["images"][s][i], interpolation="nearest")
            axes[i, j].set_title(f"{s}x{s} → {pred}", fontsize=9, color="green" if pred == true else "red")
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(f"đúng: {true}", fontsize=9)
    fig.suptitle(f"{plot.DATASETS[ds]}: xanh = đoán đúng, đỏ = đoán sai", fontsize=11)
    fig.tight_layout()
    plot.save(fig, out)


# --------------------------------------------------------------------------- bảng
def row(label: str, r: dict) -> str:
    groups = " | ".join(vn(r["groups"][g] * 100) if g in r["groups"] else "—" for g in ("vat_the", "bo_cuc"))
    gpu = "—" if r["gpu_ms"] is None else vn(r["gpu_ms"])
    return (f"| {label} | {vn(r['top1'] * 100)} ± {vn(r['std'] * 100)} | {groups} | {vn(r['macs_core'] / 1e6)} "
            f"| {gpu} | {vn(r['cpu_ms'])} | {vn(r['epoch_time_s'])} |")


HEAD = ["| {} | Top-1 (%) | Nhóm vật thể | Nhóm bố cục | MAC lõi (triệu) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |",
        "|---|---|---|---|---|---|---|---|"]


def summary_c(results: dict, n_seeds: int) -> str:
    lines = ["# Mục C — mức pooling (tập test)", "", f"{n_seeds} seed. Mức được chọn theo val, không theo test.", ""]
    for ds, r in results.items():
        c = r["c"]
        lines += [f"## {plot.DATASETS[ds]}", "", HEAD[0].format("Feature map cuối (MaxPooling)"), HEAD[1]]
        lines += [row(f"{v}x{v}", c["levels"][v]) for v in sorted(c["levels"], reverse=True)]
        lines += ["", HEAD[0].format(f"Cách thu nhỏ, ở {c['level']}x{c['level']}"), HEAD[1]]
        lines += [row(METHODS[m], c["methods"][m]) for m in METHODS]
        lines.append("")
    return "\n".join(lines)


def summary_d(results: dict, n_seeds: int) -> str:
    lines = ["# Mục D — cỡ ảnh vào (tập test)", "", f"{n_seeds} seed, model `separable`.", ""]
    for ds, r in results.items():
        sizes = sorted(r["d"])
        lines += [f"## {plot.DATASETS[ds]}", "", HEAD[0].format("Cỡ ảnh"), HEAD[1]]
        lines += [row(f"{s}x{s}", r["d"][s]) for s in sizes]
        lines += ["", "| Lớp | " + " | ".join(f"{s}" for s in sizes) + " |", "|---" * (len(sizes) + 1) + "|"]
        lines += [f"| {c} | " + " | ".join(vn(r["d"][s]["per_class"][i] * 100) for s in sizes) + " |"
                  for i, c in enumerate(r["class_names"])]
        lines.append("")
    return "\n".join(lines)


def run(cfg: dict, parts: list[str]) -> None:
    res, fig = Path(cfg["paths"]["results_dir"]), Path(cfg["paths"]["figures_dir"])
    results = {ds: evaluate_dataset(ds, cfg, parts) for ds in cfg["experiment"]["datasets"]}
    n_seeds = len(cfg["experiment_cd"]["seeds"])
    if "c" in parts:
        plot_c(results, fig / "c1_muc_pooling.png")
        if "resisc45" in results:
            plot_c_groups(results["resisc45"], fig / "c2_nhom_lop.png")
        (res / "c_summary.md").write_text(summary_c(results, n_seeds), encoding="utf-8")
    if "d" in parts:
        plot_d(results, fig / "d1_co_anh.png")
        for ds, r in results.items():
            plot_classes(ds, r, fig / f"d2_tung_lop_{ds}.png")
            plot_examples(ds, r, fig / f"d3_vi_du_{ds}.png")
        (res / "d_summary.md").write_text(summary_d(results, n_seeds), encoding="utf-8")
    numbers = {ds: {k: r[k] for k in ("c", "d", "class_names") if k in r} for ds, r in results.items()}
    utils.save_json(numbers, res / "cd_eval.json")
    print("Đã ghi kết quả vào", res)


def main() -> None:
    args = parser("Đánh giá mục C, D").parse_args()
    run(config_cd(args), args.parts)


if __name__ == "__main__":
    main()
