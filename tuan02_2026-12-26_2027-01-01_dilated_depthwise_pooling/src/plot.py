"""Vẽ hình và bảng mục A từ results/a_eval_*.json và a_erf_*.npz (không cần TensorFlow, không cần dữ liệu).

    python -m src.plot

Đầu ra:
    figures/a1_vung_nhin_<bộ>.png    vùng nhìn trên ảnh thật (sáng = model nhìn thấy)
    figures/a2_van_luoi_<bộ>.png     phóng to vùng nhìn để xem vân lưới
    figures/a3_tam_xa_<bộ>.png       Top-1 khi nội dung ảnh nhỏ dần
    figures/a4_nhom_lop_<bộ>.png     Top-1 theo nhóm lớp (chỉ RESISC45)
    figures/a5_do_chinh_xac.png      Top-1 các model trên mọi bộ dữ liệu
    figures/a6_duong_val_<bộ>.png    độ chính xác val theo epoch (kiểm tra train có ổn định không)
    results/a_summary.md             bảng trung bình ± độ lệch chuẩn và chênh lệch so với mốc
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import utils

LABELS = {"separable": "Depthwise\n(không giãn)", "dw_dilated2": "Depthwise\ndilation 2",
          "dw_dilated_mix": "Depthwise\ndilation 1-2-3", "conv2d": "Conv2D\n(không giãn)", "dilated": "Conv2D\ndilation 2"}
COLORS = {"separable": "#8a8a8a", "dw_dilated2": "#1f77b4", "dw_dilated_mix": "#d95f02",
          "conv2d": "#bdbdbd", "dilated": "#7b9fc4"}
DATASETS = {"resisc45": "Ảnh vệ tinh (RESISC45)", "food101": "Ảnh món ăn (Food-101)", "synthetic": "Ảnh ngẫu nhiên"}
GROUPS = {"vat_the": "Nhận ra nhờ vật thể", "bo_cuc": "Nhận ra nhờ bố cục rộng"}


def values(ev: dict, model: str, get) -> np.ndarray:
    """Giá trị của một model qua các seed, theo đúng thứ tự ev["seeds"]."""
    by_seed = {r["seed"]: get(r) for r in ev["runs"] if r["model"] == model}
    return np.array([by_seed[s] for s in ev["seeds"]], dtype=float)


def spread(v: np.ndarray) -> float:
    return float(v.std(ddof=1)) if len(v) > 1 else 0.0


def one_line(model: str) -> str:
    return LABELS[model].replace("\n", " ")


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Đã vẽ", path)


def title(ev: dict) -> str:
    return f"{DATASETS[ev['dataset']]}, {ev['img_size']}x{ev['img_size']}"


def plot_field_of_view(ev: dict, maps, out: Path) -> None:
    """Mỗi hàng một ảnh, mỗi cột một model; pixel càng ảnh hưởng tới model càng sáng."""
    models, images = ev["models"], maps["examples"]
    fig, axes = plt.subplots(len(images), len(models) + 1, figsize=(2.5 * (len(models) + 1), 2.6 * len(images)),
                             squeeze=False)
    for i, img in enumerate(images):
        axes[i, 0].imshow(img)
        axes[i, 0].set_ylabel(str(maps["example_names"][i]), fontsize=10)
        for j, m in enumerate(models, start=1):
            light = np.clip(maps[f"erf_{m}"], 0, 1) ** 0.35  # nén thang để thấy cả vùng ảnh hưởng yếu
            axes[i, j].imshow((img * (0.12 + 0.88 * light[..., None])).astype(np.uint8))
    axes[0, 0].set_title("Ảnh gốc", fontsize=10)
    for j, m in enumerate(models, start=1):
        r = next(r for r in ev["runs"] if r["model"] == m)
        area = values(ev, m, lambda r: r["erf_area90"]).mean()
        axes[0, j].set_title(LABELS[m], fontsize=10, fontweight="bold")
        axes[-1, j].set_xlabel(f"nhìn {area:.0f}% ảnh\n{r['params_core']:,} tham số".replace(",", "."), fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Vùng sáng = phần ảnh mà điểm giữa của model nhìn thấy", fontsize=13, y=1.0)
    fig.tight_layout()
    save(fig, out)


def plot_gridding(ev: dict, maps, out: Path) -> None:
    models = [m for m in ev["models"] if m in ("separable", "dw_dilated2", "dw_dilated_mix")] or ev["models"]
    size = ev["img_size"]
    window = min(size, 112)
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 5), squeeze=False)
    # Ô feature map được chọn nằm hơi lệch phải-dưới so với tâm ảnh -> dời khung cắt theo
    a = min(size - window, (size - window) // 2 + 4)
    for ax, m in zip(axes[0], models):
        ax.imshow(maps[f"erf_{m}"][a:a + window, a:a + window] ** 0.35, cmap="inferno", vmin=0, vmax=1)
        ax.set_title(LABELS[m], fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.suptitle(f"Vùng nhìn phóng to ({window}x{window} px): sọc tối = pixel ít ảnh hưởng hơn pixel bên cạnh", fontsize=12)
    fig.tight_layout()
    save(fig, out)


def plot_distance(ev: dict, maps, out: Path) -> None:
    scales = list(ev["runs"][0]["distance"])
    fig = plt.figure(figsize=(11, 4.8))
    grid = fig.add_gridspec(len(scales), 2, width_ratios=[1, 5], wspace=0.12, hspace=0.25)
    for i, s in enumerate(scales):
        ax = fig.add_subplot(grid[i, 0])
        ax.imshow(maps[f"far_{s}"])
        ax.set_ylabel(f"{float(s) * 100:.0f}%", rotation=0, ha="right", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(grid[:, 1])
    pos = np.arange(len(scales))
    for m in ev["models"]:
        v = np.stack([values(ev, m, lambda r, s=s: r["distance"][s]) for s in scales]) * 100
        ax.errorbar(pos, v.mean(1), yerr=[spread(row) for row in v], marker="o", capsize=3, color=COLORS[m],
                    ls="--" if m in ("conv2d", "dilated") else "-", lw=2, label=one_line(m))
    ax.axhline(100 / len(ev["class_names"]), color="k", lw=0.8, ls=":", label="đoán bừa")
    ax.set_xticks(pos, [f"{float(s) * 100:.0f}%" for s in scales])
    ax.set_xlabel("Kích thước nội dung so với ảnh gốc (sang phải = xa hơn)")
    ax.set_ylabel("Top-1 test (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title(f"Thử tầm xa — {title(ev)}")
    save(fig, out)


def plot_groups(ev: dict, out: Path) -> None:
    groups = list(ev["runs"][0]["groups"])
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4.2), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        bars(ax, ev, lambda r: r["groups"][g])
        ax.set_title(GROUPS.get(g, g))
    axes[0, 0].set_ylabel("Top-1 trung bình các lớp (%)")
    fig.suptitle(title(ev))
    fig.tight_layout()
    save(fig, out)


def bars(ax, ev: dict, get) -> None:
    for i, m in enumerate(ev["models"]):
        v = values(ev, m, get) * 100
        ax.bar(i, v.mean(), color=COLORS[m], width=0.7)
        ax.scatter([i] * len(v), v, color="k", s=12, zorder=3)  # mỗi chấm một seed
        ax.text(i, v.max() + 1.2, f"{v.mean():.1f}", ha="center", fontsize=10)
    ax.set_xticks(range(len(ev["models"])), [LABELS[m] for m in ev["models"]], fontsize=8)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)


def plot_accuracy(evals: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, len(evals), figsize=(6 * len(evals), 4.4), sharey=True, squeeze=False)
    for ax, ev in zip(axes[0], evals):
        bars(ax, ev, lambda r: r["top1"])
        ax.set_title(title(ev))
    axes[0, 0].set_ylabel("Top-1 test (%), mỗi chấm một seed")
    fig.tight_layout()
    save(fig, out)


def plot_history(ev: dict, runs_dir: Path, out: Path) -> None:
    """Đường val theo epoch của từng lần train. Cuối đường mà còn nhảy mạnh thì chưa nên tin chênh lệch nhỏ."""
    fig, axes = plt.subplots(1, len(ev["models"]), figsize=(3.2 * len(ev["models"]), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], ev["models"]):
        for seed in ev["seeds"]:
            run_file = runs_dir / f"{utils.run_name(ev['dataset'], ev['img_size'], m, seed)}.json"
            val = np.array(utils.load_json(run_file)["history"]["val_accuracy"]) * 100
            ax.plot(np.arange(1, len(val) + 1), val, lw=1.3, label=f"seed {seed}")
        ax.set_title(one_line(m), fontsize=9)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Top-1 val (%)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title(ev))
    fig.tight_layout()
    save(fig, out)


def summary(evals: list[dict]) -> str:
    """Bảng Markdown. Chênh lệch được tính theo cặp cùng seed."""
    def vn(x: float, sign: bool = False) -> str:
        return f"{x:{'+' if sign else ''}.1f}".replace(".", ",")

    lines = ["# Mục A — tổng hợp trên tập test", ""]
    for ev in evals:
        far = list(ev["runs"][0]["distance"])[-1]
        lines += [f"## {title(ev)} ({ev['n_test']} ảnh test, {len(ev['seeds'])} seed)", "",
                  f"| Model | Top-1 (%) | So với `{ev['baseline']}` (điểm) | Số seed tốt hơn mốc | Vùng nhìn đo được (% ảnh) "
                  f"| Vùng nhìn tối đa (px) | Tham số lõi | Top-1 khi thu còn {float(far) * 100:.0f}% | s/epoch |",
                  "|---|---|---|---|---|---|---|---|---|"]
        has_base = ev["baseline"] in ev["models"]
        base = values(ev, ev["baseline"], lambda r: r["top1"]) * 100 if has_base else None
        for m in ev["models"]:
            v = values(ev, m, lambda r: r["top1"]) * 100
            r = next(r for r in ev["runs"] if r["model"] == m)
            diff = wins = "—"
            if has_base and m != ev["baseline"]:
                d = v - base
                diff, wins = f"{vn(d.mean(), True)} ± {vn(spread(d))}", f"{int((d > 0).sum())}/{len(d)}"
            lines.append(f"| `{m}` | {vn(v.mean())} ± {vn(spread(v))} | {diff} | {wins} "
                         f"| {vn(values(ev, m, lambda r: r['erf_area90']).mean())} | {r['theoretical_rf']} "
                         f"| {format(r['params_core'], ',').replace(',', '.')} "
                         f"| {vn(values(ev, m, lambda r: r['distance'][far]).mean() * 100)} "
                         f"| {vn(values(ev, m, lambda r: r['epoch_time_s']).mean())} |")
        lines.append("")
    lines += ["Số sau dấu ± là độ lệch chuẩn giữa các seed. Ít seed nên chênh lệch nhỏ hơn hoặc xấp xỉ số này "
              "thì chưa đủ cơ sở để kết luận.", ""]
    return "\n".join(lines)


def run(cfg: dict) -> None:
    res, fig = Path(cfg["paths"]["results_dir"]), Path(cfg["paths"]["figures_dir"])
    files = sorted(res.glob("a_eval_*.json"), key=lambda p: ("food" in p.name, p.name))  # vệ tinh trước
    if not files:
        raise SystemExit(f"Chưa có {res}/a_eval_*.json — chạy src.evaluate trước")
    evals = [utils.load_json(f) for f in files]
    for ev in evals:
        tag = f"{ev['dataset']}_{ev['img_size']}"
        with np.load(res / f"a_erf_{tag}.npz") as maps:
            plot_field_of_view(ev, maps, fig / f"a1_vung_nhin_{tag}.png")
            plot_gridding(ev, maps, fig / f"a2_van_luoi_{tag}.png")
            plot_distance(ev, maps, fig / f"a3_tam_xa_{tag}.png")
        if ev["runs"][0]["groups"]:
            plot_groups(ev, fig / f"a4_nhom_lop_{tag}.png")
        plot_history(ev, res / "runs", fig / f"a6_duong_val_{tag}.png")
    plot_accuracy(evals, fig / "a5_do_chinh_xac.png")
    (res / "a_summary.md").write_text(summary(evals), encoding="utf-8")
    print("Đã ghi", res / "a_summary.md")


def main() -> None:
    p = argparse.ArgumentParser(description="Vẽ hình mục A")
    p.add_argument("--config", default="configs/config.yaml")
    run(utils.load_config(p.parse_args().config))


if __name__ == "__main__":
    main()
