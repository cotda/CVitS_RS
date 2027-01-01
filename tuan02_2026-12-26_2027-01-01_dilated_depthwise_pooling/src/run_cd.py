"""Train mục C (mức pooling) và D (cỡ ảnh vào 32 / 64 / 128).

    python -m src.run_cd --data-dir /tmp/data                       # cả hai bộ dữ liệu, cả C và D
    python -m src.run_cd --data-dir /tmp/data --datasets resisc45 --parts d

Mỗi lần train dùng `train_one` của src.train: lần đã có kết quả thì bỏ qua, lần đang dở thì train tiếp.
Mục C chạy hai bước: MaxPooling ở mọi mức, rồi AveragePooling và stride 2 ở mức có val cao nhất.
Tập test KHÔNG dùng ở đây.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from . import data, utils
from .models import pool_name
from .train import set_policy, train_one


def with_size(cfg: dict, size: int) -> dict:
    out = copy.deepcopy(cfg)
    out["data"]["img_size"] = size
    return out


def run_d(dataset: str, cfg: dict) -> None:
    cd = cfg["experiment_cd"]
    for size in cd["sizes"]:
        sized = with_size(cfg, size)
        splits, _ = data.load_arrays(dataset, sized)
        for seed in cd["seeds"]:
            train_one(dataset, splits, "separable", seed, sized)


def run_c(dataset: str, cfg: dict) -> None:
    cd = cfg["experiment_cd"]
    splits, _ = data.load_arrays(dataset, cfg)
    val = {}
    for level in cd["levels"]:
        name = pool_name("max", level, cfg)
        val[level] = float(np.mean([train_one(dataset, splits, name, s, cfg)["best_val_accuracy"] for s in cd["seeds"]]))
    level = max(val, key=val.get)
    print(f"[{dataset}] val theo mức: " + ", ".join(f"{k}: {v:.4f}" for k, v in val.items()) + f" -> chọn {level}")
    models = {m: pool_name(m, level, cfg) for m in cd["methods"]}
    for method, name in models.items():
        for seed in cd["seeds"]:
            train_one(dataset, splits, name, seed, cfg)
    utils.save_json({"level": level, "val": val, "methods": models},
                    Path(cfg["paths"]["results_dir"]) / f"c_plan_{dataset}_{cfg['data']['img_size']}.json")


def run(cfg: dict, parts: list[str]) -> None:
    set_policy(cfg)
    for dataset in cfg["experiment"]["datasets"]:  # xong trọn một bộ rồi mới sang bộ sau
        if "d" in parts:
            run_d(dataset, cfg)
        if "c" in parts:
            run_c(dataset, cfg)


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    utils.add_common_args(p)
    p.add_argument("--parts", nargs="+", choices=["c", "d"], default=["c", "d"])
    return p


def config_cd(args: argparse.Namespace) -> dict:
    cfg = utils.config_from_args(args)
    if args.seeds:
        cfg["experiment_cd"]["seeds"] = args.seeds
    return cfg


def main() -> None:
    args = parser("Train mục C, D").parse_args()
    run(config_cd(args), args.parts)


if __name__ == "__main__":
    main()
