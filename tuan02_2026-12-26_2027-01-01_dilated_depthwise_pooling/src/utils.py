"""Tiện ích chung: config, tên lần chạy, JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_config(path: str | Path) -> dict:
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_name(dataset: str, img_size: int, model: str, seed: int) -> str:
    """Ví dụ resisc45_128_dw_dilated2_s42 — dùng cho mọi file đầu ra của một lần train."""
    return f"{dataset}_{img_size}_{model}_s{seed}"


def save_json(obj: dict | list, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")  # ghi xong mới đổi tên, bị ngắt giữa chừng không hỏng file cũ
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def add_common_args(p: argparse.ArgumentParser) -> None:
    """Các tham số ghi đè config, dùng chung cho train và evaluate."""
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--datasets", nargs="+", default=None, help="Mặc định: experiment.datasets")
    p.add_argument("--models", nargs="+", default=None, help="Mặc định: experiment.models")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="Mặc định: experiment.seeds")
    p.add_argument("--img-size", type=int, default=None, help="Mặc định: data.img_size")
    p.add_argument("--data-dir", default=None)


def config_from_args(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    for key in ("datasets", "models", "seeds"):
        if getattr(args, key):
            cfg["experiment"][key] = getattr(args, key)
    if args.img_size:
        cfg["data"]["img_size"] = args.img_size
    if args.data_dir:
        cfg["paths"]["data_dir"] = args.data_dir
    return cfg
