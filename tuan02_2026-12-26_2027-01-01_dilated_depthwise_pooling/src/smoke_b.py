"""Chạy thử train -> đánh giá -> vẽ của mục B bằng ảnh NGẪU NHIÊN, 1 epoch. Số in ra không có ý nghĩa."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from . import evaluate_b, train, utils


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--keep", default=None, help="Giữ kết quả thử ở thư mục này")
    args = p.parse_args()
    cfg = utils.load_config(args.config)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(args.keep or tmp)
        cfg["paths"] = {k: str(root / k) for k in cfg["paths"]}
        cfg["experiment"].update(datasets=["synthetic"], seeds=[42], models=cfg["experiment_b"]["models"])
        cfg["data"]["batch_size"], cfg["train"]["epochs"] = 20, 1
        train.dry_run(cfg)
        train.run(cfg)
        evaluate_b.run(cfg)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
