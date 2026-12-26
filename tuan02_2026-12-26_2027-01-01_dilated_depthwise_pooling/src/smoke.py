"""Chạy thử toàn bộ train -> evaluate -> plot bằng ảnh NGẪU NHIÊN, 1 epoch, ghi vào thư mục tạm.

    python -m src.smoke [--keep THƯ_MỤC]

Chỉ để bắt lỗi code trước khi tải dữ liệu và train thật; các con số in ra không có ý nghĩa.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from . import evaluate, plot, train, utils


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--keep", default=None, help="Giữ kết quả thử ở thư mục này thay vì thư mục tạm")
    args = p.parse_args()
    cfg = utils.load_config(args.config)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(args.keep or tmp)
        cfg["paths"] = {k: str(root / k) for k in cfg["paths"]}
        cfg["experiment"].update(datasets=["synthetic"], seeds=[42, 1])
        cfg["data"]["batch_size"], cfg["eval"]["erf_images"], cfg["train"]["epochs"] = 20, 4, 1
        train.dry_run(cfg)
        train.run(cfg)
        evaluate.run(cfg)
        plot.run(cfg)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
