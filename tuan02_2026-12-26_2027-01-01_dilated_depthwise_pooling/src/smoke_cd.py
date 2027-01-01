"""Chạy thử train -> đánh giá -> vẽ của mục C, D bằng ảnh NGẪU NHIÊN, 1 epoch. Số in ra không có ý nghĩa."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from . import evaluate_cd, run_cd, train, utils
from .models import pool_name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--keep", default=None, help="Giữ kết quả thử ở thư mục này")
    args = p.parse_args()
    cfg = utils.load_config(args.config)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(args.keep or tmp)
        cfg["paths"] = {k: str(root / k) for k in cfg["paths"]}
        cd = cfg["experiment_cd"]
        # kiểm cả những model chỉ được train khi mức của chúng được chọn
        cfg["experiment"].update(datasets=["synthetic"],
                                 models=[pool_name(m, v, cfg) for m in cd["methods"] for v in cd["levels"]])
        cfg["data"]["batch_size"], cfg["train"]["epochs"] = 20, 1
        train.dry_run(cfg)
        run_cd.run(cfg, ["c", "d"])
        evaluate_cd.run(cfg, ["c", "d"])
    print("SMOKE OK")


if __name__ == "__main__":
    main()
