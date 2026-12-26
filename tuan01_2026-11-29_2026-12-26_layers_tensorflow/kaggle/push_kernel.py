"""Đẩy một lần chạy lên Kaggle (GPU T4) qua Kaggle API, tuỳ chọn chờ xong và tải kết quả về.

Kernel trên Kaggle sẽ: git clone repo (public) -> checkout đúng commit -> chạy các bước
(train / diagnose / evaluate) trong tuan01_2026-11-29_2026-12-26_layers_tensorflow/. Dữ liệu tfds để ở /tmp/tfds
(ngoài /kaggle/working) để output tải về gọn.

Yêu cầu:
    - pip install kaggle
    - Repo public trên GitHub và commit cần chạy ĐÃ PUSH.
    - Khoá API: biến môi trường KAGGLE_API_TOKEN, hoặc --token-file (file JSON chứa token;
      hỗ trợ cả kiểu cũ {"username": ..., "key": ...}). KHÔNG commit file khoá.

Cách dùng (chạy từ tuan01_2026-11-29_2026-12-26_layers_tensorflow/):
    python kaggle/push_kernel.py --model depthwise --token-file ../kaggle_api.json --wait
    python kaggle/push_kernel.py --model depthwise --epochs 2 --steps train --token-file ../kaggle_api.json

Kết quả tải về: kaggle/outputs/<tên kernel>/ (đã .gitignore), kèm log.txt đã lọc thanh tiến trình.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.name  # tên folder của tuần, tự lấy nên copy sang tuần mới không phải sửa
DATA_DIR = "/tmp/tfds"
ACCELERATOR = "NvidiaTeslaT4"
TERMINAL = ("COMPLETE", "ERROR", "CANCEL")

# Script chạy trên Kaggle. Các chỗ __REPO__, __COMMIT__, __PROJECT__, __STEPS__ được điền khi đẩy.
RUNNER_TEMPLATE = r'''"""FoodAI Phần 01 — kernel sinh tự động bởi kaggle/push_kernel.py (không sửa tay)."""
import os, subprocess, sys

REPO = "__REPO__"
COMMIT = "__COMMIT__"
STEPS = __STEPS__
WORK = "/kaggle/working"
PROJ = WORK + "/repo/__PROJECT__"
os.environ["PYTHONUNBUFFERED"] = "1"

failed = []
def run(cmd, cwd=None):
    bar = "=" * 80
    print(f"\n{bar}\n$ {cmd}\n{bar}", flush=True)
    rc = subprocess.run(cmd, shell=True, cwd=cwd).returncode
    if rc != 0:
        print(f"!!! LỖI (exit {rc}): {cmd}", flush=True)
        failed.append(cmd)
    return rc

run(f"git clone -q {REPO} {WORK}/repo && cd {WORK}/repo && git checkout -q {COMMIT} && git log --oneline -1")
run("nvidia-smi --query-gpu=name,memory.total --format=csv || echo 'Không có GPU (kernel CPU)'")
run("pip list 2>/dev/null | grep -i -E '^(tensorflow|keras|tensorflow-datasets) '")
for cmd in STEPS:
    if failed:
        break
    run(cmd, cwd=PROJ)

if failed:
    sys.exit("Các bước lỗi: " + " | ".join(failed))
'''


def sh(args: list[str]) -> str:
    """Chạy lệnh, trả stdout; báo lỗi kèm stderr nếu thất bại."""
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"Lệnh lỗi: {' '.join(args)}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip()


def kaggle(*args: str) -> str:
    return sh([sys.executable, "-m", "kaggle", *args])


def load_token(token_file: str | None, token_key: str | None = None) -> None:
    """Nạp khoá Kaggle vào biến môi trường (không in ra).

    `token_key`: tên khoá trong file JSON khi file chứa nhiều token (nhiều tài khoản).
    """
    if token_file is None:
        if not (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")):
            raise SystemExit("Thiếu khoá: đặt KAGGLE_API_TOKEN hoặc dùng --token-file")
        return
    with open(token_file, encoding="utf-8") as f:
        d = json.load(f)
    if token_key is not None:
        if token_key not in d:
            raise SystemExit(f"Không có khoá '{token_key}' trong {token_file}. Có: {list(d)}")
        os.environ["KAGGLE_API_TOKEN"] = d[token_key]
    elif "key" in d:  # kiểu cũ kaggle.json
        os.environ["KAGGLE_USERNAME"], os.environ["KAGGLE_KEY"] = d["username"], d["key"]
    else:  # access token mới (KGAT_...), lấy giá trị chuỗi đầu tiên
        os.environ["KAGGLE_API_TOKEN"] = next(v for v in d.values() if isinstance(v, str))


def kaggle_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not m:
        raise SystemExit("Không lấy được username Kaggle (kaggle config view)")
    return m.group(1)


def repo_info() -> tuple[str, str]:
    """(URL https của origin, commit HEAD). Dừng nếu commit chưa push."""
    url = sh(["git", "remote", "get-url", "origin"])
    m = re.match(r"git@github\.com:(.+)", url)
    if m:
        url = f"https://github.com/{m.group(1)}"
    commit = sh(["git", "rev-parse", "HEAD"])
    if not sh(["git", "branch", "-r", "--contains", commit]):
        raise SystemExit(f"Commit {commit[:7]} chưa được push — Kaggle sẽ không clone được.")
    if sh(["git", "status", "--porcelain", "--untracked-files=no"]):
        print("CẢNH BÁO: có thay đổi chưa commit — kernel chỉ chạy code của commit đã push.")
    return url, commit


def build_steps(model: str, steps: list[str], epochs: int | None, ckpt_root: str | None = None,
                vis_tag: str = "") -> list[str]:
    """Tạo lệnh cho từng bước.

    `model` có thể là danh sách cách nhau bằng dấu phẩy cho evaluate / visualize
    (đánh giá nhiều model trong cùng một kernel, cùng GPU).
    Mỗi bước có thể ghi đè danh sách model bằng cú pháp `bước:m1+m2`, ví dụ
    `train,evaluate:depthwise+conv2d+separable` -> train `--model`, rồi đánh giá 3 model cùng kernel.
    `ckpt_root`: nơi tìm <model>.keras (ví dụ /kaggle/input khi gắn dataset checkpoint).
    """
    ckpt_arg = f" --checkpoint-dir {ckpt_root}" if ckpt_root else ""
    cmds = []
    for spec in steps:
        step, _, override = spec.partition(":")
        names = [m for m in (override.split("+") if override else model.split(",")) if m]
        if step in ("dryrun", "train", "diagnose") and len(names) != 1:
            raise SystemExit(f"Bước '{step}' chỉ nhận 1 model, nhận được: {names}")
        if step == "dryrun":  # build + lưu/load model, không cần dữ liệu -> lỗi model lộ ra ngay
            cmds.append(f"python -m src.train --model {names[0]} --dry-run")
        elif step == "train":  # tên <model>_s<seed> -> lặp lại thí nghiệm với seed khác
            m = re.fullmatch(r"(.+)_s(\d+)", names[0])
            model_arg = f"{m.group(1)} --seed {m.group(2)}" if m else names[0]
            cmds.append(f"python -m src.train --model {model_arg} --data-dir {DATA_DIR}"
                        + (f" --epochs {epochs}" if epochs else ""))
        elif step == "diagnose":
            cmds.append(f"python -m src.diagnose --model {names[0]} --data-dir {DATA_DIR}")
        elif step == "vissmoke":  # chạy thử visualize trên ảnh ngẫu nhiên, không cần dữ liệu -> lỗi lộ ra ngay
            cmds.append(f"python -m src.visualize --models {' '.join(names)} --smoke" + ckpt_arg)
        elif step in ("aedry", "trainae"):  # thí nghiệm B (autoencoder): luôn chạy 2 model cùng nhau
            ae = " ".join(names) if override else "ae_transpose ae_upsample"
            cmds.append(f"python -m src.train_ae --models {ae}" + (" --dry-run" if step == "aedry" else
                        f" --data-dir {DATA_DIR}" + (f" --epochs {epochs}" if epochs else "")))
        elif step == "demo":  # hình demo cần TensorFlow / model đã train (chạy sau train:se)
            cmds += ["python -m src.demo.maxpool", "python -m src.demo.se"]
        elif step == "speedcpu":  # đo tốc độ trên CPU (ẩn GPU, float32), không cần dữ liệu
            cmds.append(f"python -m src.speed_cpu --models {' '.join(names)}" + ckpt_arg)
        elif step in ("evaluate", "visualize"):
            tag = f" --tag {vis_tag}" if step == "visualize" and vis_tag else ""
            cmds.append(f"python -m src.{step} --models {' '.join(names)} --data-dir {DATA_DIR}" + ckpt_arg + tag)
        else:
            raise SystemExit(f"Bước không hợp lệ: {step}")
    return cmds


def clean_log(raw_log: Path, out: Path) -> None:
    """Log Kaggle (JSON) -> văn bản, bỏ các dòng thanh tiến trình."""
    text = raw_log.read_text(encoding="utf-8")
    try:
        text = "".join(e.get("data", "") for e in json.loads(text))
    except json.JSONDecodeError:
        pass
    lines = [ln for ln in text.splitlines() if ln.strip() and "%|" not in ln and "[A" not in ln]
    out.write_text("\n".join(lines), encoding="utf-8")


def wait_and_download(kernel_id: str, slug: str, poll_s: int = 60) -> str:
    while True:
        status = kaggle("kernels", "status", kernel_id)
        print(time.strftime("%H:%M:%S"), status, flush=True)
        if any(t in status for t in TERMINAL):
            break
        time.sleep(poll_s)
    out_dir = HERE / "outputs" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", kernel_id, "-p", str(out_dir), "-o")
    raw = out_dir / f"{slug}.log"
    if raw.exists():
        clean_log(raw, out_dir / "log.txt")
        print(f"Log: {out_dir / 'log.txt'}")
    print(f"Kết quả tải về: {out_dir}")
    return status


def build_notebook(repo: str, commit: str, steps: list[str], datasets: list[str], slug: str) -> dict:
    """Notebook .ipynb để TỰ chạy tay trên Kaggle (phiên tương tác thường không bị xếp hàng như khi đẩy qua API).

    Mỗi bước 1 cell; cell cuối nén results/, figures/, checkpoints/ thành /kaggle/working/<slug>_outputs.zip.
    """
    proj = f"/kaggle/working/repo/{PROJECT}"

    def code(src: str) -> dict:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}

    inputs = "\n".join(f"   - Add Input → dataset `{d}`" for d in datasets) or "   - (không cần dataset)"
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": "\n".join([
            f"# FoodAI Phần 01 — `{slug}` (commit `{commit[:7]}`)",
            "",
            "Notebook sinh tự động bởi `kaggle/push_kernel.py --export-notebook`. Trước khi chạy:",
            "1. Settings → Accelerator: **GPU T4**; Internet: **On**",
            "2. Dữ liệu đầu vào:",
            inputs,
            f"3. Run All. Xong thì tải file `{slug}_outputs.zip` ở mục Output (/kaggle/working) về máy.",
        ])},
        code("\n".join([
            f"!git clone -q {repo} /kaggle/working/repo && cd /kaggle/working/repo && git checkout -q {commit} && git log --oneline -1",
            "!nvidia-smi --query-gpu=name,memory.total --format=csv || echo 'Không có GPU'",
            "!pip list 2>/dev/null | grep -i -E '^(tensorflow|keras|tensorflow-datasets) '",
        ])),
    ]
    cells += [code(f"!cd {proj} && {cmd}") for cmd in steps]
    cells.append(code("\n".join([
        "import shutil, os, tempfile",
        f"proj = '{proj}'",
        "tmp = tempfile.mkdtemp()",
        "for d in ('results', 'figures', 'checkpoints'):",
        "    if os.path.isdir(f'{proj}/{d}'):",
        "        shutil.copytree(f'{proj}/{d}', f'{tmp}/{d}')",
        f"print(shutil.make_archive('/kaggle/working/{slug}_outputs', 'zip', tmp))",
    ])))
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Đẩy lần chạy Phần 01 lên Kaggle")
    p.add_argument("--model", required=True)
    p.add_argument("--steps", default="dryrun,train,diagnose",
                   help="Các bước, cách nhau bằng dấu phẩy: dryrun, train, diagnose, evaluate, visualize, vissmoke, speedcpu, demo")
    p.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch")
    p.add_argument("--token-file", default=None)
    p.add_argument("--wait", action="store_true", help="Chờ chạy xong rồi tải output về")
    p.add_argument("--slug", default=None, help="Tên kernel trên Kaggle (mặc định foodai-01-<model>)")
    p.add_argument("--token-key", default=None, help="Tên token trong file khi file chứa nhiều tài khoản")
    p.add_argument("--dataset", action="append", default=[],
                   help="Dataset Kaggle gắn vào kernel (user/slug), ví dụ chứa checkpoint; lặp lại được")
    p.add_argument("--vis-tag", default="", help="Hậu tố tên hình của bước visualize (không ghi đè hình cũ)")
    p.add_argument("--cpu", action="store_true", help="Kernel chỉ dùng CPU (không gắn GPU), ví dụ cho bước speedcpu")
    p.add_argument("--export-notebook", metavar="FILE.ipynb", default=None,
                   help="Không đẩy lên Kaggle: chỉ xuất notebook để tự import và chạy tay (không cần token)")
    args = p.parse_args()

    if args.export_notebook:
        repo, commit = repo_info()
        slug = args.slug or f"foodai-01-{args.model.replace(',', '-')}"
        steps = build_steps(args.model, args.steps.split(","), args.epochs, "/kaggle/input" if args.dataset else None,
                            args.vis_tag)
        out = Path(args.export_notebook)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(build_notebook(repo, commit, steps, args.dataset, slug), ensure_ascii=False, indent=1),
                       encoding="utf-8")
        print(f"Đã xuất notebook: {out} | commit {commit[:7]} | {len(steps)} bước")
        return

    load_token(args.token_file, args.token_key)
    user = kaggle_username()
    repo, commit = repo_info()
    slug = args.slug or f"foodai-01-{args.model.replace(',', '-')}"
    kernel_id = f"{user}/{slug}"
    # Có gắn dataset -> tìm checkpoint trong /kaggle/input; không thì dùng checkpoints/ của chính lần chạy
    steps = build_steps(args.model, args.steps.split(","), args.epochs, "/kaggle/input" if args.dataset else None,
                        args.vis_tag)

    runner = (RUNNER_TEMPLATE.replace("__REPO__", repo).replace("__PROJECT__", PROJECT)
              .replace("__COMMIT__", commit)
              .replace("__STEPS__", json.dumps(steps, ensure_ascii=False)))
    meta = {
        "id": kernel_id,
        "title": slug.replace("-", " "),  # Kaggle suy ra slug từ title -> phải khớp với id
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not args.cpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": args.dataset,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "run.py").write_text(runner, encoding="utf-8")
        Path(tmp, "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Đẩy {kernel_id} ({'CPU' if args.cpu else 'GPU'}) | commit {commit[:7]} | các bước: {steps}")
        accel = [] if args.cpu else ["--accelerator", ACCELERATOR]
        print(kaggle("kernels", "push", "-p", tmp, *accel))

    if args.wait:
        status = wait_and_download(kernel_id, slug)
        if "COMPLETE" not in status:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
