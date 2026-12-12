"""Đo tốc độ suy luận trên CPU (ẩn GPU) — bổ sung cho số đo GPU trong evaluate.py.

Vì sao cần: trên GPU, các model nhỏ này bị giới hạn bởi băng thông bộ nhớ / overhead gọi kernel
nên DepthwiseConv2D (ít phép tính hơn nhiều) chỉ nhanh hơn Conv2D ~10%. Trên CPU, phép tính
mới là điểm nghẽn -> đây là bối cảnh MobileNet dùng depthwise.

Độ chính xác KHÔNG đổi khi chạy trên CPU (cùng trọng số) nên script này chỉ đo tốc độ.

Cách làm cho công bằng:
    - Ẩn GPU trước khi TensorFlow khởi tạo thiết bị -> mọi phép tính chạy trên CPU.
    - Checkpoint được lưu với chính sách `mixed_float16`; CPU tính float16 rất chậm (giả lập),
      nên dựng lại model ở float32 rồi chép trọng số sang. Kiểm tra đầu ra khớp model gốc.
    - Cùng ảnh ngẫu nhiên, cùng số lần warm-up / đo (config `eval`), đo lần lượt trong cùng
      một lần chạy, cùng máy.
    - Ghi thêm số phép nhân-cộng (MAC) đếm từ chính các layer Conv/Depthwise/Dense để đối chiếu.

Cách dùng (chạy từ 01_layers_tensorflow/):
    python -m src.speed_cpu --models depthwise conv2d --checkpoint-dir /kaggle/input

Đầu ra:
    results/speed_cpu.json
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # phải đặt TRƯỚC khi import tensorflow

import argparse  # noqa: E402
import platform  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from . import utils  # noqa: E402
from .evaluate import measure_inference_speed  # noqa: E402
from .models import get_model  # noqa: E402 — import models cũng đăng ký layer tuỳ biến


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đo tốc độ suy luận trên CPU")
    parser.add_argument("--models", nargs="+", required=True, help="Các model cần đo")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn file config")
    parser.add_argument("--checkpoint-dir", default=None, help="Thư mục chứa <model>.keras, tìm SAU paths.checkpoint_dir (vd /kaggle/input)")
    return parser.parse_args()


def cpu_info() -> dict:
    """Tên CPU + số nhân (để ghi kèm kết quả, vì tốc độ CPU phụ thuộc máy)."""
    name = platform.processor()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            name = next(ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"cpu": name, "logical_cores": os.cpu_count()}


def count_macs(model: tf.keras.Model) -> dict[str, int]:
    """Đếm phép nhân-cộng (MAC) cho 1 ảnh của các layer Conv2D (kể cả groups, dilation) / DepthwiseConv2D /
    SeparableConv2D / Dense.

    Bỏ qua BN, ReLU, pooling (không đáng kể so với conv). Không áp dụng cho attention
    (phần matmul của attention không nằm trong các layer này).
    """
    macs = {"stem": 0, "core": 0, "head": 0}
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.SeparableConv2D):  # depthwise k x k rồi pointwise 1x1
            _, h, w, c_out = layer.output.shape
            kh, kw = layer.kernel_size
            c_mid = layer.input.shape[-1] * layer.depth_multiplier
            n = h * w * (kh * kw * c_mid + c_mid * c_out)
        elif isinstance(layer, tf.keras.layers.DepthwiseConv2D):  # kiểm trước Conv2D cho chắc
            _, h, w, c_out = layer.output.shape
            kh, kw = layer.kernel_size
            n = h * w * kh * kw * c_out  # mỗi kênh ra chỉ nhìn 1 kênh vào
        elif isinstance(layer, tf.keras.layers.Conv2D):  # dilation không đổi số MAC; groups chia đều
            _, h, w, c_out = layer.output.shape
            kh, kw = layer.kernel_size
            n = h * w * kh * kw * layer.input.shape[-1] * c_out // layer.groups
        elif isinstance(layer, tf.keras.layers.Dense):
            n = int(np.prod(layer.input.shape[1:])) * layer.units
        else:
            continue
        part = "stem" if layer.name.startswith("stem_") else "head" if layer.name.startswith("head_") else "core"
        macs[part] += int(n)
    macs["total"] = sum(macs.values())
    return macs


def load_float32(name: str, ckpt: Path, cfg: dict) -> tuple[tf.keras.Model, float]:
    """Dựng model float32 và chép trọng số từ checkpoint (lưu ở mixed_float16).

    Returns:
        (model float32, sai khác lớn nhất của xác suất so với model gốc trên 1 batch ngẫu nhiên)
    """
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    src = tf.keras.models.load_model(ckpt)
    tf.keras.mixed_precision.set_global_policy("float32")
    model = get_model(name, cfg)
    model.set_weights(src.get_weights())  # cùng kiến trúc -> cùng thứ tự trọng số
    x = tf.random.uniform((8, cfg["data"]["img_size"], cfg["data"]["img_size"], 3), 0, 255, seed=cfg["seed"])
    diff = float(np.max(np.abs(model(x, training=False).numpy() - src(x, training=False).numpy())))
    return model, diff


def main() -> None:
    args = parse_args()
    cfg = utils.load_config(args.config)
    utils.set_seed(cfg["seed"], cfg.get("deterministic", False))
    e = cfg["eval"]
    # checkpoints/ của chính lần chạy trước (model vừa train), rồi tới --checkpoint-dir (vd dataset Kaggle)
    ckpt_root = [cfg["paths"]["checkpoint_dir"], args.checkpoint_dir]

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        raise SystemExit(f"Vẫn thấy GPU {gpus} — số đo sẽ không phải CPU")
    info = cpu_info() | {"tensorflow": tf.__version__, "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads()}
    print("Thiết bị:", info, flush=True)

    results = {}
    for name in args.models:
        ckpt = utils.find_checkpoint(ckpt_root, name)
        model, diff = load_float32(name, ckpt, cfg)
        print(f"\n===== {name} ({ckpt}) | sai khác xác suất so với checkpoint gốc: {diff:.2e} =====", flush=True)
        try:
            speed = {
                f"bs{b}": measure_inference_speed(model, cfg["data"]["img_size"], b, e["speed_warmup"], e["speed_runs"])
                for b in e["speed_batch_sizes"]
            }
        except Exception as err:  # vd một số phép (grouped conv) có thể chưa có kernel CPU trong bản TF này
            print(f"!!! {name}: không đo được trên CPU — {type(err).__name__}: {str(err)[:300]}", flush=True)
            results[name] = {"checkpoint": str(ckpt), "macs": count_macs(model), "error": f"{type(err).__name__}: {str(err)[:300]}"}
            continue
        results[name] = {"checkpoint": str(ckpt), "max_prob_diff_vs_ckpt": diff, "macs": count_macs(model), "speed": speed}
        print(" | ".join(f"{k}: {v['median_ms_per_img']:.3f} ms/ảnh (std {v['std_ms_per_img']:.3f})" for k, v in speed.items()),
              flush=True)

    out = Path(cfg["paths"]["results_dir"]) / "speed_cpu.json"
    utils.save_json({"device": info, "dtype": "float32", "results": results}, out)

    print("\n===== TỔNG HỢP (CPU, float32) =====")
    keys = [f"bs{b}" for b in e["speed_batch_sizes"]]
    print(f"{'model':<11}{'MAC/ảnh':>14}" + "".join(f"{'ms/ảnh ' + k:>16}" for k in keys))
    for name, r in results.items():
        cells = "".join(f"{r['speed'][k]['median_ms_per_img']:>16.3f}" if "speed" in r else f"{'lỗi':>16}" for k in keys)
        print(f"{name:<11}{r['macs']['total']:>14,}" + cells)
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main()
