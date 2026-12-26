"""Dữ liệu mục A: RESISC45 (ảnh chụp từ trên cao) và Food-101 (vật thể gần), mỗi bộ 20 lớp.

Mỗi bộ được đọc MỘT lần thành mảng uint8 [N, S, S, 3], lưu .npz trong data_dir để train / evaluate dùng lại.

Chia tập:
    resisc45 : dùng nguyên split train / validation / test của bản timm/resisc45 (60% / 20% / 20%).
    food101  : giống tuần 01 — val = 10% đầu của split train, test = split validation của tfds.

LƯU Ý: chỉ gọi trên Kaggle, không tải dữ liệu ở local.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE
Split = tuple[np.ndarray, np.ndarray]

RESISC_URL = "https://huggingface.co/datasets/timm/resisc45/resolve/main/data/{}-00000-of-00001.parquet"
RESISC_SHA256 = {  # đúng bản đã kiểm tra ngày 2026-12-26; bản gốc đổi thì báo lỗi thay vì âm thầm đổi dữ liệu
    "train": "e770542a7a1e0cef03a6e8d8b8157d13e183f3fc769fb90644fd55997fdb9d81",
    "validation": "9b77fdee21dc3d481941f4f2503ae2b328efdf3389a2189c104023e47dada455",
    "test": "55b3bd4bb0005b31a95d53a378a5a371ad4669768fca70502aa5d6d518fe80fe",
}
# Tên lớp theo thứ tự nhãn của timm/resisc45
RESISC_CLASSES = (
    "airplane airport baseball_diamond basketball_court beach bridge chaparral church circular_farmland cloud "
    "commercial_area dense_residential desert forest freeway golf_course ground_track_field harbor industrial_area "
    "intersection island lake meadow medium_residential mobile_home_park mountain overpass palace parking_lot railway "
    "railway_station rectangular_farmland river roundabout runway sea_ice ship snowberg sparse_residential stadium "
    "storage_tank tennis_court terrace thermal_power_station wetland"
).split()


# --------------------------------------------------------------------------- đọc ảnh
def preprocess(image_bytes: tf.Tensor, img_size: int) -> tf.Tensor:
    """Giải mã -> cắt vuông ở giữa -> resize -> uint8 (giống tuần 01)."""
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    shape = tf.shape(image)
    side = tf.minimum(shape[0], shape[1])
    image = tf.image.resize_with_crop_or_pad(image, side, side)
    image = tf.image.resize(image, (img_size, img_size), antialias=True)
    image = tf.cast(tf.clip_by_value(tf.round(image), 0.0, 255.0), tf.uint8)
    return tf.ensure_shape(image, (img_size, img_size, 3))


def _to_arrays(ds: tf.data.Dataset, img_size: int) -> Split:
    """Dataset (bytes, nhãn mới) -> (ảnh uint8, nhãn int64), giữ nguyên thứ tự."""
    ds = ds.map(lambda b, y: (preprocess(b, img_size), y), num_parallel_calls=AUTOTUNE).batch(256).prefetch(2)
    xs, ys = zip(*((x.numpy(), y.numpy()) for x, y in ds))
    return np.concatenate(xs), np.concatenate(ys).astype(np.int64)


def _download_resisc(split: str, folder: Path) -> Path:
    path = folder / f"{split}.parquet"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"Tải RESISC45 {split} ...", flush=True)
        with urllib.request.urlopen(RESISC_URL.format(split), timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        with open(tmp, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != RESISC_SHA256[split]:
            raise RuntimeError(f"RESISC45 {split}: file tải về khác bản đã kiểm tra (sha256 {digest})")
        tmp.rename(path)
    return path


def _load_resisc45(cfg: dict) -> tuple[dict[str, Split], list[str]]:
    import pyarrow.parquet as pq

    names = [c for group in cfg["data"]["resisc45"]["groups"].values() for c in group]
    new_label = {RESISC_CLASSES.index(c): i for i, c in enumerate(names)}
    splits = {}
    for out, split in (("train", "train"), ("val", "validation"), ("test", "test")):
        table = pq.read_table(_download_resisc(split, Path(cfg["paths"]["data_dir"]) / "resisc45"),
                              columns=["image", "label"])
        labels = table["label"].to_numpy()
        keep = np.flatnonzero(np.isin(labels, list(new_label)))
        images = [im["bytes"] for im in table["image"].take(keep).to_pylist()]
        y = np.array([new_label[int(v)] for v in labels[keep]], dtype=np.int64)
        splits[out] = _to_arrays(tf.data.Dataset.from_tensor_slices((images, y)), cfg["data"]["img_size"])
    return splits, names


def _load_food101(cfg: dict) -> tuple[dict[str, Split], list[str]]:
    import tensorflow_datasets as tfds

    pct, k = round(cfg["data"]["food101"]["val_fraction"] * 100), cfg["data"]["num_classes"]
    raw, info = tfds.load(
        "food101", split=[f"train[{pct}%:]", f"train[:{pct}%]", "validation"], data_dir=cfg["paths"]["data_dir"],
        as_supervised=True, with_info=True, shuffle_files=False, decoders={"image": tfds.decode.SkipDecoding()},
    )
    splits = {s: _to_arrays(ds.filter(lambda _, y: y < k), cfg["data"]["img_size"])
              for s, ds in zip(("train", "val", "test"), raw)}
    return splits, info.features["label"].names[:k]


def _load_synthetic(cfg: dict) -> tuple[dict[str, Split], list[str]]:
    """Ảnh ngẫu nhiên, chỉ để kiểm tra code (src/smoke.py)."""
    rng, k, s = np.random.default_rng(0), cfg["data"]["num_classes"], cfg["data"]["img_size"]
    names = [c for group in cfg["data"]["resisc45"]["groups"].values() for c in group]
    return {split: (rng.integers(0, 256, (2 * k, s, s, 3), dtype=np.uint8), np.tile(np.arange(k), 2))
            for split in ("train", "val", "test")}, names


LOADERS = {"resisc45": _load_resisc45, "food101": _load_food101, "synthetic": _load_synthetic}


def load_arrays(dataset: str, cfg: dict) -> tuple[dict[str, Split], list[str]]:
    """({"train" | "val" | "test": (ảnh uint8, nhãn)}, tên lớp). Lần sau đọc lại từ .npz."""
    size = cfg["data"]["img_size"]
    cache = Path(cfg["paths"]["data_dir"]) / f"arrays_{dataset}_{size}.npz"
    if cache.exists():
        with np.load(cache) as z:
            splits = {s: (z[f"{s}_x"], z[f"{s}_y"]) for s in ("train", "val", "test")}
            names = [str(n) for n in z["names"]]
    else:
        splits, names = LOADERS[dataset](cfg)
        cache.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"{s}_{k}": a for s, xy in splits.items() for k, a in zip("xy", xy)}
        np.savez(cache, names=np.array(names), **arrays)
    k = cfg["data"]["num_classes"]
    for s, (x, y) in splits.items():
        if len(names) != k or set(np.unique(y)) != set(range(k)):
            raise ValueError(f"{dataset}/{s}: không đủ {k} lớp")
        print(f"[{dataset}] {s:<5} {len(y):>6} ảnh {x.shape[1]}x{x.shape[2]}, mỗi lớp {np.bincount(y).min()}–{np.bincount(y).max()}")
    return splits, names


# --------------------------------------------------------------------------- pipeline train
def build_augmentation(aug: dict, seed: int) -> tf.keras.Sequential:
    """Augmentation chung cho mọi model (giống tuần 01), chạy trong tf.data."""
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.RandomFlip(aug["random_flip"], seed=seed, dtype="float32"),
        L.RandomRotation(aug["random_rotation"], seed=seed + 1, dtype="float32"),
        L.RandomZoom(aug["random_zoom"], seed=seed + 2, dtype="float32"),
        L.RandomContrast(aug["random_contrast"], seed=seed + 3, dtype="float32"),
    ], name="augmentation")


def make_dataset(split: Split, cfg: dict, seed: int | None = None) -> tf.data.Dataset:
    """Mảng uint8 -> tf.data (ảnh float32 dải [0, 255]). Có `seed` = tập train: xáo trộn + augment."""
    x, y = split
    with tf.device("/CPU:0"):  # giữ mảng ảnh ở RAM, không chiếm bộ nhớ GPU
        ds = tf.data.Dataset.from_tensor_slices((x, y))
    if seed is not None:
        ds = ds.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(cfg["data"]["batch_size"])
    ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b), num_parallel_calls=AUTOTUNE)
    if seed is not None:
        aug = build_augmentation(cfg["augmentation"], seed)
        ds = ds.map(lambda a, b: (tf.clip_by_value(aug(a, training=True), 0.0, 255.0), b),
                    num_parallel_calls=None if cfg.get("deterministic") else AUTOTUNE)
    return ds.prefetch(AUTOTUNE)


# --------------------------------------------------------------------------- thử tầm xa
def simulate_distance(x: np.ndarray, scale: float) -> np.ndarray:
    """Thu nhỏ nội dung ảnh còn `scale`, phần thừa lấp bằng ảnh soi gương -> vật thể nhỏ đi như nhìn từ xa hơn.

    Lấp soi gương (thay vì một màu nền) để không tạo mảng trống mà model chưa từng gặp khi train;
    augmentation xoay / zoom cũng lấp theo kiểu này.
    """
    size = x.shape[1]
    small = max(1, round(size * scale))
    if small == size:
        return x
    y = tf.image.resize(x, (small, small), antialias=True).numpy()
    y = np.clip(np.round(y), 0, 255).astype(np.uint8)
    before = (size - small) // 2
    pad = (before, size - small - before)
    return np.pad(y, ((0, 0), pad, pad, (0, 0)), mode="symmetric")
