"""Dữ liệu mục A: RESISC45 (ảnh chụp từ trên cao) và Food-101 (vật thể gần), mỗi bộ 20 lớp.

Mỗi bộ được đọc MỘT lần thành mảng uint8 [N, S, S, 3], lưu .npz trong data_dir để train / evaluate dùng lại.

Chia tập:
    resisc45 : dùng nguyên split train / validation / test của bản timm/resisc45 (60% / 20% / 20%).
    food101  : bản ethz/food101 — val = 10% ảnh đầu của TỪNG lớp trong split train, test = split validation.
               (tuần 01 đọc qua tfds nên chia train/val khác; tập test cùng ảnh.)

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
# Food-101 bản parquet (ghim đúng một phiên bản). Tải cái này thay vì tfds để khỏi phải chuẩn bị 101.000 ảnh.
FOOD_URL = ("https://huggingface.co/datasets/ethz/food101/resolve/"
            "83488de741c1bd1ce27aa6a2b33e19c7bdf92ca9/data/{}.parquet")
FOOD_SHA256 = {
    "train-00000-of-00008": "015e9a99c7d302efbd261b8015a27f61083d8efa6dcb495bffd296778ffd9d36",
    "train-00001-of-00008": "22519893e937136db7a791e2815a63a4dbbdd8ba75bb4b8b37df83871ca3d2b1",
    "train-00002-of-00008": "119cdf8ad024e8563f2bf60393b167aa9a18d1bbf4f9dc7227473a94db168d7a",
    "train-00003-of-00008": "8fa54bb56be8b9b75aec29046d952947587f266b5ec54633a6e44c35c34fde22",
    "train-00004-of-00008": "8f127dcc262bce811e8b690b5834fc7cb13f82461a1fe1650711623e86aa4a19",
    "train-00005-of-00008": "6c02192cb6183ae554a97ecf7b3e7e25240c3a32e99a630343c430eabd859fcc",
    "train-00006-of-00008": "e45129fa1cb069859df21467b68bab7e57fcb0d93c9cf36c7e4bc56d3cdddc0b",
    "train-00007-of-00008": "44affd2f82062a2824093fb5675f0d753ebc5c72a983b6b4876837f3799441e5",
    "validation-00000-of-00003": "2815a26a09dc7cb1e587a83065ecb5691a76ae72796f9f49b6e9bd1b471b5f11",
    "validation-00001-of-00003": "7ca90c6195f711b8884eff2c3035e18e7a18ba1fbb01f8ebdd8b0ee31c64bd8b",
    "validation-00002-of-00003": "eb53efb57324418771304663cff8b7bbdf149dfd69996a7d15b3a94a04e62999",
}
# 20 lớp đầu theo thứ tự nhãn (giống tfds)
FOOD_CLASSES = (
    "apple_pie baby_back_ribs baklava beef_carpaccio beef_tartare beet_salad beignets bibimbap bread_pudding "
    "breakfast_burrito bruschetta caesar_salad cannoli caprese_salad carrot_cake ceviche cheesecake cheese_plate "
    "chicken_curry chicken_quesadilla"
).split()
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


def _download(url: str, sha256: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"Tải {path.parent.name}/{path.name} ...", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        with open(tmp, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != sha256:
            raise RuntimeError(f"{path.name}: file tải về khác bản đã kiểm tra (sha256 {digest})")
        tmp.replace(path)
    return path


def _read_parquet(path: Path, new_label: dict[int, int]) -> tuple[list[bytes], np.ndarray]:
    """(ảnh còn nén, nhãn mới) của các lớp được chọn trong một file parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["image", "label"])
    labels = table["label"].to_numpy()
    keep = np.flatnonzero(np.isin(labels, list(new_label)))
    images = [im["bytes"] for im in table["image"].take(keep).to_pylist()]
    return images, np.array([new_label[int(v)] for v in labels[keep]], dtype=np.int64)


def _from_bytes(images: list[bytes], y: np.ndarray, img_size: int) -> Split:
    return _to_arrays(tf.data.Dataset.from_tensor_slices((images, y)), img_size)


def _load_resisc45(cfg: dict) -> tuple[dict[str, Split], list[str]]:
    names = [c for group in cfg["data"]["resisc45"]["groups"].values() for c in group]
    new_label = {RESISC_CLASSES.index(c): i for i, c in enumerate(names)}
    folder = Path(cfg["paths"]["data_dir"]) / "resisc45"
    splits = {}
    for out, split in (("train", "train"), ("val", "validation"), ("test", "test")):
        path = _download(RESISC_URL.format(split), RESISC_SHA256[split], folder / f"{split}.parquet")
        splits[out] = _from_bytes(*_read_parquet(path, new_label), cfg["data"]["img_size"])
    return splits, names


def _load_food101(cfg: dict) -> tuple[dict[str, Split], list[str]]:
    k = cfg["data"]["num_classes"]
    new_label = {i: i for i in range(k)}
    folder = Path(cfg["paths"]["data_dir"]) / "food101_parquet"
    raw = {}
    for split in ("train", "validation"):
        images, labels = [], []
        for shard in sorted(n for n in FOOD_SHA256 if n.startswith(split)):
            path = _download(FOOD_URL.format(shard), FOOD_SHA256[shard], folder / f"{shard}.parquet")
            x, y = _read_parquet(path, new_label)
            images += x
            labels.append(y)
            path.unlink()  # đã lọc xong, xoá để đỡ tốn đĩa (cả bộ khoảng 5 GB)
        raw[split] = (images, np.concatenate(labels))

    images, y = raw["train"]
    is_val = np.zeros(len(y), dtype=bool)
    for c in range(k):  # chia theo từng lớp để val đủ lớp dù file xếp theo thứ tự nào
        idx = np.flatnonzero(y == c)
        is_val[idx[:round(len(idx) * cfg["data"]["food101"]["val_fraction"])]] = True
    splits = {out: _from_bytes([images[i] for i in np.flatnonzero(m)], y[m], cfg["data"]["img_size"])
              for out, m in (("train", ~is_val), ("val", is_val))}
    splits["test"] = _from_bytes(*raw["validation"], cfg["data"]["img_size"])
    return splits, FOOD_CLASSES[:k]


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
