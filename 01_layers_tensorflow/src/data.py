"""Pipeline dữ liệu Food-101 cho Phần 01.

Nhiệm vụ:
    1. Load Food-101 từ `tensorflow_datasets` (tên "food101"), CHƯA giải mã ảnh.
    2. Lọc ra 20 lớp (theo `cfg["data"]["class_names"]` hoặc 20 lớp đầu tiên),
       ánh xạ lại nhãn về 0..19. Lọc trước khi giải mã -> không tốn công giải mã
       ảnh của 81 lớp bị bỏ.
    3. Giải mã JPEG, cắt vuông ở giữa rồi resize về 128x128 (giữ tỉ lệ khung hình,
       không làm méo món ăn). Lưu cache dạng uint8 cho nhẹ RAM.
    4. Augmentation GIỐNG NHAU cho mọi model, chạy trong tf.data (không nằm trong model).
    5. Ảnh đưa vào model: float32, dải [0, 255]. Việc chuẩn hoá nằm trong Stem của model.

Chia tập (cố định, giống nhau cho mọi model):
    - train : split "train" của tfds, bỏ `val_fraction` đầu.
    - val   : `val_fraction` đầu của split "train" — dùng chọn checkpoint tốt nhất.
    - test  : split "validation" của tfds — CHỈ dùng ở evaluate.py để báo cáo Top-1.

LƯU Ý: Không gọi các hàm load ở local (tránh tải ~5GB). Chỉ chạy trên Kaggle.
"""

from __future__ import annotations

from typing import Any

import tensorflow as tf

AUTOTUNE = tf.data.AUTOTUNE


def load_food101(data_dir: str, val_fraction: float) -> tuple[dict[str, tf.data.Dataset], Any]:
    """Load Food-101 thô từ tfds, ảnh để ở dạng bytes JPEG (chưa giải mã).

    Dùng cú pháp cắt split của tfds (`train[10%:]`, `train[:10%]`) nên cách chia
    train/val luôn giống nhau giữa các lần chạy và giữa các model.

    Args:
        data_dir: thư mục cache của tfds.
        val_fraction: tỉ lệ split "train" dành cho val (ví dụ 0.1).

    Returns:
        (splits, info): `splits` = {"train", "val", "test"} -> dataset (image_bytes, label);
        `info` là `tfds.core.DatasetInfo`.
    """
    import tensorflow_datasets as tfds

    pct = int(round(val_fraction * 100))
    if not 0 < pct < 100:
        raise ValueError(f"val_fraction phải trong (0, 1), nhận được {val_fraction}")

    (train, val, test), info = tfds.load(
        "food101",
        split=[f"train[{pct}%:]", f"train[:{pct}%]", "validation"],
        data_dir=data_dir,
        as_supervised=True,
        with_info=True,
        shuffle_files=False,  # thứ tự đọc cố định -> chia tập & cache tái lập được
        decoders={"image": tfds.decode.SkipDecoding()},  # giữ bytes, tự giải mã sau khi lọc
    )
    return {"train": train, "val": val, "test": test}, info


def select_classes(info: Any, num_classes: int, class_names: list[str] | None = None) -> list[int]:
    """Chọn chỉ số các lớp sẽ dùng.

    Args:
        info: DatasetInfo của Food-101 (lấy `info.features["label"].names`).
        num_classes: số lớp cần lấy (20).
        class_names: danh sách tên lớp cụ thể; None = lấy `num_classes` lớp đầu.

    Returns:
        Danh sách chỉ số nhãn gốc (trong 0..100). Phần tử thứ i sẽ thành nhãn mới i.
    """
    all_names: list[str] = info.features["label"].names
    if class_names is None:
        return list(range(num_classes))

    if len(class_names) != num_classes:
        raise ValueError(f"class_names có {len(class_names)} lớp, nhưng num_classes = {num_classes}")
    missing = [c for c in class_names if c not in all_names]
    if missing:
        raise ValueError(f"Các lớp không có trong Food-101: {missing}")
    return [all_names.index(c) for c in class_names]


def filter_and_remap(ds: tf.data.Dataset, class_ids: list[int]) -> tf.data.Dataset:
    """Giữ lại các ảnh thuộc `class_ids` và ánh xạ nhãn gốc -> 0..len(class_ids)-1.

    Dùng bảng tra `StaticHashTable`: nhãn gốc thuộc danh sách -> nhãn mới,
    nhãn gốc không thuộc danh sách -> -1 rồi bị lọc bỏ.
    """
    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            keys=tf.constant(class_ids, dtype=tf.int64),
            values=tf.range(len(class_ids), dtype=tf.int64),
        ),
        default_value=-1,
    )
    ds = ds.map(lambda img, y: (img, table.lookup(tf.cast(y, tf.int64))), num_parallel_calls=AUTOTUNE)
    return ds.filter(lambda img, y: y >= 0)


def preprocess(image_bytes: tf.Tensor, label: tf.Tensor, img_size: int) -> tuple[tf.Tensor, tf.Tensor]:
    """Giải mã JPEG -> cắt vuông ở giữa -> resize (img_size, img_size) -> uint8.

    Trả về uint8 để cache tốn ít RAM (1 byte/pixel thay vì 4). Bước đổi sang float32
    nằm sau cache, trong `make_dataset`.
    """
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    # Cắt hình vuông lớn nhất ở giữa ảnh để resize không làm méo tỉ lệ.
    shape = tf.shape(image)
    side = tf.minimum(shape[0], shape[1])
    image = tf.image.resize_with_crop_or_pad(image, side, side)
    image = tf.image.resize(image, (img_size, img_size), antialias=True)
    image = tf.cast(tf.clip_by_value(tf.round(image), 0.0, 255.0), tf.uint8)
    return image, label


def build_augmentation(aug_cfg: dict, seed: int) -> tf.keras.Sequential:
    """Tạo khối augmentation dùng chung cho mọi model.

    Mỗi layer nhận một seed riêng (seed, seed+1, ...) để các phép biến đổi
    không bị "đồng bộ" với nhau. `dtype="float32"` để khối này không bị ảnh hưởng
    bởi mixed precision của model.

    Args:
        aug_cfg: `cfg["augmentation"]`.
        seed: seed gốc.
    """
    layers = tf.keras.layers
    aug: list[tf.keras.layers.Layer] = []
    if aug_cfg.get("random_flip"):
        aug.append(layers.RandomFlip(aug_cfg["random_flip"], seed=seed, dtype="float32", name="aug_flip"))
    if aug_cfg.get("random_rotation"):
        aug.append(layers.RandomRotation(aug_cfg["random_rotation"], seed=seed + 1, dtype="float32", name="aug_rotation"))
    if aug_cfg.get("random_zoom"):
        aug.append(layers.RandomZoom(aug_cfg["random_zoom"], seed=seed + 2, dtype="float32", name="aug_zoom"))
    if aug_cfg.get("random_contrast"):
        aug.append(layers.RandomContrast(aug_cfg["random_contrast"], seed=seed + 3, dtype="float32", name="aug_contrast"))
    return tf.keras.Sequential(aug, name="augmentation")


def make_dataset(
    ds: tf.data.Dataset,
    img_size: int,
    batch_size: int,
    training: bool,
    augment: tf.keras.Sequential | None = None,
    shuffle_buffer: int = 15000,
    cache: bool = True,
    seed: int = 42,
    deterministic: bool = False,
) -> tf.data.Dataset:
    """Đóng gói dataset thành pipeline tf.data sẵn sàng cho `model.fit`.

    Thứ tự:
        map(preprocess) -> cache -> [shuffle nếu training] -> batch
        -> float32 -> [augment nếu training] -> prefetch

    Augmentation đặt SAU cache nên mỗi epoch ảnh được biến đổi ngẫu nhiên khác nhau.
    Val/test không augment, không shuffle.
    """
    ds = ds.map(lambda x, y: preprocess(x, y, img_size), num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(shuffle_buffer, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)

    if training and augment is not None:
        # Chạy tuần tự khi deterministic để thứ tự sinh số ngẫu nhiên cố định.
        calls = None if deterministic else AUTOTUNE

        def _augment(x: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            # RandomContrast có thể đẩy giá trị ra ngoài [0, 255] -> kẹp lại.
            return tf.clip_by_value(augment(x, training=True), 0.0, 255.0), y

        ds = ds.map(_augment, num_parallel_calls=calls)

    return ds.prefetch(AUTOTUNE)


def get_datasets(cfg: dict) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Hàm tổng: trả về (train_ds, val_ds, test_ds, class_names) theo config.

    Args:
        cfg: toàn bộ config đọc từ `configs/config.yaml`.

    Returns:
        train_ds, val_ds, test_ds: đã batch & prefetch, phần tử (ảnh float32 [B,H,W,3] dải [0,255], nhãn int64 [B]).
        class_names: tên 20 lớp theo thứ tự nhãn mới 0..19.
    """
    d = cfg["data"]
    seed = cfg["seed"]

    splits, info = load_food101(cfg["paths"]["data_dir"], d["val_fraction"])
    class_ids = select_classes(info, d["num_classes"], d.get("class_names"))
    all_names = info.features["label"].names
    class_names = [all_names[i] for i in class_ids]

    common = dict(
        img_size=d["img_size"],
        batch_size=d["batch_size"],
        cache=d.get("cache", True),
        seed=seed,
        deterministic=cfg.get("deterministic", False),
    )
    train_ds = make_dataset(
        filter_and_remap(splits["train"], class_ids),
        training=True,
        augment=build_augmentation(cfg["augmentation"], seed),
        shuffle_buffer=d["shuffle_buffer"],
        **common,
    )
    val_ds = make_dataset(filter_and_remap(splits["val"], class_ids), training=False, **common)
    test_ds = make_dataset(filter_and_remap(splits["test"], class_ids), training=False, **common)
    return train_ds, val_ds, test_ds, class_names
