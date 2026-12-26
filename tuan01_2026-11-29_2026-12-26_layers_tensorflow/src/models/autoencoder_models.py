"""Autoencoder tái tạo ảnh: so sánh 2 cách PHÓNG TO feature map — Conv2DTranspose và UpSampling2D.

Model phân loại chỉ thu nhỏ ảnh nên không dùng được để so 2 layer phóng to. Ở đây model phải tái tạo lại chính
ảnh đầu vào (không cần nhãn), nên bắt buộc phải phóng to 16x16 -> 128x128.

    Encoder (GIỐNG HỆT model conv2d): Stem -> 5 khối Conv2D -> 16x16x128
    Decoder: 3 bước phóng to x2 (16 -> 32 -> 64 -> 128), kênh theo `autoencoder.decoder_filters` (64, 32, 16)
    Đầu ra: Conv2D(3, 3x3, sigmoid) -> ảnh 128x128x3 trong [0, 1]          (giống nhau ở 2 model)

Một bước phóng to (chỉ khác nhau ở đây):
    ae_transpose: Conv2DTranspose(c, 3x3, stride 2) -> BN -> ReLU
                  (phóng to bằng filter HỌC ĐƯỢC: mỗi pixel vào "rải" một mảng 3x3 có trọng số lên ảnh ra)
    ae_upsample:  UpSampling2D(2) -> Conv2D(c, 3x3) -> BN -> ReLU
                  (UpSampling2D lặp mỗi pixel thành ô 2x2, KHÔNG học gì và không đổi được số kênh, nên cần
                  1 Conv2D theo sau để học — đây là cách thay thế Conv2DTranspose phổ biến)

Hai bước có CÙNG số tham số (kernel 3*3*C_in*C_out) nhưng khác phép tính: Conv2DTranspose tính ở độ phân giải
VÀO, còn Conv2D sau UpSampling tính ở độ phân giải RA (gấp 4 lần số điểm) -> decoder ae_upsample tốn ~4 lần MAC.

Tham số decoder (bỏ bias, BN 4 tham số/kênh):
    bước 1: 9*128*64 = 73,728 + 256    bước 2: 9*64*32 = 18,432 + 128    bước 3: 9*32*16 = 4,608 + 64
    đầu ra: 9*16*3 + 3 = 435           tổng decoder: 97,651 (cả 2 model)

Điều cần quan sát: Conv2DTranspose stride 2 với kernel 3 (không chia hết cho stride) làm các pixel ra nhận số lần
"rải" không đều -> dễ sinh vân BÀN CỜ (checkerboard); UpSampling + Conv mượt hơn nhưng có thể mờ hơn.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import build_stem
from .conv2d_model import build_core as conv2d_core


def _up_transpose(x: tf.Tensor, filters: int, name: str) -> tf.Tensor:
    x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same", use_bias=False, name=f"{name}_tconv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def _up_upsample(x: tf.Tensor, filters: int, interpolation: str, name: str) -> tf.Tensor:
    x = layers.UpSampling2D(2, interpolation=interpolation, name=f"{name}_upsample")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def _build_autoencoder(cfg: dict, mode: str, name: str) -> tf.keras.Model:
    """Encoder conv2d + decoder `mode` ("transpose" | "upsample"). Layer decoder có tiền tố `dec_`."""
    img = cfg["data"]["img_size"]
    acfg = cfg["autoencoder"]
    inputs = tf.keras.Input(shape=(img, img, 3), name="image")
    x = build_stem(inputs, cfg["model"]["stem_filters"])
    x = conv2d_core(x, cfg)  # encoder giống hệt model conv2d -> 16x16x128
    for i, filters in enumerate(acfg["decoder_filters"], start=1):
        if mode == "transpose":
            x = _up_transpose(x, int(filters), name=f"dec_up{i}")
        else:
            x = _up_upsample(x, int(filters), acfg["upsample_interpolation"], name=f"dec_up{i}")
    outputs = layers.Conv2D(3, 3, padding="same", activation="sigmoid", dtype="float32", name="head_out")(x)
    return tf.keras.Model(inputs, outputs, name=name)


def build_ae_transpose_model(cfg: dict) -> tf.keras.Model:
    """Autoencoder phóng to bằng Conv2DTranspose (chỉ dùng với src/train_ae.py)."""
    return _build_autoencoder(cfg, "transpose", "ae_transpose")


def build_ae_upsample_model(cfg: dict) -> tf.keras.Model:
    """Autoencoder phóng to bằng UpSampling2D + Conv2D (chỉ dùng với src/train_ae.py)."""
    return _build_autoencoder(cfg, "upsample", "ae_upsample")
