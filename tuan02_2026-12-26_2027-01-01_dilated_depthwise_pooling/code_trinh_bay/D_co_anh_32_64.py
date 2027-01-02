"""Mục D: khi nào đưa ảnh vào cỡ 32, khi nào 64 (trích từ src/data.py và src/run_cd.py).

Cùng một model, chỉ đổi cỡ ảnh VÀO (32, 64, 128) và train riêng cho từng cỡ.
Khác mục C: ở D ảnh mất chi tiết TRƯỚC khi vào model, ở C mất chi tiết BÊN TRONG model.
Mục này không ghép layer mới; khối lõi là depthwise + 1x1 của mục A (không giãn).
"""

import tensorflow as tf
from tensorflow.keras import layers

from A_dilated_depthwise import KHOI, khoi_dilated_depthwise

CO_ANH = [32, 64, 128]


def doi_co_anh(anh, co):
    """Cắt vuông ở giữa rồi resize về co x co."""
    shape = tf.shape(anh)
    canh = tf.minimum(shape[0], shape[1])
    anh = tf.image.resize_with_crop_or_pad(anh, canh, canh)
    anh = tf.image.resize(anh, (co, co), antialias=True)  # antialias: tránh răng cưa khi thu nhỏ
    return tf.cast(tf.clip_by_value(tf.round(anh), 0, 255), tf.uint8)


def model(co, so_lop=20):
    """Stem -> 5 khối -> GlobalAvgPool -> Dense. Chỉ Input đổi theo cỡ ảnh."""
    inputs = tf.keras.Input((co, co, 3))
    x = layers.Rescaling(1 / 255)(inputs)
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    for so_kenh, stride in KHOI:
        x = khoi_dilated_depthwise(x, so_kenh, stride, dilation=1)
    ban_do = x.shape[1]  # cỡ feature map cuối
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    return tf.keras.Model(inputs, layers.Dense(so_lop, activation="softmax")(x)), ban_do


if __name__ == "__main__":
    for co in CO_ANH:
        m, ban_do = model(co)
        print(f"ảnh {co:>3}x{co:<3} feature map cuối {ban_do}x{ban_do}  tham số={m.count_params():,}")
