"""Mục A: ghép DILATED với DEPTHWISE (trích từ src/models/depthwise_dilated.py).

Ý tưởng, một khối gồm 2 bước:
    1. DepthwiseConv2D giãn (dilation_rate=d): mỗi kênh tự lọc, nhìn RỘNG hơn mà KHÔNG thêm tham số.
    2. Conv 1x1: trộn các kênh lại (depthwise không làm được việc này).

Với d = 2, bộ lọc 3x3 vẫn chỉ có 9 trọng số nhưng phủ vùng 5x5:
    x . x . x
    . . . . .
    x . x . x        x = điểm được đọc,  . = bị bỏ qua
    . . . . .
    x . x . x
"""

import tensorflow as tf
from tensorflow.keras import layers

# 5 khối: (số kênh ra, stride)
KHOI = [(32, 1), (64, 2), (64, 1), (128, 2), (128, 1)]


def khoi_dilated_depthwise(x, so_kenh, stride, dilation):
    # Bước 1: lọc không gian, từng kênh riêng.
    x = layers.DepthwiseConv2D(3, strides=stride, dilation_rate=dilation, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # Bước 2: trộn kênh và đổi số kênh.
    x = layers.Conv2D(so_kenh, 1, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def khoi_loi(dilations):
    """Khối lõi 5 khối. Đầu vào là đầu ra của Stem: 64x64x32."""
    inputs = x = tf.keras.Input((64, 64, 32))
    for (so_kenh, stride), d in zip(KHOI, dilations):
        x = khoi_dilated_depthwise(x, so_kenh, stride, d)
    return tf.keras.Model(inputs, x)


# Khối stride 2 phải để dilation 1 (Keras không cho stride > 1 cùng dilation > 1).
BAN = {
    "separable (không giãn)": [1, 1, 1, 1, 1],
    "dw_dilated2": [2, 1, 2, 1, 2],
    "dw_dilated_mix": [1, 1, 2, 1, 3],
}

if __name__ == "__main__":
    for ten, dilations in BAN.items():
        print(f"{ten:<24} dilation={dilations}  tham số={khoi_loi(dilations).count_params():,}")
