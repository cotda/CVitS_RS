"""Mục B: ghép GROUPED với DEPTHWISE (trích từ src/models/grouped.py).

Depthwise vốn đã chia nhóm tối đa (mỗi kênh một nhóm), nên không chia thêm được.
Chỗ ghép được là Conv 1x1 đi sau:

    DepthwiseConv2D -> Conv 1x1 chia 4 nhóm -> XÁO KÊNH

Chia nhóm: ít tham số hơn, nhưng kênh nhóm này không thấy kênh nhóm khác.
Xáo kênh: đổi chỗ các kênh để khối sau mỗi nhóm nhận được kênh từ mọi nhóm.
"""

import tensorflow as tf
from tensorflow.keras import layers

KHOI = [(32, 1), (64, 2), (64, 1), (128, 2), (128, 1)]  # (số kênh ra, stride)


class XaoKenh(layers.Layer):
    """Không có tham số. Ví dụ 2 nhóm: [a1 a2 a3 | b1 b2 b3] -> [a1 b1 a2 | b2 a3 b3]."""

    def __init__(self, so_nhom, **kwargs):
        super().__init__(**kwargs)
        self.so_nhom = so_nhom

    def call(self, x):
        _, h, w, c = x.shape
        x = tf.reshape(x, (-1, h, w, self.so_nhom, c // self.so_nhom))  # tách thành từng nhóm
        x = tf.transpose(x, (0, 1, 2, 4, 3))                            # đổi chỗ trục nhóm và trục kênh
        return tf.reshape(x, (-1, h, w, c))                             # gộp lại


def khoi_grouped_depthwise(x, so_kenh, stride, so_nhom=4, xao=True):
    # Bước 1: depthwise, lọc không gian từng kênh.
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # Bước 2: Conv 1x1 CHIA NHÓM (chỗ ghép grouped).
    x = layers.Conv2D(so_kenh, 1, groups=so_nhom, use_bias=False)(x)
    # Bước 3: xáo kênh.
    if xao:
        x = XaoKenh(so_nhom)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def khoi_loi(so_nhom, xao):
    """Khối lõi 5 khối. Đầu vào là đầu ra của Stem: 64x64x32."""
    inputs = x = tf.keras.Input((64, 64, 32))
    for so_kenh, stride in KHOI:
        x = khoi_grouped_depthwise(x, so_kenh, stride, so_nhom, xao)
    return tf.keras.Model(inputs, x)


if __name__ == "__main__":
    for ten, so_nhom, xao in [("1x1 thường (separable)", 1, False),
                              ("dw_group", 4, False),
                              ("dw_group_shuffle", 4, True)]:
        print(f"{ten:<24} tham số={khoi_loi(so_nhom, xao).count_params():,}")
