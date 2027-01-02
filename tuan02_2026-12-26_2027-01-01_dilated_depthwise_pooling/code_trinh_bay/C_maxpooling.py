"""Mục C: thu nhỏ tới đâu là đủ (trích từ src/models/__init__.py).

Giữ nguyên số khối conv và số kênh, CHỈ đổi số lần thu nhỏ.
Ảnh 128x128 qua Stem còn 64x64; mỗi lần pooling giảm một nửa.
Khối bên trong giống mục A (không giãn).
"""

import tensorflow as tf
from tensorflow.keras import layers

from A_dilated_depthwise import khoi_dilated_depthwise

SO_KENH = [32, 64, 64, 128, 128]  # 5 khối

# {cỡ feature map cuối: đặt pooling TRƯỚC những khối nào}
MUC = {32: [2], 16: [2, 4], 8: [2, 3, 4], 4: [2, 3, 4, 5]}


def khoi_loi(muc, cach="max"):
    """cach: "max" = MaxPooling, "avg" = AveragePooling, "stride" = conv stride 2."""
    inputs = x = tf.keras.Input((64, 64, 32))
    for i, so_kenh in enumerate(SO_KENH, start=1):
        thu_nho = i in MUC[muc]
        if thu_nho and cach == "max":
            x = layers.MaxPooling2D(2)(x)          # giữ giá trị lớn nhất trong mỗi ô 2x2
        elif thu_nho and cach == "avg":
            x = layers.AveragePooling2D(2)(x)      # lấy trung bình mỗi ô 2x2
        stride = 2 if thu_nho and cach == "stride" else 1
        x = khoi_dilated_depthwise(x, so_kenh, stride, dilation=1)
    return tf.keras.Model(inputs, x)


if __name__ == "__main__":
    for muc in MUC:
        model = khoi_loi(muc)
        print(f"pooling trước khối {str(MUC[muc]):<13} đầu ra={model.output_shape[1:]}  tham số={model.count_params():,}")
