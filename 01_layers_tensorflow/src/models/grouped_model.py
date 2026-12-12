"""Model `grouped`: khối lõi dùng Grouped Conv2D (`Conv2D(groups=g)`).

Một khối:
    Conv2D(filters, k x k, stride s, groups=g) -> BN -> ReLU

Ý tưởng: chia C_in kênh vào thành g nhóm, mỗi nhóm có bộ lọc riêng và chỉ nhìn C_in/g kênh của nhóm mình,
cho ra C_out/g kênh. Kết quả nối lại -> C_out kênh. Hai đầu mút của "thang" groups:
    groups = 1      -> Conv2D thường (mỗi kênh ra nhìn MỌI kênh vào)
    groups = C_in   -> Depthwise (mỗi kênh ra chỉ nhìn 1 kênh vào; C_out/C_in = depth_multiplier)

Ví dụ đếm tham số (4 kênh vào, 4 kênh ra, kernel 3x3, bỏ bias):
    groups = 1:  3*3 * 4 * 4                  = 144
    groups = 2:  2 nhóm x (3*3 * 2 * 2)       =  72    (mỗi nhóm: 2 kênh vào -> 2 kênh ra)
    groups = 4:  4 nhóm x (3*3 * 1 * 1)       =  36    (= DepthwiseConv2D)
  -> Tổng quát: k*k * C_in * C_out / g  — ít hơn Conv2D đúng g lần, phép tính cũng ít hơn g lần.

Lưu ý khi phân tích: không có bước "xáo kênh" (channel shuffle như ShuffleNet), nên nhóm i của khối sau chỉ
nhận kênh từ nhóm i của khối trước -> thông tin của các nhóm KHÔNG gặp nhau suốt 5 khối, chỉ trộn ở Stem và Head.

Cấu hình mặc định (g = 4, cùng số kênh / stride với conv2d):

    khối  kênh vào -> ra  kích thước  tham số Conv = 9*C_in*C_out/4   BN
    1        32 -> 32     64x64        2,304                          128
    2        32 -> 64     32x32        4,608                          256
    3        64 -> 64     32x32        9,216                          256
    4        64 -> 128    16x16       18,432                          512
    5       128 -> 128    16x16       36,864                          512
                                      ------                        -----
                          tổng lõi:   71,424            +           1,664 = 73,088
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def grouped_block(x: tf.Tensor, filters: int, stride: int, kernel_size: int, groups: int, name: str) -> tf.Tensor:
    """Một khối Grouped Conv2D -> BN -> ReLU. C_in và `filters` phải chia hết cho `groups`."""
    x = layers.Conv2D(filters, kernel_size, strides=stride, padding="same", groups=groups,
                      use_bias=False, name=f"{name}_gconv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return x


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: dùng CÙNG `model.conv2d.blocks` (số kênh, stride) như conv2d, chỉ thêm groups."""
    kernel_size, groups = cfg["model"]["kernel_size"], int(cfg["model"]["grouped"]["groups"])
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = grouped_block(x, int(filters), int(stride), kernel_size, groups, name=f"grp_block{i}")
    return x


def build_grouped_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="grouped")
