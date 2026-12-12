"""Model `residual`: Conv2D + nối tắt (residual connection, layer `Add`).

Một khối:
    y = BN(Conv2D(x))
    y = y + x        (chỉ khi y và x cùng kích thước: stride 1 và cùng số kênh — khối 1, 3, 5)
    y = ReLU(y)

Nối tắt cho khối học PHẦN THAY ĐỔI F(x) = y - x thay vì học lại toàn bộ y; gradient đi thẳng qua phép cộng
về các lớp đầu mà không bị nhân qua từng lớp conv -> mạng sâu vẫn train được. Đây là nền của ResNet và của
gần như mọi khối ở các đợt sau (MobileNetV2, EfficientNet, Transformer đều có nối tắt).

Để chỉ khác conv2d đúng ở phép cộng: KHÔNG dùng nhánh chiếu (Conv 1x1) ở khối giảm kích thước như ResNet gốc,
các khối 2, 4 (stride 2, đổi số kênh) không có nối tắt. Số tham số GIỐNG HỆT conv2d (287,360) — Add không có tham số.

Lưu ý khi đọc kết quả: lợi ích chính của nối tắt là ở mạng SÂU (hàng chục lớp). Với 5 khối, khác biệt về
độ chính xác có thể nhỏ — nên xem thêm đường cong train (hội tụ nhanh hơn?) và vùng nhìn hiệu dụng.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


def residual_block(x: tf.Tensor, filters: int, stride: int, kernel_size: int, name: str) -> tf.Tensor:
    """Một khối Conv2D -> BN -> (+ x nếu cùng kích thước) -> ReLU."""
    y = layers.Conv2D(filters, kernel_size, strides=stride, padding="same", use_bias=False, name=f"{name}_conv")(x)
    y = layers.BatchNormalization(name=f"{name}_bn")(y)
    if stride == 1 and x.shape[-1] == filters:
        y = layers.Add(name=f"{name}_add")([y, x])
    return layers.ReLU(name=f"{name}_relu")(y)


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: dùng CÙNG `model.conv2d.blocks` (số kênh, stride) như conv2d, thêm nối tắt."""
    kernel_size = cfg["model"]["kernel_size"]
    for i, (filters, stride) in enumerate(cfg["model"]["conv2d"]["blocks"], start=1):
        x = residual_block(x, int(filters), int(stride), kernel_size, name=f"res_block{i}")
    return x


def build_residual_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="residual")
