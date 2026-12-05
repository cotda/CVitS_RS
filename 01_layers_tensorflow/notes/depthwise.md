# DepthwiseConv2D

## 1. Trực giác
- TODO: mỗi kênh đầu vào có kernel riêng, lọc không gian độc lập — KHÔNG trộn thông tin giữa các kênh.

## 2. Công thức
- TODO: công thức depthwise conv cho từng kênh.
- TODO: `depth_multiplier` m: mỗi kênh vào sinh m kênh ra → `C_out = C_in * m`.
- TODO: kích thước đầu ra theo `kernel_size`, `strides`, `padding`.

## 3. Số tham số & chi phí tính toán
- TODO: `params = k * k * C_in * m (+ bias)`
- TODO: so với Conv2D `k * k * C_in * C_out` → ví dụ cụ thể (k=3, C_in=128).
- TODO: FLOPs ≈ `H_out * W_out * k * k * C_in * m`.

## 4. API TensorFlow / Keras
- TODO: `tf.keras.layers.DepthwiseConv2D(kernel_size, strides, depth_multiplier, padding)` — giải thích tham số.
- TODO: đoạn code ví dụ nhỏ + `model.summary()`.

## 5. Ứng dụng thực tế
- TODO: thành phần chính của MobileNet, Xception, EfficientNet (thường đi kèm Conv 1x1 — để mở rộng sau).

## 6. Ưu / nhược điểm
- TODO: rất ít tham số/FLOPs; nhưng không trộn kênh → khả năng biểu diễn hạn chế.
- TODO: trên GPU chưa chắc nhanh tương ứng với số FLOPs (memory-bound).

## 7. Vai trò trong thí nghiệm
- TODO: mô tả khối lõi `depthwise_model.py` (DW 3x3 → BN → ReLU, kênh tăng qua depth_multiplier).

## Tài liệu tham khảo
- TODO: Howard et al., 2017 — MobileNets.
- TODO: Chollet, 2017 — Xception.
