# Conv2D

## 1. Trực giác
- TODO: kernel trượt trên ảnh, phát hiện đặc trưng cục bộ (cạnh, kết cấu...).

## 2. Công thức
- TODO: công thức tích chập 2D (đa kênh vào → đa kênh ra).
- TODO: kích thước đầu ra theo `kernel_size`, `strides`, `padding`, `dilation`.

## 3. Số tham số & chi phí tính toán
- TODO: `params = k_h * k_w * C_in * C_out + C_out (bias)`
- TODO: FLOPs ≈ `H_out * W_out * k_h * k_w * C_in * C_out`
- TODO: ví dụ số cụ thể với input 128x128.

## 4. Receptive field & inductive bias
- TODO: tính cục bộ (locality), chia sẻ trọng số (weight sharing), bất biến tịnh tiến.

## 5. API TensorFlow / Keras
- TODO: `tf.keras.layers.Conv2D(filters, kernel_size, strides, padding, ...)` — giải thích các tham số chính.
- TODO: đoạn code ví dụ nhỏ + `model.summary()`.

## 6. Ưu / nhược điểm
- TODO

## 7. Vai trò trong thí nghiệm
- TODO: khối lõi của model `conv2d` gồm những gì.

## Tài liệu tham khảo
- TODO
