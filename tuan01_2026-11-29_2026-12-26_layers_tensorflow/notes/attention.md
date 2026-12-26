# MultiHeadAttention cho ảnh

## 1. Trực giác
- TODO: biến feature map thành chuỗi token; mỗi token tổng hợp thông tin từ mọi token khác (toàn cục).

## 2. Công thức
- TODO: `Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k)) V`
- TODO: multi-head: chia thành `h` head, nối lại rồi chiếu tuyến tính.

## 3. Từ ảnh sang token
- TODO: patch embedding (Conv stride = patch size) hoặc reshape feature map `H x W x C → (H*W) x C`.
- TODO: positional embedding (vì attention không biết vị trí).

## 4. Số tham số & độ phức tạp
- TODO: tham số ≈ `4 * d_model²` (Q, K, V, output projection).
- TODO: độ phức tạp `O(N² · d)` với `N` = số token → lý do cần Stem giảm kích thước trước.
- TODO: ví dụ: 128x128 → stem → 16x16 = 256 token.

## 5. API TensorFlow / Keras
- TODO: `tf.keras.layers.MultiHeadAttention(num_heads, key_dim)` — gọi `layer(query, value)`.
- TODO: khối Transformer encoder: LayerNorm → MHA → residual → LayerNorm → MLP → residual.

## 6. Ưu / nhược điểm
- TODO: nhìn toàn cục, ít inductive bias → cần nhiều dữ liệu; chi phí bậc 2 theo số token.

## 7. Vai trò trong thí nghiệm
- TODO: mô tả khối lõi model `attention`.

## Tài liệu tham khảo
- TODO: Vaswani et al., 2017 — Attention Is All You Need.
- TODO: Dosovitskiy et al., 2020 — ViT.
