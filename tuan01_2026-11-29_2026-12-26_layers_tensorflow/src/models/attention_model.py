"""Model `attention`: khối lõi dùng MultiHeadAttention (kiểu Transformer encoder / ViT thu nhỏ).

Luồng xử lý của khối lõi:
    Stem 64x64x32
      -> Patch embedding: Conv2D(embed_dim, patch, stride=patch)   -> 16x16x128
      -> Reshape thành chuỗi token                                  -> 256 token x 128
      -> + Positional embedding (học được)  — attention không tự biết vị trí
      -> L x [LayerNorm -> MultiHeadAttention -> +residual -> LayerNorm -> MLP -> +residual]
      -> LayerNorm cuối
    -> Head chung (GlobalAveragePooling1D trên token -> Dropout -> Dense(20))

Vì sao cần patch embedding (một Conv2D) ở đầu khối lõi?
    - Attention có chi phí O(N^2) theo số token N. Nếu dùng thẳng 64x64 = 4096 token,
      ma trận attention mỗi ảnh mỗi head là 4096^2 ≈ 16.7 triệu phần tử -> quá nặng.
    - Gộp patch 4x4 -> 256 token, đúng độ phân giải 16x16 và 128 kênh như đầu ra
      của khối lõi depthwise -> hai model kết thúc ở cùng kích thước đặc trưng.

Điểm khác biệt cốt lõi so với Conv2D / DepthwiseConv2D:
    - Mỗi token "nhìn" được TOÀN BỘ ảnh ngay từ lớp đầu (receptive field toàn cục),
      thay vì chỉ một vùng k x k cục bộ.
    - Trọng số attention phụ thuộc vào nội dung ảnh (động), còn kernel conv là cố định.
    - Ít "inductive bias" (không giả định tính cục bộ) -> thường cần nhiều dữ liệu hơn.

Số tham số khối lõi với cấu hình mặc định (embed 128, 4 head x key_dim 32, 2 lớp, MLP 256):
    patch embedding  4*4*32*128 + 128        =  65,664
    positional       256*128                 =  32,768
    mỗi lớp encoder:
        LayerNorm x2        2 * 256          =     512
        MHA  Q,K,V,O        4 * (128*128+128)=  66,048
        MLP  128->256->128  33,024 + 32,896  =  65,920
                                               -------
                                               132,480  x 2 lớp = 264,960
    LayerNorm cuối                           =     256
                                               -------
    tổng khối lõi                            ≈ 363,648
"""

from __future__ import annotations

import keras  # Keras 3 (tf.keras trỏ tới cùng thư viện nhưng không có `keras.saving` trong TF 2.21)
import tensorflow as tf
from tensorflow.keras import layers

from .common import assemble_model


@keras.saving.register_keras_serializable(package="foodai")
class PositionEmbedding(layers.Layer):
    """Cộng một vector vị trí học được vào mỗi token: x[:, i, :] += pos[i].

    Là layer tuỳ biến nên phải đăng ký (`register_keras_serializable`) và có `get_config`
    để lưu / load checkpoint `.keras` được.
    """

    def __init__(self, num_tokens: int, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens = num_tokens
        self.dim = dim

    def build(self, input_shape):
        self.pos = self.add_weight(
            name="pos",
            shape=(1, self.num_tokens, self.dim),
            initializer=tf.keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        # Biến lưu ở float32; ép về dtype của x (float16 khi bật mixed precision)
        return x + tf.cast(tf.convert_to_tensor(self.pos), x.dtype)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(num_tokens=self.num_tokens, dim=self.dim)
        return config


def transformer_block(x: tf.Tensor, num_heads: int, key_dim: int, mlp_dim: int, name: str) -> tf.Tensor:
    """Một lớp Transformer encoder (pre-norm), giống ViT.

        h = x + MHA(LN(x))           # trộn thông tin GIỮA các token (không gian)
        y = h + MLP(LN(h))           # biến đổi trong TỪNG token (kênh)

    Args:
        x: chuỗi token [B, N, D].
        num_heads: số head của MultiHeadAttention.
        key_dim: số chiều Q/K mỗi head (num_heads * key_dim thường = D).
        mlp_dim: số chiều ẩn của MLP.
        name: tiền tố tên layer, ví dụ "attn_block1".
    """
    dim = x.shape[-1]
    h = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln1")(x)
    # Self-attention: query = key = value = h
    h = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, name=f"{name}_mha")(h, h)
    x = layers.Add(name=f"{name}_add1")([x, h])

    h = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln2")(x)
    h = layers.Dense(mlp_dim, activation="gelu", name=f"{name}_mlp1")(h)
    h = layers.Dense(dim, name=f"{name}_mlp2")(h)
    return layers.Add(name=f"{name}_add2")([x, h])


def build_core(x: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Khối lõi: patch embedding -> token + vị trí -> L lớp Transformer encoder -> LayerNorm."""
    a = cfg["model"]["attention"]
    dim, patch = a["embed_dim"], a["patch_size"]

    # 1. Patch embedding: mỗi patch (patch x patch) thành 1 vector `dim` chiều
    x = layers.Conv2D(dim, patch, strides=patch, padding="valid", name="attn_patch_embed")(x)
    h, w = x.shape[1], x.shape[2]
    num_tokens = h * w

    # 2. Ảnh -> chuỗi token, cộng positional embedding
    x = layers.Reshape((num_tokens, dim), name="attn_to_tokens")(x)
    x = PositionEmbedding(num_tokens, dim, name="attn_pos_embed")(x)

    # 3. Các lớp Transformer encoder
    for i in range(1, a["num_layers"] + 1):
        x = transformer_block(x, a["num_heads"], a["key_dim"], dim * a["mlp_ratio"], name=f"attn_block{i}")

    return layers.LayerNormalization(epsilon=1e-6, name="attn_ln_final")(x)


def build_attention_model(cfg: dict) -> tf.keras.Model:
    """Build model hoàn chỉnh: Stem -> build_core -> GAP(1D) -> Dropout -> Dense(20)."""
    return assemble_model(build_core, cfg, name="attention")
