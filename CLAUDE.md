# CLAUDE.md — Bối cảnh dự án FoodAI

## Tổng quan
- **Task lớn:** Nghiên cứu Computer Vision cho bài toán phân loại ảnh món ăn.
- **Phần 01:** `01_layers_tensorflow/` — nghiên cứu & thực nghiệm các layer xử lý ảnh tĩnh
  bằng TensorFlow/Keras. Ban đầu 3 layer dưới đây, nay là 12 layer (xem "Yêu cầu task"):
  1. `Conv2D`
  2. `DepthwiseConv2D` (chỉ depthwise, CHƯA thêm Conv 1x1 — số kênh tăng qua `depth_multiplier`)
  3. `MultiHeadAttention`

## Yêu cầu task phần 01 (bản chốt 2026-12-25)
Phạm vi đã mở rộng từ 3 layer lên **12 layer riêng biệt**. Với **mỗi layer**, task gồm 3 phần:
1. **Tác dụng, chức năng** của layer.
2. **Phù hợp với tình huống nào.**
3. **Demo** cho thấy tác dụng của layer đó.

**Demo phải đạt:** người dùng nhìn vào là tự giới thiệu được tác dụng của layer với người nghe
(không chỉ là bảng số liệu).

"Layer riêng" nghĩa là biến thể ghép để đối chứng (`separable`, `plain_deep`) không tính.

| # | Layer | Model | Hiện trạng (2026-12-25) |
|---|---|---|---|
| 1 | `Conv2D` | `conv2d` | có kết quả |
| 2 | `DepthwiseConv2D` | `depthwise` | có kết quả |
| 3 | `MultiHeadAttention` | `attention` | có kết quả |
| 4 | Grouped conv (`Conv2D(groups=4)`) | `grouped` | có kết quả |
| 5 | `SeparableConv2D` | `sepconv2d` | có kết quả |
| 6 | Dilated conv (`dilation_rate=2`) | `dilated` | có kết quả |
| 7 | `Add` (residual) | `residual`, `residual_deep` | có kết quả |
| 8 | `MaxPooling2D` | `maxpool` | có code, chưa thấy kết quả |
| 9 | `Conv2DTranspose` | autoencoder | có code, chưa thấy kết quả |
| 10 | `UpSampling2D` | autoencoder | có code, chưa thấy kết quả |
| 11 | `Multiply` (Squeeze-and-Excitation) | `se` | có code (chưa chạy thử), chưa train, chưa có demo |
| 12 | `SpatialDropout2D` | `spatialdropout` | có code (chưa chạy thử), chưa train |

**Dạng demo đề xuất (chưa duyệt):** mỗi layer một hình `ảnh món ăn gốc → qua layer → kết quả` kèm một
câu giới thiệu; làm thử `MaxPooling2D` để duyệt bố cục trước khi làm các layer còn lại.

## Thiết kế thí nghiệm (phần 01)
- **Dữ liệu:** Food-101 qua `tensorflow_datasets` (`"food101"`), lọc **20 lớp**, resize **128x128**.
- **Khung model chung (chỉ thay khối lõi):**
  `Stem -> Khối lõi -> GlobalAvgPool -> Dropout -> Dense(20)`
- **Model:** `conv2d`, `depthwise`, `attention` + bonus `effnet` (EfficientNetB0 pretrain ImageNet).
- **Cùng điều kiện train:** AdamW, cùng learning rate, ~20 epoch, cùng augmentation, cố định seed.
- **Đo:** Top-1, số tham số, thời gian/epoch, tốc độ suy luận (ms/ảnh), đường cong train,
  ảnh phân loại sai.
- **Máy chạy:** Kaggle (GPU T4). Máy local chỉ dùng để viết code — **không tải dữ liệu, không train ở local**.

## Thứ tự làm model
Làm `depthwise_model.py` trước; xong và chạy ổn mới thêm `conv2d`, `attention`, `effnet`.
Mỗi model mới: tạo file trong `src/models/` rồi đăng ký vào `MODEL_REGISTRY` ở `src/models/__init__.py`.

## Quy ước code
- Comment, docstring, README viết bằng **tiếng Việt**.
- Mọi siêu tham số đọc từ `01_layers_tensorflow/configs/config.yaml` — không hard-code trong code.
- Chạy lệnh từ trong `01_layers_tensorflow/`, dạng module: `python -m src.train --model depthwise`.
- Ảnh đầu vào giữ dải **[0, 255]** (float32); việc chuẩn hoá nằm trong Stem của từng model
  (EfficientNetB0 của Keras đã tự chuẩn hoá bên trong).
- Kết quả ghi vào `results/` (csv/json), biểu đồ vào `figures/`, checkpoint vào `checkpoints/` (không commit).

## Chạy trên Kaggle
- `python kaggle/push_kernel.py --model <tên> --token-file ../kaggle_api.json --wait` (từ `01_layers_tensorflow/`).
- Kernel clone repo public tại commit HEAD → phải commit + push trước.
- Khoá `kaggle_api.json` ở gốc repo, đã .gitignore — không in, không commit.

## Nguyên tắc công bằng (bắt buộc giữ khi thêm model mới)
- Chỉ thay khối lõi; Stem/Head dùng `assemble_model` trong `src/models/common.py`.
- Đặt tên layer: Stem `stem_*`, Head `head_*` — `count_params_by_part` dựa vào tiền tố này.
- Model `conv2d` dùng cùng số khối / stride / số kênh ra với `depthwise` (32→64→64→128→128).
- Không EarlyStopping, không LR schedule riêng; checkpoint chọn theo val, test chỉ dùng trong evaluate.
- Augmentation nằm trong `tf.data`, không đưa vào model.
