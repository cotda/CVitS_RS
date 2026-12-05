# Phần 01 — Nghiên cứu 3 layer xử lý ảnh tĩnh bằng TensorFlow

## 1. Mục tiêu
- Hiểu rõ lý thuyết, cách tính toán, số tham số và chi phí tính toán của 3 layer:
  `Conv2D`, `DepthwiseConv2D`, `MultiHeadAttention`.
- So sánh thực nghiệm 3 layer trong **cùng một khung model** trên bài toán phân loại món ăn
  (Food-101, 20 lớp), kèm một model bonus EfficientNetB0 pretrain để làm mốc tham chiếu.

## 2. Ba layer nghiên cứu

| Layer | Ý tưởng chính | Ghi chú lý thuyết |
|-------|---------------|-------------------|
| `Conv2D` | Kernel trượt trên ảnh, trộn đồng thời không gian + kênh | [notes/conv2d.md](notes/conv2d.md) |
| `DepthwiseConv2D` | Lọc không gian riêng từng kênh, không trộn kênh → rất ít tham số | [notes/depthwise.md](notes/depthwise.md) |
| `MultiHeadAttention` | Chia ảnh/feature map thành token, mỗi token "nhìn" toàn cục qua self-attention | [notes/attention.md](notes/attention.md) |

## 3. Thiết kế thí nghiệm

### Dữ liệu
- Food-101 từ `tensorflow_datasets` (`"food101"`), lọc **20 lớp**, resize **128x128**.
- Cấu hình chi tiết: [`configs/config.yaml`](configs/config.yaml).

### Khung model chung (chỉ thay khối lõi)
```
Input(128x128x3) -> Stem -> [Khối lõi] -> GlobalAvgPool -> Dropout -> Dense(20, softmax)
```

| Tên (`--model`) | Khối lõi | File |
|-----------------|----------|------|
| `depthwise` | DepthwiseConv2D | `src/models/depthwise_model.py` (**làm trước**) |
| `conv2d` | Conv2D (cùng số kênh, stride với depthwise) | `src/models/conv2d_model.py` |
| `attention` | MultiHeadAttention (patch 4x4 → 256 token, 2 lớp encoder) | `src/models/attention_model.py` |
| `effnet` (bonus) | EfficientNetB0 pretrain ImageNet | _TODO_ |

### Điều kiện huấn luyện (giống nhau cho mọi model)
- Optimizer **AdamW**, learning rate cố định, cùng weight decay.
- ~**20 epoch**, cùng batch size, cùng augmentation.
- Cố định **seed**.
- Máy: **Kaggle GPU T4**.

### Nguyên tắc so sánh công bằng
| Yếu tố | Cách giữ cố định | Ở đâu |
|--------|------------------|-------|
| Dữ liệu | Cùng 20 lớp, cùng cách chia train/val/test (cắt split tfds cố định) | `src/data.py` |
| Tiền xử lý | Cắt vuông ở giữa + resize 128x128, giống nhau | `src/data.py` |
| Augmentation | Cùng các phép biến đổi + seed, chạy trong `tf.data` nên **không** tính vào tham số và tốc độ suy luận | `src/data.py` |
| Stem & Head | Dùng chung một code, chỉ thay khối lõi | `src/models/common.py` |
| Khối lõi | Cùng số khối, stride, số kênh ra (32→64→64→128→128) giữa conv2d và depthwise | `configs/config.yaml` |
| Huấn luyện | Cùng optimizer, lr, weight decay, batch, epoch; **không** EarlyStopping | `src/train.py` |
| Chọn model | Checkpoint tốt nhất theo **val**, tập **test** chỉ dùng một lần ở bước đánh giá | `src/train.py`, `src/evaluate.py` |
| Thời gian/epoch | Bỏ epoch 1 (đọc dữ liệu vào cache + biên dịch graph), cùng GPU, cùng mixed precision | `src/utils.py` |
| Số tham số | Tách riêng **stem / lõi / head**, so sánh chủ yếu phần **lõi** | `count_params_by_part` |

> **Lưu ý khi đọc kết quả:** thí nghiệm giữ cố định *khung model và điều kiện train*, **không** giữ cố định
> số tham số. Ví dụ depthwise (không có 1x1) chỉ có ~5.4K tham số ở khối lõi, trong khi Conv2D cùng số kênh
> có ~287K. Khi so sánh độ chính xác phải đặt cạnh số tham số và tốc độ.

### Chỉ số đo
- Top-1 accuracy (tập test/validation)
- Số tham số
- Thời gian / epoch (giây)
- Tốc độ suy luận (ms/ảnh)
- Đường cong train (loss/accuracy theo epoch)
- Ảnh phân loại sai (lưu lưới ảnh vào `figures/`)

## 4. Cách chạy

```bash
cd 01_layers_tensorflow
python -m src.train --model depthwise --dry-run          # chỉ build model + in số tham số
python -m src.train --model depthwise --epochs 2         # chạy thử nhanh
python -m src.train --model depthwise --config configs/config.yaml
python -m src.evaluate --model depthwise --config configs/config.yaml
```

Trên Kaggle: mở `notebooks/run_all.ipynb` và chạy toàn bộ.

### Chạy trên Kaggle qua API (từ máy local, 1 lệnh)

```bash
pip install kaggle
cd 01_layers_tensorflow
# commit + push trước: kernel clone đúng commit HEAD từ GitHub
python kaggle/push_kernel.py --model depthwise --token-file ../kaggle_api.json --wait
```

- Mặc định chạy `train` rồi `diagnose` trên GPU T4; đổi bằng `--steps train,diagnose,evaluate`, `--epochs 2`.
- Kết quả + `log.txt` tải về `kaggle/outputs/foodai-01-<model>/` (không commit).
- `python -m src.diagnose --model <tên>`: kiểm tra phân bố nhãn, accuracy train (không augment) vs val,
  phân bố dự đoán, và thời gian riêng của pipeline dữ liệu.

## 5. Bảng kết quả (điền sau khi chạy)

| Model | Khối lõi | Top-1 (%) | Số tham số | Thời gian/epoch (s) | Suy luận (ms/ảnh) | Ghi chú |
|-------|----------|-----------|------------|---------------------|-------------------|---------|
| depthwise | DepthwiseConv2D | | | | | |
| conv2d | Conv2D | | | | | |
| attention | MultiHeadAttention | | | | | |
| effnet (bonus) | EfficientNetB0 (pretrain) | | | | | |

> Điều kiện: Food-101 / 20 lớp / 128x128 / AdamW / lr = ___ / ___ epoch / seed = ___ / GPU T4.

### Nhận xét
- TODO: so sánh độ chính xác vs số tham số.
- TODO: so sánh tốc độ (train & suy luận).
- TODO: phân tích các ảnh bị phân loại sai (lớp nào hay nhầm với nhau, vì sao).

## 6. Lịch 7 ngày

| Ngày | Công việc |
|------|-----------|
| 1 | Lý thuyết `Conv2D`, `DepthwiseConv2D` → viết `notes/conv2d.md`, `notes/depthwise.md` |
| 2 | Lý thuyết `MultiHeadAttention` → `notes/attention.md`; viết `src/data.py` + `src/utils.py` |
| 3 | Viết `common.py`, `depthwise_model.py`, `train.py`; chạy thử vài epoch trên Kaggle |
| 4 | Thêm model `conv2d` và `attention`; chạy thử |
| 5 | Thêm `effnet`; chạy đầy đủ ~20 epoch cho cả 4 model trên Kaggle |
| 6 | `evaluate.py`: Top-1, tham số, tốc độ suy luận, ảnh sai; vẽ biểu đồ; điền bảng kết quả |
| 7 | Viết nhận xét, làm slide trình bày (`slides/`) |

## 7. Checklist

### Bước 1 — Lý thuyết
- [ ] Ghi chú `Conv2D` (công thức, số tham số, FLOPs, receptive field)
- [ ] Ghi chú `DepthwiseConv2D` (depth_multiplier, so sánh tham số với Conv2D)
- [ ] Ghi chú `MultiHeadAttention` (Q/K/V, số head, độ phức tạp O(N²))
- [ ] Bảng so sánh lý thuyết 3 layer

### Bước 2 — Dữ liệu
- [ ] Load Food-101 bằng `tensorflow_datasets`
- [ ] Chọn & lọc 20 lớp, ánh xạ lại nhãn 0..19
- [ ] Resize 128x128, augmentation, pipeline `tf.data` (cache/shuffle/batch/prefetch)
- [ ] Kiểm tra: hiển thị vài ảnh + nhãn, đếm số ảnh mỗi lớp

### Bước 3 — Xây model
- [ ] `common.py`: Stem + Head dùng chung
- [ ] `depthwise_model.py`
- [ ] Model `conv2d`
- [ ] Model `attention`
- [ ] Model `effnet` (bonus)
- [ ] In `model.summary()`, đối chiếu số tham số

### Bước 4 — Huấn luyện
- [ ] `train.py` chạy được với `--model`
- [ ] Cố định seed, AdamW, cùng lr / epoch / augmentation
- [ ] Ghi thời gian mỗi epoch, lưu history + checkpoint tốt nhất
- [ ] Chạy đủ 4 model trên Kaggle T4

### Bước 5 — Đánh giá
- [ ] Top-1 trên tập test
- [ ] Số tham số
- [ ] Tốc độ suy luận (ms/ảnh, có warm-up)
- [ ] Đường cong train → `figures/`
- [ ] Lưới ảnh phân loại sai → `figures/`
- [ ] Điền bảng kết quả ở mục 5

### Bước 6 — Trình bày
- [ ] Viết nhận xét / kết luận
- [ ] Làm slide (`slides/`)
- [ ] Dọn code, cập nhật README

## 8. Cấu trúc thư mục

```
01_layers_tensorflow/
├── README.md
├── configs/config.yaml
├── notes/            # conv2d.md, depthwise.md, attention.md
├── src/
│   ├── data.py
│   ├── models/
│   │   ├── __init__.py       # MODEL_REGISTRY: tên -> hàm build
│   │   ├── common.py
│   │   └── depthwise_model.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── notebooks/run_all.ipynb
├── results/
├── figures/
└── slides/
```
