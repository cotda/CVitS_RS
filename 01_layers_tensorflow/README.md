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

## 5. Bảng kết quả

### 5.1 Kết quả sơ bộ trên tập VAL (2026-12-05)

Chạy trên Kaggle Tesla T4, TF 2.21, mixed precision. Dữ liệu: `results/history_<model>.json`,
`results/diagnose_<model>.json`, đường cong: `figures/history_<model>.png`.

| Model | Tham số lõi | Tổng tham số | Val tốt nhất (epoch) | Val TB 5 epoch cuối (min–max) | Train không augment | Thời gian/epoch | Riêng pipeline dữ liệu |
|-------|------------:|-------------:|---------------------:|------------------------------:|--------------------:|----------------:|-----------------------:|
| depthwise | 5,408 | 8,980 | 31.9% (20) | 29.6% (26.4–31.9) | 35.1% | 21.0s | 18.9s |
| conv2d | 287,360 | 290,932 | 46.1% (20) | 39.5% (30.9–46.1) | 50.7% | 22.2s | 21.4s |
| attention | 363,648 | 367,220 | 43.7% (17) | 42.5% (41.2–43.7) | 50.4% | 21.3s | 19.1s |

Cách đọc bảng:
- **Val tốt nhất được chọn trên chính tập val**, lại chỉ có 1 seed, nên con số này lạc quan. Val của conv2d dao động mạnh
  (30.9–46.1% trong 5 epoch cuối) → con số 46.1% là một "đỉnh may mắn"; attention ổn định hơn (41.2–43.7%).
  Kết luận xếp hạng phải dựa vào **Top-1 trên tập test** (mục 5.2).
- **Thời gian/epoch không so sánh được tốc độ layer**: pipeline dữ liệu (đọc cache + augment trên CPU) đã chiếm
  ~19–21s trong ~21–22s mỗi epoch, GPU phần lớn thời gian chờ dữ liệu. So sánh tốc độ dùng **ms/ảnh lúc suy luận**.
- depthwise: train ≈ val → **underfit** (quá ít tham số, không trộn kênh). conv2d & attention: train > val ~5–8 điểm.

### 5.2 Kết quả cuối trên tập TEST (5.000 ảnh, `evaluate.py`)

Cả 3 model được đánh giá trong **cùng một kernel, cùng GPU T4** (kernel `foodai-eval-run-1205`, code `95e0192`).
Dữ liệu: `results/results.csv`, `results/eval_<model>.json`.

| Model | Khối lõi | Top-1 test | Tham số lõi | Tổng tham số | Thời gian/epoch | ms/ảnh (batch 1) | ms/ảnh (batch 64) |
|-------|----------|-----------:|------------:|-------------:|----------------:|-----------------:|------------------:|
| depthwise | DepthwiseConv2D | 36.6% | 5,408 | 8,980 | 21.0s* | 1.45 | **0.090** |
| conv2d | Conv2D | **50.8%** | 287,360 | 290,932 | 22.2s* | 1.50 | 0.100 |
| attention | MultiHeadAttention | 48.7% | 363,648 | 367,220 | 21.3s* | 2.22 | 0.232 |
| effnet (bonus) | EfficientNetB0 (pretrain) | | | | | | |

\* bị pipeline dữ liệu chi phối, không phản ánh tốc độ layer (xem 5.1).

> Điều kiện: Food-101 / 20 lớp / 128x128 / AdamW / lr = 1e-3 cố định / wd = 1e-4 / 20 epoch / batch 64 / seed = 42 / GPU T4.

### Nhận xét
- **Độ chính xác vs tham số:** conv2d (50.8%) > attention (48.7%) > depthwise (36.6%). Conv2D đạt cao nhất
  với ít tham số hơn attention ~76K. Depthwise dùng ít hơn ~53 lần tham số nhưng mất ~14 điểm — vì không trộn kênh,
  model underfit (train ≈ val). Chênh lệch conv2d – attention (2 điểm, 1 seed) **chưa đủ để khẳng định** cái nào tốt hơn.
- **Test cao hơn val ~4–5 điểm ở cả 3 model:** tập test của Food-101 có nhãn đã làm sạch thủ công, còn train/val
  (tách từ split train) có nhãn nhiễu.
- **Tốc độ (batch 64, chỉ tính model):** depthwise nhanh nhất nhưng chỉ nhanh hơn conv2d ~10% dù ít hơn ~53 lần
  tham số — DepthwiseConv2D bị giới hạn bởi băng thông bộ nhớ trên GPU (ít phép tính trên mỗi byte đọc),
  nên ít FLOPs không đồng nghĩa với nhanh tương ứng. Attention chậm nhất (~2.3 lần conv2d): ma trận attention
  256x256 cho mỗi head, chi phí O(N²) theo số token.
- **Batch 1 (độ trễ 1 ảnh):** ~1.5 ms cho cả conv và depthwise — với model nhỏ, độ trễ bị chi phối bởi chi phí gọi GPU,
  không phải tính toán.
- **Lớp hay nhầm:** `apple_pie → baklava` xuất hiện ở cả 3 model (bánh nướng vỏ giòn, màu vàng nâu giống nhau).
  conv2d lệch mạnh về vài lớp (baby_back_ribs 93% nhưng breakfast_burrito chỉ 4%), khớp với việc val của conv2d
  dao động mạnh giữa các epoch. Lưới ảnh sai: `figures/misclassified_<model>.png`.

### 5.2b Tốc độ trên CPU: depthwise vs conv2d (`speed_cpu.py`)

Trên GPU, depthwise chỉ nhanh hơn ~10%. Câu hỏi: trên CPU — nơi phép tính là điểm nghẽn (bối cảnh của MobileNet)
— thì sao? Kernel CPU-only của Kaggle (Intel Xeon 2.20GHz, 4 nhân logic, TF 2.21; kernel `foodai-speedcpu-1205`,
code `26fce9e`). Model dựng lại ở **float32** (checkpoint lưu ở mixed_float16, CPU tính float16 rất chậm) rồi chép
trọng số — xác suất lệch < 3e-3 so với checkpoint gốc. Top-1 không đổi nên chỉ đo tốc độ. Dữ liệu: `results/speed_cpu.json`.

| Model | MAC/ảnh (stem + lõi + head) | CPU ms/ảnh (batch 1) | CPU ms/ảnh (batch 64) | GPU ms/ảnh (batch 64) |
|-------|----------------------------:|---------------------:|----------------------:|----------------------:|
| depthwise | 6.5M (3.5M + **2.9M** + 0.003M) | **3.24** | **1.26** | 0.090 |
| conv2d | 154.5M (3.5M + **151.0M** + 0.003M) | 5.26 | 3.01 | 0.100 |
| conv2d / depthwise | **24x** | 1.6x | **2.4x** | 1.1x |

- **Trên CPU, depthwise nhanh hơn rõ rệt (2.4 lần ở batch 64)** — so với chỉ 1.1 lần trên GPU. Đúng như dự đoán:
  khi phép tính là điểm nghẽn, ít phép tính hơn mới thành nhanh hơn.
- **Nhưng vẫn xa con số 24 lần ít phép tính:** conv2d chạy ~51 GMAC/s, depthwise chỉ ~5 GMAC/s (kém ~10 lần
  trên mỗi phép tính). Lý do: (1) depthwise có ít phép tính trên mỗi byte dữ liệu đọc/ghi nên vẫn tốn thời gian
  đọc bộ nhớ, khó tận dụng SIMD/GEMM như Conv2D thường; (2) Stem (3.5M MAC, chiếm hơn nửa MAC của depthwise)
  và BN/ReLU trên feature map 64x64 tốn như nhau ở cả hai model.
- **Batch 1 chênh ít hơn (1.6x):** chi phí cố định mỗi lần gọi model chiếm phần lớn.
- Đây là CPU máy chủ, không phải điện thoại; MobileNet trên điện thoại thường chạy qua TFLite (XNNPACK) với kernel
  depthwise tối ưu riêng — chưa đo ở đây.

### 5.3 Minh hoạ trực quan sự khác nhau giữa 3 layer (`visualize.py`)

| Hình | Cho thấy điều gì |
|------|------------------|
| `figures/predictions_grid.png` | Cùng 8 ảnh test, top-3 dự đoán + độ tự tin của từng model đặt cạnh nhau |
| `figures/receptive_field.png` | Điểm giữa feature map cuối "nhìn" vùng nào của ảnh: conv/depthwise **cục bộ** (90% ảnh hưởng trong ~7% diện tích), attention **toàn cục** (~60%) |
| `figures/attention_maps.png` | Token giữa ảnh chú ý vào đâu ở từng lớp encoder — trọng số **thay đổi theo nội dung ảnh**, khác với kernel conv cố định |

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
