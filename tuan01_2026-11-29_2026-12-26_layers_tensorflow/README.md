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
| `attention` | Khối Transformer: MultiHeadAttention + MLP (patch 4x4 → 256 token, 2 lớp encoder) | `src/models/attention_model.py` |
| `separable` (bổ sung) | DepthwiseConv2D + Conv 1x1 (khối MobileNetV1), cùng số kênh, stride | `src/models/separable_model.py` |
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
cd tuan01_2026-11-29_2026-12-26_layers_tensorflow
python -m src.train --model depthwise --dry-run          # chỉ build model + in số tham số
python -m src.train --model depthwise --epochs 2         # chạy thử nhanh
python -m src.train --model depthwise --config configs/config.yaml
python -m src.evaluate --model depthwise --config configs/config.yaml
```

Trên Kaggle: mở `notebooks/run_all.ipynb` và chạy toàn bộ.

### Chạy trên Kaggle qua API (từ máy local, 1 lệnh)

```bash
pip install kaggle
cd tuan01_2026-11-29_2026-12-26_layers_tensorflow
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
| separable | 37,568 | 41,140 | 48.6% (20) | 43.0% (38.5–48.6) | 51.1% | 19.3s | 18.3s |

Cách đọc bảng:
- **Val tốt nhất được chọn trên chính tập val**, lại chỉ có 1 seed, nên con số này lạc quan. Val của conv2d dao động mạnh
  (30.9–46.1% trong 5 epoch cuối) → con số 46.1% là một "đỉnh may mắn"; attention ổn định hơn (41.2–43.7%).
  Kết luận xếp hạng phải dựa vào **Top-1 trên tập test** (mục 5.2).
- **Thời gian/epoch không so sánh được tốc độ layer**: pipeline dữ liệu (đọc cache + augment trên CPU) đã chiếm
  ~19–21s trong ~21–22s mỗi epoch, GPU phần lớn thời gian chờ dữ liệu. So sánh tốc độ dùng **ms/ảnh lúc suy luận**.
- depthwise: train ≈ val → **underfit** (quá ít tham số, không trộn kênh). conv2d & attention: train > val ~5–8 điểm.

### 5.2 Kết quả cuối trên tập TEST (5.000 ảnh, `evaluate.py`)

Tất cả model được đánh giá trong **cùng một kernel, cùng GPU T4** (kernel `foodai-layers2-1212`, code `f3480cf`,
đánh giá chung với 4 model đợt 2 ở mục 5.4; các lần đánh giá trước cho đúng cùng Top-1, tốc độ lệch < 10%).
Dữ liệu: `results/results.csv`, `results/eval_<model>.json`.

| Model | Khối lõi | Top-1 test | Tham số lõi | Tổng tham số | Thời gian/epoch | ms/ảnh (batch 1) | ms/ảnh (batch 64) |
|-------|----------|-----------:|------------:|-------------:|----------------:|-----------------:|------------------:|
| depthwise | DepthwiseConv2D | 36.6% | 5,408 | 8,980 | 21.0s* | 1.47 | **0.094** |
| conv2d | Conv2D | 50.8% | 287,360 | 290,932 | 22.2s* | 1.55 | 0.107 |
| attention | Khối Transformer (MHA + MLP)‡ | 48.7% | 363,648 | 367,220 | 21.3s* | 2.36 | 0.243 |
| separable | DepthwiseConv2D + Conv 1x1 | **51.0%** | 37,568 | 41,140 | 19.3s* | 2.12 | 0.145 |
| effnet (bonus) | EfficientNetB0 (pretrain) | | | | | | |

\* bị pipeline dữ liệu chi phối, không phản ánh tốc độ layer (xem 5.1).

‡ **Model attention so sánh cả một khối Transformer, không chỉ riêng MultiHeadAttention.** Hai model conv có core chỉ
gồm `Layer → BN → ReLU` lặp lại, còn core của model attention chia tham số như sau:

| Thành phần trong core | Tham số | Tỉ lệ |
|---|---:|---:|
| Patch embedding (Conv2D 4x4, stride 4) | 65,664 | 18% |
| Position embedding | 32,768 | 9% |
| **MultiHeadAttention x 2** | **132,096** | **36%** |
| MLP (Dense 128→256→128) x 2 | 131,840 | 36% |
| LayerNorm x 5 | 1,280 | <1% |

Vì vậy Top-1 48.7% là của cả khối (MHA + MLP + nối tắt + LayerNorm + patch embedding). Các nhận xét về **vùng nhìn
toàn ảnh** và **chi phí O(N²)** vẫn là của MHA; còn khi so độ chính xác, cần hiểu là đang so với khối Transformer.
Đường xử lý không gian cũng khác: model conv xử lý ở 64x64 rồi giảm dần, model attention gom ngay về 16x16.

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

### 5.2b Thí nghiệm bổ sung: DepthwiseConv2D + Conv 1x1 (`separable`)

Câu hỏi: depthwise thấp hơn conv2d ~14 điểm có phải vì **không trộn kênh**? Thêm Conv 1x1 (pointwise) sau mỗi
DepthwiseConv2D — đúng khối MobileNetV1: `DW 3x3 -> BN -> ReLU -> Conv 1x1 -> BN -> ReLU` — giữ nguyên số khối,
stride, số kênh ra và điều kiện train (kernel `foodai-separable-1205b`, code `ab94048`).

- **Đúng là do thiếu trộn kênh:** separable đạt **51.0% test** (depthwise 36.6%, +14.4 điểm), ngang conv2d (50.8%)
  với **ít hơn 7.6 lần tham số lõi** (37,568 so với 287,360). Chênh với conv2d 0.3 điểm, 1 seed → coi như ngang nhau.
- Val tốt nhất rơi vào epoch cuối (48.6% ở epoch 20) và train không augment chỉ 51.1% → model **chưa bão hoà**,
  train lâu hơn có thể còn tăng. Val vẫn dao động giữa các epoch (38.5–48.6% trong 5 epoch cuối).
- Phần lớn tham số và phép tính nằm ở Conv 1x1: lõi có 2,880 tham số DW so với 31,744 tham số 1x1; 2.5M MAC DW
  so với 16.8M MAC 1x1.
- Cặp hay nhầm: `beef_carpaccio → caprese_salad`, `ceviche → bruschetta` (cùng 26% lớp đúng).

### 5.2c Tốc độ trên CPU (`speed_cpu.py`)

Trên GPU, các model nhỏ này bị giới hạn bởi băng thông bộ nhớ / chi phí gọi kernel nên ít phép tính không thành
nhanh hơn tương ứng. Trên CPU — nơi phép tính là điểm nghẽn (bối cảnh MobileNet) — đo lại 3 model họ conv trong
**cùng một lần chạy** (GPU bị ẩn; Intel Xeon 2.00GHz, 4 nhân logic, TF 2.21; kernel `foodai-layers2-1212`, đo chung
với các model đợt 2 ở mục 5.4; lần đo trước ở `foodai-separable-1205b` lệch < 5%).
Model dựng lại ở **float32** (checkpoint lưu ở mixed_float16, CPU tính float16 rất chậm) rồi chép trọng số —
xác suất lệch < 3e-3 so với checkpoint gốc. Top-1 không đổi nên chỉ đo tốc độ. Dữ liệu: `results/speed_cpu.json`.

| Model | MAC/ảnh (stem + lõi) | CPU ms/ảnh (batch 1) | CPU ms/ảnh (batch 64) | GMAC/s (CPU, b=64) | GPU ms/ảnh (batch 64) |
|-------|---------------------:|---------------------:|----------------------:|-------------------:|----------------------:|
| depthwise | 6.5M (3.5M + **2.9M**) | **2.90** | **1.24** | 5.2 | **0.094** |
| separable | 22.8M (3.5M + **19.3M**) | 4.35 | 1.55 | 14.8 | 0.145 |
| conv2d | 154.5M (3.5M + **151.0M**) | 4.59 | 2.23 | 69.3 | 0.107 |

- **Trên CPU thứ tự tốc độ đúng theo số phép tính:** depthwise nhanh hơn conv2d 1.8 lần, separable nhanh hơn conv2d
  1.4 lần (batch 64). Trên GPU thì ngược lại: separable **chậm hơn** conv2d 1.35 lần — mỗi khối có 2 layer + 2 BN +
  2 ReLU (gấp đôi số lần đọc/ghi feature map) mà GPU không bị giới hạn bởi phép tính.
- **Vẫn xa tỉ lệ phép tính** (conv2d nhiều hơn 24 lần / 6.8 lần): conv2d dùng phần cứng hiệu quả nhất (~70 GMAC/s,
  dạng nhân ma trận lớn), Conv 1x1 kém hơn, depthwise kém nhất (~5 GMAC/s — ít phép tính trên mỗi byte đọc, khó
  tận dụng SIMD). Thêm nữa Stem (3.5M MAC) và BN/ReLU tốn như nhau ở mọi model.
- **Batch 1:** separable ≈ conv2d — chi phí cố định mỗi layer (separable có gấp đôi số layer) lấn át phép tính.
- Tốc độ CPU phụ thuộc máy: lần đo riêng trước đó trên kernel CPU-only (Xeon 2.20GHz, `foodai-speedcpu-1205`) cho
  depthwise 1.26 / conv2d 3.01 ms/ảnh (chênh 2.4 lần). Chỉ so sánh các model trong **cùng một lần đo**.
- Đây là CPU máy chủ, không phải điện thoại; MobileNet trên điện thoại thường chạy qua TFLite (XNNPACK) với kernel
  depthwise tối ưu riêng — chưa đo ở đây.

### 5.4 Đợt 2: bốn biến thể của Conv2D — mỗi layer hợp với việc gì?

Mỗi model **chỉ đổi đúng 1 yếu tố** so với `conv2d` (cùng Stem/Head, 5 khối, stride, số kênh 32→64→64→128→128,
cùng điều kiện train). Train + đánh giá + đo tốc độ GPU/CPU + vùng nhìn trong **cùng một kernel**
(`foodai-layers2-1212`, code `f3480cf`). Mạng sâu 18 khối chạy ở kernel riêng (`foodai-resdeep-1212`, code `d64bb04`).

| Model | Thay đổi | Top-1 test | Tham số lõi | MAC/ảnh | Vùng nhìn (90% ảnh hưởng) | GPU ms/ảnh (b=64) | CPU ms/ảnh (b=64) | Train không augment |
|-------|----------|-----------:|------------:|--------:|--------------------------:|------------------:|------------------:|--------------------:|
| conv2d (mốc) | — | 50.8% | 287,360 | 154.5M | 7.2% | 0.107 | 2.23 | 50.7% |
| grouped | `Conv2D(groups=4)` | 45.9% | 73,088 | 41.3M | 7.2% | 0.125 | 3.38 | 44.8% |
| sepconv2d | `SeparableConv2D` | **53.5%** | **36,288** | 22.8M | 7.5% | 0.105 | **1.35** | 52.9% |
| separable (5.2b) | DW → BN → ReLU → Conv 1x1 | 51.0% | 37,568 | 22.8M | — | 0.145 | 1.55 | 51.1% |
| dilated | `dilation_rate=2` (khối stride 1) | 53.2% | 287,360 | 154.5M | **20.8%** | 0.145 | 3.04 | **56.0%** |
| residual | `+ x` (Add) ở khối cùng kích thước | 44.1% | 287,360 | 154.5M | 6.5% | 0.114 | 2.31 | 44.2% |
| plain_deep | 18 khối, không nối tắt | 48.4% | 1,074,432 | — | — | 0.316† | — | 48.3% |
| residual_deep | 18 khối + nối tắt | **54.5%** | 1,074,432 | — | — | 0.354† | — | 54.7% |

† đo ở kernel khác (cùng loại GPU T4), chỉ so 2 model này với nhau. Hình: `figures/receptive_field_dot2.png`,
`figures/predictions_grid_dot2.png`, `figures/history_<model>.png`. Dữ liệu: `results/results.csv`, `results/speed_cpu.json`,
`results/visualize_summary_dot2.json`. **Tất cả chỉ 1 seed** — val dao động 5–15 điểm giữa các epoch, nên chênh lệch
dưới ~3 điểm chưa đủ để kết luận (đang chạy lặp seed).

**1. Grouped conv (`groups=4`) — tiết kiệm trên giấy, chưa nhanh trong thực tế**
- Ít hơn conv2d 3.9 lần tham số và 3.7 lần phép tính, mất 4.8 điểm (train không augment 44.8% → hơi underfit).
- **Nhưng chậm hơn conv2d** trên cả GPU (0.125 so với 0.107) lẫn CPU (3.38 so với 2.23 ms, chậm 1.5 lần): TF/cuDNN
  chưa tối ưu grouped conv cho kích thước nhỏ này, phép tính ít đi không thành thời gian ít đi.
- Không xáo kênh nên 4 nhóm không gặp nhau suốt 5 khối — đây là lý do ShuffleNet thêm channel shuffle.
- **Phù hợp khi:** mạng rất rộng (nhiều kênh, như ResNeXt) và framework/phần cứng có kernel grouped tốt; muốn
  "thang" trung gian giữa Conv2D (g=1) và Depthwise (g=C_in). Với Keras + model nhỏ: chưa đáng dùng.

**2. SeparableConv2D (layer có sẵn) — cân bằng tốt nhất giữa độ chính xác, tham số và tốc độ**
- 53.5% với 36K tham số lõi (ít hơn conv2d 7.9 lần), nhanh bằng conv2d trên GPU (0.105) và nhanh hơn 1.65 lần trên CPU.
- So với bản tự ghép `separable` (51.0%): cao hơn 2.4 điểm và **nhanh hơn trên GPU** (0.105 so với 0.145) vì mỗi khối
  chỉ có 1 BN + 1 ReLU thay vì 2 (ít lần đọc/ghi feature map). Khớp với nhận xét của bài báo Xception: bỏ phi tuyến
  giữa depthwise và 1x1 cho kết quả tốt hơn (ở đây 1 seed, cần lặp lại).
- **Phù hợp khi:** ngân sách tham số / tính toán hạn chế, chạy trên CPU / thiết bị di động (MobileNet, Xception).

**3. Dilated conv (`dilation_rate=2`) — nhìn rộng hơn mà không thêm tham số**
- Cùng tham số và phép tính với conv2d nhưng vùng nhìn hiệu dụng rộng **gần 3 lần** (20.8% so với 7.2% diện tích;
  vùng nhìn lý thuyết 71 so với 43 pixel). Trên hình thấy rõ ô vuông lớn hơn, có vân lưới do bỏ qua pixel xen giữa.
- 53.2% test (+2.4), train không augment cao nhất nhóm (56.0%) và val ổn định nhất (40.4–47.7% trong 5 epoch cuối):
  ngữ cảnh rộng hơn giúp nhận ra món ăn chiếm nhiều diện tích ảnh.
- Cái giá: chậm hơn conv2d ~1.35 lần trên cả GPU và CPU (kernel giãn kém tối ưu hơn kernel thường).
- **Phù hợp khi:** cần ngữ cảnh rộng nhưng **không muốn giảm độ phân giải** — phân vùng ảnh (DeepLab), dự đoán
  từng pixel, âm thanh (WaveNet). Phân loại ảnh thường giảm độ phân giải bằng stride là đủ.

**4. Residual (`Add`) — gần như miễn phí, lợi ích chỉ lộ ra khi mạng SÂU**
- **5 khối:** không giúp gì (44.1% so với 50.8%). Mức thấp hơn phần lớn do val dao động mạnh (26.5–41.9% trong
  5 epoch cuối, checkpoint chọn ở epoch 15); train có augment ở epoch cuối gần bằng conv2d (55.6% so với 57.1%) →
  mạng nông vốn đã dễ tối ưu, nối tắt không có gì để sửa. Cần lặp seed mới kết luận được là có kém hơn thật không.
- **18 khối (thí nghiệm riêng):** mạng thường sâu hơn lại **kém hơn** mạng 5 khối, kể cả trên tập train (48.3% so với
  50.7%) dù nhiều hơn 3.7 lần tham số → khó tối ưu ("degradation" trong bài báo ResNet). Chỉ thêm nối tắt (cùng tham
  số, cùng phép tính): **54.5%**, cao nhất trong mọi model, +6.1 điểm so với mạng thường cùng độ sâu.
- Vùng nhìn hơi hẹp hơn (6.5%): đường đi tắt qua phép cộng ngắn hơn, ảnh hưởng tập trung ở giữa hơn.
- Phép cộng gần như không tốn: GPU 0.114 so với 0.107, CPU 2.31 so với 2.23.
- **Phù hợp khi:** muốn mạng sâu (từ ~10–20 lớp trở lên) — gần như bắt buộc; nền của ResNet, MobileNetV2,
  EfficientNet, Transformer.

**Tóm tắt: mỗi layer giải quyết một vấn đề khác nhau**

| Layer | Vấn đề giải quyết | Đánh đổi | Dùng khi |
|-------|-------------------|----------|----------|
| Conv2D | Lọc không gian + trộn kênh cùng lúc | Nhiều tham số / phép tính | Mốc mặc định, GPU |
| DepthwiseConv2D | Cực ít tham số | Không trộn kênh → underfit nếu đứng một mình | Luôn đi kèm Conv 1x1 |
| SeparableConv2D | Ít tham số + vẫn trộn kênh | Kém hiệu quả trên mỗi phép tính trên GPU | CPU / di động, ngân sách hạn chế |
| Grouped Conv2D | Giảm tham số theo g, trộn kênh một phần | Kernel kém tối ưu; nhóm bị cô lập nếu không xáo kênh | Mạng rất rộng (ResNeXt), có kernel tốt |
| Dilated Conv2D | Vùng nhìn rộng, không thêm tham số, giữ độ phân giải | Chậm hơn; vân lưới | Phân vùng ảnh, dự đoán dày đặc |
| Residual (Add) | Train được mạng sâu | Gần như không | Mọi mạng sâu |
| MultiHeadAttention (trong khối Transformer) | Nhìn toàn ảnh, trọng số theo nội dung | O(N²), chậm nhất (CPU 6.8 ms/ảnh) | Cần quan hệ xa, nhiều dữ liệu |

### 5.5 Đợt 3: maxpool, se, spatialdropout, autoencoder

Kernel `foodai-layers4` (code `d3a2e59`, GPU T4, 1 seed). Mốc conv2d: 50.8% test, 0.107 ms/ảnh (đo ở kernel khác).
Tác dụng và demo của cả 12 layer: [DEMO.md](DEMO.md).

| Model | Top-1 test | Tham số lõi | ms/ảnh (batch 64) |
|---|---:|---:|---:|
| se (`Multiply`) | **55.3%** | 293,050 | 0.136 |
| maxpool | 48.4% | 287,360 | 0.148 |
| spatialdropout | 44.0% | 287,360 | 0.122 |

| Autoencoder | PSNR test | Vân Nyquist (so với ảnh thật) | MAC decoder |
|---|---:|---:|---:|
| `Conv2DTranspose` | 28.7 dB | 1.58x | 56.6M |
| `UpSampling2D` + `Conv2D` | 27.5 dB | 0.91x | 226.5M |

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
tuan01_2026-11-29_2026-12-26_layers_tensorflow/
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
