# Tuần 02 (2026-12-26 → 2027-01-01): Dilated + Depthwise, Grouped, MaxPooling

> Trạng thái: mục A **đã có kết quả** (128x128); mục B **đã có kết quả sơ bộ** (1 seed); mục C, D **đã có kết quả sơ bộ** (1 seed). Nối tiếp
> [tuần 01](../tuan01_2026-11-29_2026-12-26_layers_tensorflow/README.md).

## 0. Đang làm tới đâu (cập nhật 2027-01-01)

**Đọc phần này trước khi làm tiếp ở máy khác hoặc phiên chat mới.**

| Việc | Trạng thái |
|---|---|
| Mục A, ảnh vệ tinh 128x128 | Xong, 3 seed |
| Mục A, ảnh món ăn 128x128 | Xong, **1 seed** (quyết định không chạy thêm) |
| Mục A, 256x256 | Chưa chạy |
| Kết quả và nhận xét mục A | `results/`, `figures/`, mục "Kết quả mục A" bên dưới |
| Mục B, ảnh vệ tinh 128x128 | Xong, **1 seed**; nhận xét ở mục "Kết quả mục B" bên dưới |
| Mục B, ảnh món ăn | Chưa chạy |
| Mục C, D, cả hai bộ ảnh | Xong, **1 seed**; nhận xét ở mục "Kết quả mục C, D" |
| Thử ảnh mờ, nhiễu, thiếu sáng | Chưa làm |

**Việc tiếp theo:** thử model đã train trên ảnh mờ, nhiễu, thiếu sáng (chỉ đánh giá, không train), rồi làm slide. Model
đã train nằm trong `foodai-02cd_outputs.zip` (gồm cả model mục A), không có trên GitHub.

**Những điều đã chốt**
- "32/64" trong đề bài là **cỡ ảnh vào**, không phải số kênh.
- Mục A và B hỏi dilated và grouped có **ghép được với depthwise** không, không phải so hơn kém từng layer.
- Người làm tự chạy notebook trên Kaggle, không đẩy qua API nữa.
- Ưu tiên hình nhìn vào là hiểu. Hình chính dự kiến: A1 (vùng nhìn trên ảnh thật) và B2 (bảng kênh vào → kênh ra).
- Kết luận chắc chắn cần đủ 3 seed; kết quả 1 seed chỉ ghi là tín hiệu.

**Không có trên GitHub:** `kaggle_api.json` (chỉ cần khi đẩy qua API), dữ liệu và checkpoint.

## 1. Đề bài và câu hỏi cần trả lời

| # | Đề bài | Câu hỏi |
|---|---|---|
| A | Dilated + depthwise cho ảnh rộng (vệ tinh, tầm xa) | Ghép dilated với depthwise được không? Nhìn rộng hơn có giúp nhận diện ảnh vệ tinh không, và giúp nhiều hơn so với ảnh món ăn không? |
| B | Grouped với depthwise | Ghép grouped với depthwise được không, ghép ở đâu, và được gì so với chỉ dùng depthwise + 1x1? |
| C | MaxPooling: giảm bao nhiêu là đủ | Với từng loại ảnh, nên dừng thu nhỏ ở feature map cỡ nào? |
| D | Khi nào 32, khi nào 64 | Với từng loại ảnh, ảnh đưa vào cỡ 32x32 là đủ hay cần 64x64? |

## 2. Đã biết từ tuần 01 (Food-101, 20 lớp, ảnh 128x128, phần lớn 1 seed)

| Model | Top-1 test | Tham số khối lõi |
|---|---|---|
| conv2d | 50,8% | 287.360 |
| dilated (`dilation_rate=2`) | 53,2% | 287.360 |
| separable (depthwise + 1x1) | 51,0% | 37.568 |
| maxpool | 48,4% | 287.360 |
| grouped (`groups=4`) | 45,9% | 73.088 |
| depthwise (không 1x1) | 36,6% | 5.408 |

Các con số này chỉ là mốc tham khảo: không so trực tiếp với ảnh vệ tinh vì khác dữ liệu.

## 3. Dữ liệu

| Loại ảnh | Bộ dữ liệu | Dùng |
|---|---|---|
| Vệ tinh / chụp từ trên cao | **RESISC45** (45 lớp, 700 ảnh mỗi lớp, 256x256) | 20 lớp = 14.000 ảnh |
| Vật thể gần | Food-101 (`ethz/food101` trên Hugging Face) | 20 lớp như tuần 01; 13.500 train, 1.500 val, 5.000 test |

- Chọn RESISC45 thay vì UC Merced vì có 700 ảnh mỗi lớp so với 100. Với ít ảnh như UC Merced, tập test
  quá nhỏ nên khó phân biệt các model chênh nhau vài điểm.
- `resisc45` của tfds bắt tải tay, nên code tải bản `timm/resisc45` trên Hugging Face (chia sẵn 60/20/20).
  Với 20 lớp: khoảng 8.400 train, 2.800 val, 2.800 test.
- 20 lớp gồm 10 lớp nhận ra nhờ **vật thể** (máy bay, tàu, bể chứa...) và 10 lớp nhờ **bố cục rộng** (sân bay,
  khu dân cư, bến cảng...). Hai nhóm này do người làm tự xếp, danh sách ở `configs/config.yaml`.

- Food-101 tải bản parquet rồi lọc 20 lớp, không qua tfds (tfds phải chuẩn bị cả 101.000 ảnh, chạy rất lâu trên
  Kaggle). Val là 10% của từng lớp nên không trùng ảnh val của tuần 01; tập test cùng ảnh.

## 4. Thí nghiệm

Giữ nguyên tắc tuần 01: chỉ thay khối lõi, cùng Stem/Head, optimizer, số epoch và augmentation.
Khác tuần 01: train **60 epoch** với learning rate giảm theo cosine (tuần 01: 20 epoch, cố định). Lý do: lượt thử
ngày 2026-12-27 (ảnh vệ tinh, seed 42, 20 epoch) có val nhảy rất mạnh (`conv2d`: 68% ở epoch 16, 34% ở epoch 20),
trong khi các model chỉ chênh nhau 0,5–1,4 điểm.
Mỗi cấu hình chạy 3 seed, báo trung bình và độ lệch.

### A. Dilated + depthwise
Khối: `DepthwiseConv2D(dilation_rate=d) -> BN -> ReLU -> Conv 1x1 -> BN -> ReLU`.

| Model | dilation ở các khối stride 1 | Mục đích |
|---|---|---|
| `separable` | 1 | mốc |
| `dw_dilated2` | 2 | nhìn rộng hơn, cùng số tham số |
| `dw_dilated_mix` | tăng dần (1, 2, 3...) | xem có giảm lỗi vân lưới so với dùng một rate cố định |
| `conv2d`, `dilated` | 1 và 2 | đối chứng không depthwise |

- Keras không cho `strides > 1` cùng lúc với `dilation_rate > 1`, nên chỉ đặt dilation ở khối stride 1.
- Chạy đủ ở 128x128, sau đó chạy thêm 256x256 cho `separable` và bản dilated tốt nhất.
- `dw_dilated_mix` có vùng nhìn tối đa rộng hơn `dw_dilated2` (83 so với 71 px), nên nếu nó tốt hơn thì chưa
  tách được là do ít vân lưới hay do nhìn rộng hơn.

**Hình demo A** (cùng một ảnh vệ tinh, mỗi cột một model):
1. *Vùng nhìn trên ảnh thật:* làm sáng phần ảnh mà điểm giữa feature map cuối nhìn thấy, phần còn lại để tối.
   Người xem thấy vùng sáng rộng ra khi tăng dilation, trong khi số tham số ghi bên dưới không đổi.
2. *Vân lưới:* phóng to vùng nhìn của `dw_dilated2` và `dw_dilated_mix` để so sọc tối (pixel ít ảnh hưởng). Khung model có khối
   stride 2 xen giữa nên vân lưới có thể mờ, không rõ như khi xếp chồng các lớp dilation 2 liền nhau.
3. *Thử tầm xa:* thu nhỏ dần nội dung ảnh test (100%, 75%, 50%, 25%) như máy bay bay cao dần. Phần thừa lấp bằng ảnh soi gương,
   giống cách augmentation lấp viền, để không tạo mảng trống lạ với model. Sau đó
   vẽ đường Top-1 theo độ xa, mỗi model một đường.
4. *Theo nhóm lớp:* cột Top-1 của nhóm vật thể và nhóm bố cục rộng.

**Code và cách chạy** (từ trong thư mục này):

| File | Việc |
|---|---|
| `configs/config.yaml` | dữ liệu, dilation từng khối, seed, siêu tham số |
| `src/models/` | `depthwise_dilated.py`, `conv_dilated.py`, khung chung `common.py` chép từ tuần 01 |
| `src/data.py` | đọc 2 bộ dữ liệu, thu nhỏ nội dung ảnh để thử tầm xa |
| `src/train.py` → `src/evaluate.py` → `src/plot.py` | train → đo trên tập test → vẽ hình và bảng |
| `src/smoke.py` | chạy thử cả chuỗi bằng ảnh ngẫu nhiên |

```bash
python -m src.train --dry-run          # chỉ build model, in tham số và vùng nhìn
python -m src.smoke                    # chạy thử cả chuỗi, không cần dữ liệu
# Trên Kaggle (phải commit + push trước): 1 seed ảnh vệ tinh, xem hình trước
python kaggle/push_kernel.py --slug foodai-02a-resisc-s42 --args "--datasets resisc45 --seeds 42" --token-file ../kaggle_api.json --wait
# Chạy đủ 30 lần train
python kaggle/push_kernel.py --slug foodai-02a-full --token-file ../kaggle_api.json --wait
```

Tự chạy tay: import `kaggle/notebooks/foodai-02a.ipynb` vào Kaggle, bật GPU T4 và Internet, rồi Run All.

Bị ngắt giữa chừng: chạy lại cùng lệnh, lần đang dở train tiếp từ epoch đã xong gần nhất (`checkpoints/resume/`).
Trên Kaggle chỉ được khi file còn: bật Persistence, hoặc gắn output phiên trước vào Input.

Kết quả: `results/a_summary.md` (bảng) và `figures/a1_*.png` … `a6_*.png`.

#### Kết quả mục A (128x128, 60 epoch)

Bảng đầy đủ ở [`results/a_summary.md`](results/a_summary.md). Ảnh vệ tinh: 3 seed. Ảnh món ăn: 1 seed (seed 42).

| Model | Top-1 vệ tinh (%) | Top-1 món ăn (%) | Vùng nhìn đo được, vệ tinh (% ảnh) | Tham số lõi |
|---|---|---|---|---|
| `separable` | 75,9 ± 0,9 | 61,0 | 7,3 | 37.568 |
| `dw_dilated2` | 75,7 ± 1,1 | 58,9 | 21,1 | 37.568 |
| `dw_dilated_mix` | 76,4 ± 1,8 | 60,9 | 31,3 | 37.568 |
| `conv2d` | 81,6 ± 0,8 | 67,3 | 7,4 | 287.360 |
| `dilated` | 82,1 ± 1,0 | 64,6 | 21,5 | 287.360 |

Chênh lệch Top-1 của bản giãn so với bản không giãn (điểm):

| So sánh | Ảnh vệ tinh | Ảnh món ăn |
|---|---|---|
| `dw_dilated2` − `separable` | −0,2 ± 0,3 | −2,1 |
| `dw_dilated_mix` − `separable` | +0,4 ± 1,1 | −0,2 |
| `dilated` − `conv2d` | +0,5 ± 1,1 | −2,7 |

**Kết luận**

> Ghép dilated với depthwise được, vùng nhìn rộng gấp khoảng 3–4 lần mà không thêm tham số. Ở ảnh 128x128, việc này
> không làm tăng độ chính xác trên ảnh vệ tinh, và có dấu hiệu làm giảm trên ảnh món ăn.

- **Vệ tinh so với món ăn:** dilation hợp với ảnh vệ tinh hơn theo nghĩa ít hại hơn, không phải tăng rõ. Phía ảnh món ăn
  mới 1 seed nên đây là tín hiệu.
- **Nhóm lớp (vệ tinh):** không nhóm nào được lợi ổn định. `dilated` − `conv2d` ở nhóm vật thể qua 3 seed:
  +2,2, +0,6, −1,6.
- **Vật thể nhỏ đi (`a3`):** bản giãn không trụ tốt hơn. Ở mức 50% trên ảnh vệ tinh: `separable` 60,3%,
  `dw_dilated2` 56,1%, `dw_dilated_mix` 56,9%; `conv2d` 64,4%, `dilated` 61,0%. Đây là mô phỏng bằng cách thu nhỏ rồi
  lấp ảnh soi gương, vật thể bị lặp lại, không giống hẳn ảnh chụp từ xa.
- **Vân lưới (`a2`):** nhìn bằng mắt, bản 1-2-3 đều màu hơn bản dilation 2 một chút; không đo bằng số. Top-1 của hai
  bản trên ảnh vệ tinh chênh không đáng kể (+0,7 ± 1,2).
- **Depthwise so với Conv2D:** chênh lệch rõ nhất. Conv2D hơn khoảng 6 điểm trên cả hai bộ, tham số lõi nhiều gấp
  khoảng 7,7 lần.

**Giả thuyết cho việc dilation ít tác dụng (chưa kiểm chứng):** GlobalAveragePooling đã gom thông tin toàn ảnh; nhiều lớp
nhận ra được từ chi tiết cục bộ; dilation bỏ cách pixel. Chạy 256x256 là cách kiểm tra tiếp.

**Hình nên dùng khi trình bày:** `a1` (vùng nhìn rộng ra, tham số không đổi) và `a5` (Top-1 hai loại ảnh).

### B. Grouped + depthwise
Depthwise đã là grouped conv ở mức tối đa (số nhóm = số kênh vào), nên không chia nhóm thêm được
trong chính lớp depthwise. Chỗ ghép được là **Conv 1x1 đi sau**, nơi chứa phần lớn tham số:
`DepthwiseConv2D -> BN -> ReLU -> Conv 1x1 (groups=g) -> xáo kênh -> BN -> ReLU` (ý tưởng của ShuffleNet).

| Model | Conv 1x1 | Xáo kênh | Mục đích |
|---|---|---|---|
| `separable` | thường | không | mốc |
| `dw_group` | `groups=4` | không | xem mất bao nhiêu khi các nhóm bị cô lập |
| `dw_group_shuffle` | `groups=4` | có | xem xáo kênh có bù lại được không |
| `dw_dilated_group_shuffle` | `groups=4` | có | ghép cả ba: depthwise dilated + 1x1 chia nhóm |
| `separable_small` | thường, ít kênh hơn (19-37-37-74-74) | không | mốc cùng cỡ tham số với bản chia nhóm |
| `conv2d` | — | — | mốc Conv thường |
| `grouped`, `depthwise` | — | — | tham khảo: từng layer đứng riêng |

Mục B chạy **1 seed** (seed 42), nên chênh lệch nhỏ chỉ ghi là tín hiệu.

**Hình demo B:**
1. *Sơ đồ tô màu:* 4 nhóm kênh là 4 màu. Không xáo kênh thì màu nào ở yên màu đó; có xáo kênh thì mỗi nhóm
   ở lớp sau nhận đủ 4 màu.
2. *Bảng ảnh hưởng kênh vào → kênh ra* sau 2 khối, đo bằng gradient trên model thật: `separable` sáng toàn bảng,
   `dw_group` chỉ sáng 4 ô vuông trên đường chéo, `dw_group_shuffle` sáng lại toàn bảng.
3. *Đánh đổi:* biểu đồ điểm, trục ngang là số tham số, trục dọc là Top-1, mỗi model một điểm.

- Bản tốt hơn thì thử thêm `groups` = 2 và 8.
- Đo Top-1, tham số, MAC, thời gian trên GPU và CPU (tuần 01: grouped ít phép tính hơn nhưng không nhanh hơn).

**Code và cách chạy:** `src/models/grouped.py`, `src/evaluate_b.py` (đánh giá và vẽ `figures/b*.png`,
`results/b_summary.md`), `src/smoke_b.py`. Trên Kaggle dùng `kaggle/notebooks/foodai-02b.ipynb` (mặc định ảnh vệ tinh,
seed 42). Gắn file zip 3 seed của mục A vào Input thì `separable` và `conv2d` không phải train lại.

#### Kết quả mục B (ảnh vệ tinh, 128x128, 60 epoch, 1 seed)

Bảng đầy đủ (MAC, thời gian GPU/CPU) ở [`results/b_summary.md`](results/b_summary.md). Notebook đã chạy, còn nguyên
log từng epoch và hình: [`kaggle/notebooks/ket_qua_muc_B_resisc45_1seed.ipynb`](kaggle/notebooks/ket_qua_muc_B_resisc45_1seed.ipynb)
(chạy ở commit `5a8c14e`). Model đã train và file số liệu chi tiết không giữ được, muốn đánh giá lại thì phải train lại.

| Model | Top-1 test (%) | Tham số lõi | Cặp kênh có liên hệ (%) | CPU (ms/ảnh) |
|---|---|---|---|---|
| `conv2d` | 81,0 | 287.360 | 100 | 4,3 |
| `grouped` | 73,7 | 73.088 | 25 | 6,2 |
| `separable` | 73,4 | 37.568 | 100 | 4,3 |
| `separable_small` | 68,4 | 14.445 | 100 | 3,6 |
| `dw_dilated_group_shuffle` | 67,1 | 13.760 | 100 | 6,7 |
| `dw_group_shuffle` | 66,8 | 13.760 | 100 | 6,5 |
| `dw_group` | 65,1 | 13.760 | 25 | 5,4 |
| `depthwise` | 57,3 | 5.408 | 3 | 2,8 |

**Mức dao động:** `separable` seed 42 được 76,5% ở mục A nhưng 73,4% ở lần này, cùng code train và cùng config
(`deterministic: false`). Vì vậy chênh lệch khoảng 3 điểm trở xuống trong bảng trên **chưa kết luận được**.

**Kết luận**

> Ghép grouped với depthwise được, ở Conv 1x1. Tham số lõi giảm từ 37.568 còn 13.760 nhưng Top-1 cũng giảm. Chưa thấy
> nó tốt hơn cách đơn giản là bớt số kênh của `separable`.

- **So cùng cỡ tham số:** `dw_group_shuffle` thấp hơn `separable_small` 1,6 điểm, `dw_group` thấp hơn 3,3 điểm. Cả hai
  nằm trong hoặc sát mức dao động.
- **Xáo kênh:** đo trên model thật, cặp kênh có liên hệ tăng từ 25% lên 100% (`b2`). Top-1 tăng 1,7 điểm, chưa đủ để
  kết luận.
- **Thêm dilation:** +0,3 điểm, không đáng kể, cùng hướng với mục A.
- **Tốc độ:** bản chia nhóm chỉ có khoảng 1/3 MAC của `separable` nhưng chạy chậm hơn trên cả GPU và CPU.
- **Đủ rõ dù 1 seed:** `conv2d` hơn `separable` 7,6 điểm với tham số lõi gấp 7,7 lần; bỏ Conv 1x1 (`depthwise`) thì
  thấp hơn `separable` 16 điểm.

**Hình nên dùng khi trình bày:** `b1` (sơ đồ xáo kênh), `b2` (bảng kênh vào → kênh ra) và `b3` (đánh đổi).

### C. MaxPooling: giảm bao nhiêu là đủ
- Ảnh vào cố định 128x128. Giữ nguyên số lớp conv và số kênh, chỉ đổi số lần pooling để feature map cuối còn 32, 16, 8 hoặc 4.
- Ở mức tốt nhất, so ba cách thu nhỏ: MaxPooling, AveragePooling, Conv stride 2.
- Chạy trên cả hai bộ dữ liệu.
- Dự đoán cần kiểm chứng: vật thể nhỏ (vệ tinh) nên giữ feature map lớn hơn; vật thể lớn chịu được giảm nhiều hơn.

### D. Cỡ ảnh vào 32 hay 64
- Cùng model, đưa ảnh vào cỡ 32, 64 và 128 (mốc) trên cả hai bộ dữ liệu, train riêng cho từng cỡ.
- Báo Top-1, thời gian/epoch và Top-1 từng lớp, để biết lớp nào chịu được 32 và lớp nào cần 64.
- Khác với C: ở D ảnh mất chi tiết **trước khi** vào model, ở C mất chi tiết **bên trong** model.
- Hình demo: cùng một ảnh ở 32, 64, 128 kèm dự đoán của model, cho lớp vật thể nhỏ và lớp bố cục rộng.

**Code và cách chạy C, D:** `src/run_cd.py` (train), `src/evaluate_cd.py` (bảng `results/c_summary.md`,
`d_summary.md`, hình `figures/c*.png`, `d*.png`), `src/smoke_cd.py`. Trên Kaggle dùng `kaggle/notebooks/foodai-02cd.ipynb`.

- Cả C và D dùng khối của `separable`, 1 seed.
- Mục C thu nhỏ trước khối 2 (feature map cuối 32), trước khối 2, 4 (16), 2, 3, 4 (8), hoặc 2, 3, 4, 5 (4). Số tham số
  giống nhau ở mọi mức, chỉ khác số phép tính. Conv stride 2 ở mức 16 chính là `separable`.
- Mức để so ba cách thu nhỏ được chọn theo **val** của MaxPooling, riêng cho từng bộ dữ liệu.

#### Kết quả mục C, D (1 seed)

Bảng đầy đủ: [`results/c_summary.md`](results/c_summary.md), [`results/d_summary.md`](results/d_summary.md) (có Top-1
từng lớp). Chạy ở commit `e3332f6`. Cùng một cấu hình chạy hai lần có thể lệch khoảng 3 điểm (xem mục B), nên chênh
nhỏ hơn thế chưa kết luận được.

**C. Thu nhỏ tới đâu (MaxPooling, ảnh 128x128, `separable`)**

| Top-1 test (%) | 32x32 | 16x16 | 8x8 | 4x4 |
|---|---|---|---|---|
| Ảnh vệ tinh | 72,3 | 74,0 | **75,9** | 74,9 |
| Ảnh món ăn | **61,8** | 60,3 | 57,5 | 57,7 |
| MAC lõi (triệu) | 39,5 | 19,3 | 10,6 | 9,8 |

- **Ảnh vệ tinh:** dừng ở 8x8. Hơn 32x32 3,6 điểm, ít phép tính hơn gần 4 lần.
- **Ảnh món ăn:** giữ 16x16 đến 32x32; xuống 8x8 mất 3–4 điểm. Mức 16 được chọn theo val (56,9% so với 56,6% của
  mức 32, sát nút), còn trên test mức 32 cao hơn.
- **Cách thu nhỏ:** MaxPooling, AveragePooling, Conv stride 2 chênh không quá 0,7 điểm.
- **Ngược với dự đoán ở kế hoạch:** ảnh vệ tinh không cần feature map lớn hơn ảnh món ăn, kể cả nhóm "vật thể"
  (69,2 / 71,0 / 74,3 / 72,1 từ 32x32 đến 4x4). Lý do chưa kiểm chứng; một khả năng là pooling sớm làm vùng nhìn
  rộng ra (41, 61, 109, 157 px).

**D. Cỡ ảnh vào (`separable`)**

| Top-1 test (%) | 32 | 64 | 128 |
|---|---|---|---|
| Ảnh vệ tinh | 63,7 | 72,6 | 76,5 |
| Ảnh món ăn | 46,0 | 53,4 | 61,0 |
| MAC lõi (triệu) | 1,2 | 4,8 | 19,3 |

- 64 hơn 32 từ 7 đến 9 điểm trên cả hai bộ.
- Ảnh vệ tinh: 64 mất khoảng 4 điểm so với 128, đổi lại ít phép tính hơn 4 lần. Ảnh món ăn mất gần 8 điểm.
- Lớp chịu được ảnh 32: `dense_residential` (92 → 95 khi lên 128), `harbor` (88 → 88). Lớp cần ảnh lớn:
  `railway_station` (37 → 72), `airport` (38 → 65), `beef_tartare` (43 → 73). Mỗi lớp chỉ vài trăm ảnh test nên số
  từng lớp dao động mạnh hơn số chung.
- `d3`: ở 32x32 gần như không thấy máy bay mà model vẫn đoán `airplane`, có thể nhờ bối cảnh (một ảnh, chưa phải
  kết luận).

**Hình nên dùng khi trình bày:** `c1` (mức và cách thu nhỏ), `d1` (cỡ ảnh), `d3` (cùng một ảnh ở ba cỡ).

### Gặp loại ảnh nào thì chọn gì

Áp dụng cho model nhỏ và dữ liệu đã thử (20 lớp, train 60 epoch).

| Lựa chọn | Ảnh vệ tinh | Ảnh món ăn | Độ chắc |
|---|---|---|---|
| Khối lõi, ưu tiên độ chính xác | `conv2d` | `conv2d` | Khá chắc |
| Khối lõi, cần nhẹ | `separable` | `separable` | Khá chắc |
| Dilation | Không cần (không tăng) | Không nên (có dấu hiệu giảm) | Món ăn 1 seed |
| Chia nhóm Conv 1x1 | Chỉ khi cần thật nhỏ | Chưa thử | 1 seed |
| Feature map cuối | 8x8 | 16x16 đến 32x32 | 1 seed |
| Cách thu nhỏ | Cách nào cũng được | Cách nào cũng được | 1 seed |
| Cỡ ảnh | 128; 64 nếu cần nhẹ | 128 | 1 seed |

Ảnh mờ, nhiễu, thiếu sáng: chưa thử.

## 5. Kết quả bàn giao
- [ ] Mỗi câu hỏi A–D: một bảng số liệu, một hình demo nhìn vào là hiểu
- [ ] Bảng "loại ảnh nào thì chọn gì" (dilation, số nhóm, mức pooling, 32/64)
- [ ] Slide

## 6. Các bước
- [x] Chốt ý nghĩa 32/64 (cỡ ảnh vào) và bộ dữ liệu (RESISC45)
- [x] Khung code, bộ đọc dữ liệu vệ tinh, code mục A
- [x] Chạy mục A trên Kaggle (128x128) và viết nhận xét
- [ ] Mục A ở 256x256
- [x] Thí nghiệm B trên ảnh vệ tinh (1 seed) và nhận xét
- [x] Thí nghiệm C, D (1 seed) và nhận xét
- [ ] Thử ảnh mờ, nhiễu, thiếu sáng
- [ ] Hình demo, bảng kết luận, slide
