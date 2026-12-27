# Tuần 02 (2026-12-26 → 2027-01-01): Dilated + Depthwise, Grouped, MaxPooling

> Trạng thái: mục A đã có code, **chưa có kết quả**; mục B, C, D mới là kế hoạch. Nối tiếp
> [tuần 01](../tuan01_2026-11-29_2026-12-26_layers_tensorflow/README.md).

## 0. Đang làm tới đâu (cập nhật 2026-12-26)

**Đọc phần này trước khi làm tiếp ở máy khác hoặc phiên chat mới.**

| Việc | Trạng thái |
|---|---|
| Code mục A | Xong. Mới chạy thử bằng ảnh ngẫu nhiên, **chưa chạy với dữ liệu thật và GPU** |
| Notebook `kaggle/notebooks/foodai-02a.ipynb` | Xong, chờ chạy tay trên Kaggle |
| Kết quả mục A | Mới có lượt thử 20 epoch (không dùng để kết luận, xem mục 4) |
| Mục B, C, D | Mới có kế hoạch, chưa có code |

**Việc tiếp theo**
1. Chạy lại notebook lượt 1 (ảnh vệ tinh, 1 seed, 60 epoch), xem hình `a6` xem val đã ổn định chưa.
2. Ổn thì chạy đủ 30 lần train, mỗi bộ dữ liệu một lượt.
3. Giải nén `foodai-02a_outputs.zip`, chép `results/` và `figures/` vào folder này, rồi viết nhận xét cho mục A.
4. Viết code mục B, C, D.

**Những điều đã chốt**
- "32/64" trong đề bài là **cỡ ảnh vào**, không phải số kênh.
- Mục A và B hỏi dilated và grouped có **ghép được với depthwise** không, không phải so hơn kém từng layer.
- Người làm tự chạy notebook trên Kaggle, không đẩy qua API nữa.
- Ưu tiên hình nhìn vào là hiểu. Hình chính dự kiến: A1 (vùng nhìn trên ảnh thật) và B2 (bảng kênh vào → kênh ra).
- 1 seed chỉ để kiểm tra code; kết luận cần đủ 3 seed.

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

Kết quả: `results/a_summary.md` (bảng) và `figures/a1_*.png` … `a5_*.png`.

### B. Grouped + depthwise
Depthwise đã là grouped conv ở mức tối đa (số nhóm = số kênh vào), nên không chia nhóm thêm được
trong chính lớp depthwise. Chỗ ghép được là **Conv 1x1 đi sau**, nơi chứa phần lớn tham số:
`DepthwiseConv2D -> BN -> ReLU -> Conv 1x1 (groups=g) -> xáo kênh -> BN -> ReLU` (ý tưởng của ShuffleNet).

| Model | Conv 1x1 | Xáo kênh | Mục đích |
|---|---|---|---|
| `separable` | thường | không | mốc |
| `dw_group` | `groups=4` | không | xem mất bao nhiêu khi các nhóm bị cô lập |
| `dw_group_shuffle` | `groups=4` | có | xem xáo kênh có bù lại được không |
| `dw_dilated_group` | `groups=4` | có | ghép cả ba: depthwise dilated + 1x1 chia nhóm |
| `grouped`, `depthwise` | — | — | đối chứng: từng layer đứng riêng |

**Hình demo B:**
1. *Sơ đồ tô màu:* 4 nhóm kênh là 4 màu. Không xáo kênh thì màu nào ở yên màu đó; có xáo kênh thì mỗi nhóm
   ở lớp sau nhận đủ 4 màu.
2. *Bảng ảnh hưởng kênh vào → kênh ra* sau 2 khối, đo bằng gradient trên model thật: `separable` sáng toàn bảng,
   `dw_group` chỉ sáng 4 ô vuông trên đường chéo, `dw_group_shuffle` sáng lại toàn bảng.
3. *Đánh đổi:* biểu đồ điểm, trục ngang là số tham số, trục dọc là Top-1, mỗi model một điểm.

- Bản tốt hơn thì thử thêm `groups` = 2 và 8.
- Đo Top-1, tham số, MAC, thời gian trên GPU và CPU (tuần 01: grouped ít phép tính hơn nhưng không nhanh hơn).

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

## 5. Kết quả bàn giao
- [ ] Mỗi câu hỏi A–D: một bảng số liệu, một hình demo nhìn vào là hiểu
- [ ] Bảng "loại ảnh nào thì chọn gì" (dilation, số nhóm, mức pooling, 32/64)
- [ ] Slide

## 6. Các bước
- [x] Chốt ý nghĩa 32/64 (cỡ ảnh vào) và bộ dữ liệu (RESISC45)
- [x] Khung code, bộ đọc dữ liệu vệ tinh, code mục A
- [ ] Chạy mục A trên Kaggle
- [ ] Thí nghiệm B, C, D
- [ ] Hình demo, bảng kết luận, slide
