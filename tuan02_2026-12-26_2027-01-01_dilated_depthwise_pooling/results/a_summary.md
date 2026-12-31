# Mục A — tổng hợp trên tập test

## Ảnh vệ tinh (RESISC45), 128x128 (2793 ảnh test, 3 seed)

| Model | Top-1 (%) | So với `separable` (điểm) | Số seed tốt hơn mốc | Vùng nhìn đo được (% ảnh) | Vùng nhìn tối đa (px) | Tham số lõi | Top-1 khi thu còn 25% | s/epoch |
|---|---|---|---|---|---|---|---|---|
| `separable` | 75,9 ± 0,9 | — | — | 7,3 | 43 | 37.568 | 34,8 | 12,8 |
| `dw_dilated2` | 75,7 ± 1,1 | -0,2 ± 0,3 | 1/3 | 21,1 | 71 | 37.568 | 31,4 | 12,9 |
| `dw_dilated_mix` | 76,4 ± 1,8 | +0,4 ± 1,1 | 2/3 | 31,3 | 83 | 37.568 | 32,7 | 12,9 |
| `conv2d` | 81,6 ± 0,8 | +5,7 ± 0,5 | 3/3 | 7,4 | 43 | 287.360 | 37,4 | 13,0 |
| `dilated` | 82,1 ± 1,0 | +6,2 ± 0,6 | 3/3 | 21,5 | 71 | 287.360 | 36,0 | 13,1 |

## Ảnh món ăn (Food-101), 128x128 (5000 ảnh test, 1 seed)

| Model | Top-1 (%) | So với `separable` (điểm) | Số seed tốt hơn mốc | Vùng nhìn đo được (% ảnh) | Vùng nhìn tối đa (px) | Tham số lõi | Top-1 khi thu còn 25% | s/epoch |
|---|---|---|---|---|---|---|---|---|
| `separable` | 61,0 ± 0,0 | — | — | 7,1 | 43 | 37.568 | 24,2 | 19,6 |
| `dw_dilated2` | 58,9 ± 0,0 | -2,1 ± 0,0 | 0/1 | 20,0 | 71 | 37.568 | 20,1 | 19,7 |
| `dw_dilated_mix` | 60,9 ± 0,0 | -0,2 ± 0,0 | 0/1 | 30,7 | 83 | 37.568 | 22,5 | 20,5 |
| `conv2d` | 67,3 ± 0,0 | +6,2 ± 0,0 | 1/1 | 7,1 | 43 | 287.360 | 24,2 | 20,3 |
| `dilated` | 64,6 ± 0,0 | +3,6 ± 0,0 | 1/1 | 20,9 | 71 | 287.360 | 19,4 | 19,7 |

Số sau dấu ± là độ lệch chuẩn giữa các seed. Ít seed nên chênh lệch nhỏ hơn hoặc xấp xỉ số này thì chưa đủ cơ sở để kết luận.
