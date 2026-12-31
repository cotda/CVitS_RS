# Mục B — tổng hợp trên tập test

## Ảnh vệ tinh (RESISC45), 128x128 (2793 ảnh test, 1 seed)

| Model | Top-1 (%) | Tham số lõi | MAC lõi (triệu) | Cặp kênh có liên hệ (%) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |
|---|---|---|---|---|---|---|---|
| `conv2d` | 81,0 ± 0,0 | 287.360 | 151,0 | 100,0 | 1,4 | 4,3 | 12,8 |
| `separable` | 73,4 ± 0,0 | 37.568 | 19,3 | 100,0 | 1,7 | 4,3 | 12,5 |
| `separable_small` | 68,4 ± 0,0 | 14.445 | 8,7 | 100,0 | 1,7 | 3,6 | 12,5 |
| `dw_group` | 65,1 ± 0,0 | 13.760 | 6,7 | 25,0 | 2,3 | 5,4 | 12,8 |
| `dw_group_shuffle` | 66,8 ± 0,0 | 13.760 | 6,7 | 100,0 | 2,3 | 6,5 | 12,8 |
| `dw_dilated_group_shuffle` | 67,1 ± 0,0 | 13.760 | 6,7 | 100,0 | 2,3 | 6,7 | 12,9 |
| `grouped` | 73,7 ± 0,0 | 73.088 | 37,7 | 25,0 | 1,8 | 6,2 | 13,1 |
| `depthwise` | 57,3 ± 0,0 | 5.408 | 2,9 | 3,1 | 1,3 | 2,8 | 12,5 |

Ít seed thì chênh lệch nhỏ (1–2 điểm) chưa đủ để kết luận.
