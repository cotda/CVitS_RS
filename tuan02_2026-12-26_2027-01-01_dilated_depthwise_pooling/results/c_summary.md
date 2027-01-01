# Mục C — mức pooling (tập test)

1 seed. Mức được chọn theo val, không theo test.

## Ảnh vệ tinh (RESISC45)

| Feature map cuối (MaxPooling) | Top-1 (%) | Nhóm vật thể | Nhóm bố cục | MAC lõi (triệu) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |
|---|---|---|---|---|---|---|---|
| 32x32 | 72,3 ± 0,0 | 69,2 | 75,7 | 39,5 | 1,8 | 5,6 | 12,5 |
| 16x16 | 74,0 ± 0,0 | 71,0 | 77,5 | 19,3 | 1,8 | 4,3 | 12,4 |
| 8x8 | 75,9 ± 0,0 | 74,3 | 78,0 | 10,6 | 1,9 | 3,4 | 12,4 |
| 4x4 | 74,9 ± 0,0 | 72,1 | 78,0 | 9,8 | 2,0 | 3,3 | 12,4 |

| Cách thu nhỏ, ở 8x8 | Top-1 (%) | Nhóm vật thể | Nhóm bố cục | MAC lõi (triệu) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |
|---|---|---|---|---|---|---|---|
| MaxPooling | 75,9 ± 0,0 | 74,3 | 78,0 | 10,6 | 1,9 | 3,4 | 12,4 |
| AveragePooling | 76,3 ± 0,0 | 73,9 | 79,3 | 10,6 | 1,9 | 3,6 | 12,1 |
| Conv stride 2 | 75,9 ± 0,0 | 73,3 | 79,1 | 10,6 | 1,8 | 3,4 | 12,1 |

## Ảnh món ăn (Food-101)

| Feature map cuối (MaxPooling) | Top-1 (%) | Nhóm vật thể | Nhóm bố cục | MAC lõi (triệu) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |
|---|---|---|---|---|---|---|---|
| 32x32 | 61,8 ± 0,0 | — | — | 39,5 | 1,8 | 5,5 | 19,5 |
| 16x16 | 60,3 ± 0,0 | — | — | 19,3 | 2,0 | 4,4 | 19,2 |
| 8x8 | 57,5 ± 0,0 | — | — | 10,6 | 1,9 | 3,5 | 19,0 |
| 4x4 | 57,7 ± 0,0 | — | — | 9,8 | 1,9 | 3,4 | 19,0 |

| Cách thu nhỏ, ở 16x16 | Top-1 (%) | Nhóm vật thể | Nhóm bố cục | MAC lõi (triệu) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |
|---|---|---|---|---|---|---|---|
| MaxPooling | 60,3 ± 0,0 | — | — | 19,3 | 2,0 | 4,4 | 19,2 |
| AveragePooling | 61,0 ± 0,0 | — | — | 19,3 | 1,8 | 4,5 | 19,1 |
| Conv stride 2 | 61,0 ± 0,0 | — | — | 19,3 | 1,8 | 4,5 | 19,6 |
