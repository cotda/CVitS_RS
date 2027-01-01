# Mục D — cỡ ảnh vào (tập test)

1 seed, model `separable`.

## Ảnh vệ tinh (RESISC45)

| Cỡ ảnh | Top-1 (%) | Nhóm vật thể | Nhóm bố cục | MAC lõi (triệu) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |
|---|---|---|---|---|---|---|---|
| 32x32 | 63,7 ± 0,0 | 61,4 | 66,9 | 1,2 | 1,9 | 1,1 | 1,3 |
| 64x64 | 72,6 ± 0,0 | 69,0 | 76,8 | 4,8 | 1,8 | 1,6 | 3,4 |
| 128x128 | 76,5 ± 0,0 | 73,0 | 80,2 | 19,3 | 1,8 | 4,5 | 12,9 |

| Lớp | 32 | 64 | 128 |
|---|---|---|---|
| airplane | 62,7 | 79,9 | 79,3 |
| baseball_diamond | 74,8 | 83,7 | 78,9 |
| basketball_court | 45,5 | 47,0 | 72,4 |
| bridge | 64,3 | 79,3 | 72,9 |
| church | 61,5 | 65,0 | 69,2 |
| intersection | 61,5 | 72,3 | 76,9 |
| roundabout | 41,0 | 52,2 | 55,2 |
| ship | 66,7 | 74,8 | 82,2 |
| storage_tank | 74,5 | 64,2 | 65,7 |
| tennis_court | 61,1 | 71,5 | 77,8 |
| airport | 38,3 | 52,5 | 64,8 |
| commercial_area | 66,4 | 57,9 | 55,7 |
| dense_residential | 91,7 | 91,0 | 95,1 |
| golf_course | 87,7 | 93,4 | 78,7 |
| harbor | 88,0 | 93,0 | 88,0 |
| industrial_area | 62,9 | 72,1 | 77,1 |
| parking_lot | 64,4 | 81,5 | 88,1 |
| railway_station | 37,0 | 64,9 | 72,1 |
| rectangular_farmland | 70,4 | 85,2 | 92,6 |
| sparse_residential | 62,3 | 76,2 | 89,2 |

## Ảnh món ăn (Food-101)

| Cỡ ảnh | Top-1 (%) | Nhóm vật thể | Nhóm bố cục | MAC lõi (triệu) | GPU (ms/ảnh) | CPU (ms/ảnh) | s/epoch |
|---|---|---|---|---|---|---|---|
| 32x32 | 46,0 ± 0,0 | — | — | 1,2 | 1,8 | 1,1 | 1,9 |
| 64x64 | 53,4 ± 0,0 | — | — | 4,8 | 1,8 | 1,6 | 5,2 |
| 128x128 | 61,0 ± 0,0 | — | — | 19,3 | 1,8 | 4,4 | 19,6 |

| Lớp | 32 | 64 | 128 |
|---|---|---|---|
| apple_pie | 14,4 | 25,2 | 26,8 |
| baby_back_ribs | 65,6 | 74,4 | 78,8 |
| baklava | 46,4 | 44,0 | 68,0 |
| beef_carpaccio | 75,6 | 71,2 | 75,6 |
| beef_tartare | 42,8 | 56,4 | 72,8 |
| beet_salad | 53,6 | 66,4 | 69,2 |
| beignets | 64,4 | 61,6 | 78,8 |
| bibimbap | 69,2 | 77,2 | 88,0 |
| bread_pudding | 22,8 | 30,0 | 30,4 |
| breakfast_burrito | 22,4 | 29,6 | 33,2 |
| bruschetta | 41,6 | 54,0 | 52,4 |
| caesar_salad | 70,4 | 79,6 | 79,2 |
| cannoli | 38,0 | 51,6 | 60,4 |
| caprese_salad | 51,6 | 55,2 | 57,2 |
| carrot_cake | 48,4 | 55,2 | 67,6 |
| ceviche | 22,8 | 32,8 | 39,2 |
| cheesecake | 48,4 | 57,2 | 63,6 |
| cheese_plate | 37,6 | 38,4 | 55,2 |
| chicken_curry | 50,0 | 58,8 | 61,6 |
| chicken_quesadilla | 33,6 | 48,8 | 62,4 |
