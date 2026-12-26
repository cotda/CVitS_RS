# 12 layer: tác dụng, tình huống dùng, demo

Dựng lại hình: `python -m src.demo.maxpool` và `python -m src.demo.make_all` và `python -m src.demo.explain`.
Hình SE cần checkpoint: `python -m src.demo.se`.
Số Top-1 là trên tập test, 20 lớp, **1 seed** (chênh dưới ~3 điểm chưa đủ kết luận).

## 1. Conv2D
- **Tác dụng:** mỗi kernel đọc một vùng nhỏ trên tất cả kênh, tìm một loại đặc trưng (cạnh, màu, vân).
- **Dùng khi:** lựa chọn mặc định cho ảnh. Tốn tham số khi số kênh lớn. Top-1 50.8%.

![](figures/demo/conv2d_explain.png)

![](figures/demo/conv2d.png)

## 2. DepthwiseConv2D
- **Tác dụng:** lọc không gian riêng từng kênh, không trộn kênh.
- **Dùng khi:** cần rất ít tham số, và luôn đi kèm Conv 1x1. Đứng một mình thì yếu (36.6%).

![](figures/demo/depthwise_explain.png)

![](figures/demo/depthwise.png)

## 3. MultiHeadAttention
- **Tác dụng:** mỗi vị trí tự tính trọng số để lấy thông tin từ mọi vị trí khác.
- **Dùng khi:** cần quan hệ giữa các vùng xa nhau. Chi phí tăng theo bình phương số token. 48.7% (cả khối Transformer).

![](figures/demo/attention_explain.png)

![](figures/demo/attention.png)

## 4. Grouped convolution — `Conv2D(groups=4)`
- **Tác dụng:** chia kênh thành nhóm, chỉ trộn trong cùng nhóm.
- **Dùng khi:** mạng rất rộng và phần cứng hỗ trợ tốt. Ở đây ít tham số hơn nhưng không nhanh hơn (45.9%).

![](figures/demo/grouped_explain.png)

![](figures/demo/grouped.png)

## 5. SeparableConv2D
- **Tác dụng:** depthwise rồi Conv 1x1 trong một layer.
- **Dùng khi:** ngân sách tham số hạn chế, chạy CPU / di động. 53.5%.

![](figures/demo/separable_explain.png)

![](figures/demo/separable.png)

## 6. Dilated convolution — `dilation_rate=2`
- **Tác dụng:** kernel chừa khoảng trống nên nhìn rộng hơn với cùng số tham số.
- **Dùng khi:** cần ngữ cảnh rộng mà giữ độ phân giải (phân vùng ảnh). Chậm hơn conv thường. 53.2%.
- Khung trong hình là vùng nhìn **lý thuyết** của một chồng lớp stride 1.

![](figures/demo/dilated_explain.png)

![](figures/demo/dilated.png)

## 7. Add (residual)
- **Tác dụng:** cộng đầu vào vào đầu ra của khối, giúp mạng sâu dễ train.
- **Dùng khi:** mạng sâu. Mạng 5 khối không được lợi (44.1% so với 50.8%); 18 khối thì 54.5% so với 48.4%.

![](figures/demo/residual_explain.png)

![](figures/demo/residual.png)

## 8. MaxPooling2D
- **Tác dụng:** giảm kích thước, giữ giá trị lớn nhất mỗi ô 2x2, không có tham số.
- **Dùng khi:** chỉ cần biết đặc trưng có xuất hiện; không hợp khi cần vị trí chính xác từng pixel.
- **Số liệu:** 48.4% so với 50.8% khi thu nhỏ bằng conv stride 2 (chưa đủ để kết luận).

![](figures/demo/maxpool.png)

## 9. Conv2DTranspose
- **Tác dụng:** phóng to feature map bằng kernel học được.
- **Dùng khi:** cần sinh lại ảnh hoặc bản đồ độ phân giải cao (autoencoder, phân vùng). Dễ sinh vân bàn cờ.
- **Số liệu (autoencoder):** PSNR 28.7 dB so với 27.5 dB của UpSampling2D + Conv2D; vân lặp chu kỳ 2 pixel
  1.58 lần ảnh thật (UpSampling: 0.91). Hình đầu là cơ chế, hình sau là ảnh tái tạo từ model đã train.

![](figures/demo/conv2dtranspose.png)

![](figures/ae_reconstructions.png)

## 10. UpSampling2D
- **Tác dụng:** phóng to bằng cách lặp pixel hoặc nội suy, không có tham số.
- **Dùng khi:** muốn phóng to đơn giản, thường kèm Conv2D phía sau để học.

![](figures/demo/upsampling.png)

## 11. Multiply (Squeeze-and-Excitation)
- **Tác dụng:** tính một trọng số cho mỗi kênh rồi nhân vào, tăng kênh quan trọng và giảm kênh ít ích.
- **Dùng khi:** muốn tăng độ chính xác của mạng conv với ít tham số thêm (EfficientNet dùng).
- **Số liệu:** 55.3% so với 50.8% của conv2d, thêm ~5.700 tham số.

![](figures/demo/se_explain.png)

![](figures/demo/se.png)

## 12. SpatialDropout2D
- **Tác dụng:** khi train, tắt nguyên kênh để model không phụ thuộc vào một đặc trưng; khi suy luận không làm gì.
- **Dùng khi:** mạng conv bị overfit. Dropout thường kém hiệu quả ở đây vì các pixel cạnh nhau gần giống nhau.
- **Số liệu:** 44.0% so với 50.8% — trong 20 epoch model chưa học đủ, muốn kết luận cần train lâu hơn.
- Hình minh hoạ cách layer tắt kênh (kernel đặt sẵn).

![](figures/demo/spatialdropout_explain.png)

![](figures/demo/spatialdropout.png)
