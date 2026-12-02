# Báo cáo Day 18
Mã số:2A202603036

Link fork GitHub:https://github.com/tungsw-IT/K5-L2-DAY18--HaThanhTung-2A202603036-DomainGapAugmentation

Nơi train và thiết bị (CPU/GPU): Kaggle, GPU NVIDIA Tesla T4.

## 1. Dữ liệu và rà nhãn

Tôi rà nhãn 24 ảnh test thật và 30 ảnh train thật. Ở tập test, tôi giữ nguyên 125 box, chỉnh 3, thêm 6 và xóa 15; bộ nhãn gồm 110 car và 24 person. Ở tập train, tôi giữ nguyên 147 box, chỉnh 2, thêm 12 và xóa 28; bộ nhãn gồm 144 car và 17 person. Các số liệu được lấy từ lệnh labels khi đối chiếu với nhãn gán sẵn.

Các lỗi gán nhãn gồm bỏ sót vật thể, gán thừa và box chưa sát phần nhìn thấy. Trong ảnh r050.jpg thuộc tập train, tôi xóa hai box car trên phần nắp xe ở mép dưới ảnh và bổ sung box cho ô tô nhỏ phía bên phải đường. Trong ảnh r057.jpg, tôi bổ sung một box person ở vỉa hè bên phải. Trong ảnh r069.jpg, tôi xóa box car gán vào phần nắp xe ở mép dưới.

Trường hợp khó quyết định là nhóm người đứng sát nhau trong ảnh r058.jpg. Các box chồng lấn khiến việc xác định ranh giới từng người khó hơn. Tôi kiểm tra từng box và điều chỉnh theo phần cơ thể nhìn thấy, tránh để một box bao sang người bên cạnh. Tôi lưu nhãn dưới dạng XML và dùng lệnh labels để xuất dữ liệu YOLO phục vụ huấn luyện và đánh giá.
## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50):61.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 43.3 | 58.6 | 28.0 | 88.7 |
| synth_only | 38.7 | 51.1 | 26.3 | 100.0 |

Baseline real_only đạt 43.3 AP50 trên ảnh thật, cao hơn synth_only 4.6 điểm. Với synth_only, domain gap được tính bằng 100.0 − 38.7 = 61.3 điểm AP50. Khoảng cách lớn cho thấy model đạt kết quả tốt trên tập ảnh mô phỏng nhưng khả năng phát hiện trên ảnh thật còn hạn chế. Ở cả hai baseline, AP50 person thấp hơn AP50 car.

Trong results/synth_only_misses.jpg, ảnh r032.jpg ở hàng giữa, bên trái có nhiều vật thể được đánh dấu bằng khung đỏ, gồm ô tô nhỏ phía xa và người trên vỉa hè. Ô tô ở giữa đường được đánh dấu xanh, cho thấy model phát hiện được một số vật thể nhưng vẫn bỏ sót các trường hợp khó nhìn.

Ảnh thật trong bài có bóng cây và ánh sáng không đồng đều, trong khi ảnh mô phỏng có bề ngoài và cách thể hiện ánh sáng khác ảnh thật.

Qua ảnh minh họa, model còn bỏ sót người và ô tô nhỏ ở xa, đặc biệt trong vùng tối hoặc bị che khuất. AP50 person thấp ở cả hai baseline cho thấy phát hiện người là hạn chế rõ của mô hình. Kết quả synth_only đạt 100.0 AP50 trên ảnh mô phỏng nhưng chỉ đạt 38.7 trên ảnh thật, cho thấy huấn luyện chỉ bằng synthetic chưa đáp ứng tốt tập ảnh thật của bài lab.
## 3. Quá trình thử nghiệm
Các lượt dùng seed 0, iterations 400, imgsz 480 và freeze 10. Tôi lấy mẫu synthetic theo seed, không lọc theo thời tiết hoặc danh sách loại ảnh và không dùng augmentation offline.
- thu1: Trộn 30 ảnh thật với 200 ảnh synthetic để kiểm tra lợi ích của dữ liệu mô phỏng. AP50 thật đạt 53.8, tăng 10.5 điểm so với baseline. Tôi tiếp tục thử giảm synthetic.
- thu2: Giảm synthetic xuống 100 ảnh, giữ nguyên các mục khác. AP50 thật giảm còn 46.2. Tôi dùng cấu hình này làm mốc để thử lật ngang.
- thu3: Thêm fliplr = 0.5 vào thu2. AP50 thật tăng lên 57.3, person đạt 46.3. Tôi giữ lật ngang để thử kết hợp mosaic.
- thu4: Thêm mosaic = 0.5 vào thu3. AP50 thật giảm còn 53.2, cho thấy mosaic chưa giúp cải thiện trong lượt này.
- thu5: Tăng real từ 1 lên 3 trên thu4 để model gặp ảnh thật thường xuyên hơn. AP50 thật giảm còn 47.9, nên tôi chọn thu3 thay vì tăng lặp ảnh thật.

Trong results/thu3_batch.jpg, ảnh r046.jpg được lật ngang và box vẫn đi theo vị trí xe. Trong results/thu4_batch.jpg, mosaic tạo các đường nối và cắt một số vật thể ở mép ghép; các box hiển thị vẫn bám vào phần vật thể tương ứng. Thu3 đạt kết quả cao nhất trong các lượt đã thử.
## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 43.3 | 58.6 | 28.0 | 50.7 | 67.3 | 88.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 38.7 | 51.1 | 26.3 | 34.3 | 83.6 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 57.3 | 68.3 | 46.3 | 58.2 | 75.0 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 53.8 | 71.4 | 36.1 | 60.4 | 74.3 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 53.2 | 68.0 | 38.5 | 61.2 | 73.9 | 100.0 |
| thu5 | 90+100+0 | 400 | 480 | 10 | 47.9 | 67.9 | 27.9 | 56.7 | 69.7 | 98.1 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 46.2 | 66.4 | 26.1 | 57.5 | 74.8 | 98.1 |

Tôi chọn thu3, gồm 30 ảnh thật, 100 ảnh synthetic và lật ngang với xác suất 0.5. Cấu hình dùng iterations 400, imgsz 480 và freeze 10, đạt 57.3 AP50 trên ảnh thật, tăng 14.0 điểm so với real_only. AP50 person đạt 46.3, tăng 18.3 điểm so với baseline nhưng vẫn thấp hơn AP50 car là 68.3.

Trong các lượt đã thử, kết hợp dữ liệu thật với synthetic và lật ngang cho kết quả tốt nhất. Thêm mosaic hoặc tăng số lần lặp ảnh thật chưa mang lại cải thiện. Tuy nhiên, tôi dùng cùng 24 ảnh thật để so sánh nhiều cấu hình nên kết quả có thể thiên về tập này. Cần đánh giá trên tập ảnh riêng để xác nhận khả năng tổng quát hóa.

    
