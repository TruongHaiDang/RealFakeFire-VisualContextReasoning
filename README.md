# RealFakeFire-VisualContextReasoning
Real and fake fire detection using visual context reasoning, semantic relationship learning, and token generation.

If you are training on vast.ai machine

```bash
sudo apt-get update && sudo apt-get install -y libxcb1 libgl1 libglib2.0-0
```

Huấn luyện A-caption bằng `python train.py train`. Xem [hướng dẫn chuẩn bị dữ liệu, đánh giá và dự đoán](modules/README.md).

### Phân loại từng vùng lửa

`python create_dataset.py` tạo lại `dataset/embeddings.json` từ các cặp mô tả tiếng Anh tổng hợp bằng MiniLM. Lệnh này ghi đè file cùng tên. Không cần ảnh để tạo các mẫu này. Các biến thể trong cùng nhóm dùng chung split.

`python train.py train` ưu tiên file trên khi có, chỉ fit Logistic Regression với C = 0.1. Dùng `--embeddings models/experiments/a_caption/embeddings.json` để chọn lại dữ liệu toàn ảnh. Báo cáo `synthetic_test.json` chỉ đo phân loại văn bản.

`python train.py predict --image photo.jpg` dùng checkpoint mới nhất. Với checkpoint nhị phân, YOLO lớp 0 xác định từng vùng, Qwen mô tả vùng đánh dấu trong toàn cảnh, MiniLM và Logistic Regression phân loại REAL/FAKE. Kết quả `bbox_xyxy` là [trái, trên, phải, dưới] theo pixel ảnh gốc. `detector_confidence` là điểm YOLO. Danh sách rỗng khi không có vùng được giữ lại.

Chạy webcam bằng `python inference.py` hoặc chọn camera khác bằng `python inference.py --camera 1`. Box vàng (...) đang chờ phân loại, đỏ REAL, xanh dương FAKE. YOLO chạy trên CPU và Qwen xử lý lần lượt từng vùng ở luồng nền. Nhãn có độ trễ. Giữ ngọn lửa trong khung hình đến khi có nhãn. Nhấn Q hoặc Esc để thoát.

### Kiểm tra khả năng phân biệt ngữ cảnh

Chạy `python test/context_check.py` sau khi train để đánh giá checkpoint mới nhất trên 12 cặp caption ngoài tập train. Mỗi cặp gồm một cảnh cháy tại chỗ và một hình ảnh hoặc hiệu ứng mô phỏng. Báo cáo `context_check.json` ghi từng dự đoán và số cặp đúng cả hai vế. Kiểm tra này chỉ đánh giá MiniLM và Logistic Regression. Hai video demo đã dùng để chỉnh prompt nên không dùng làm bằng chứng về độ chính xác trên camera mới.
