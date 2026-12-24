# RealFakeFire-VisualContextReasoning

Dự án nghiên cứu cách phân biệt **lửa đang cháy tại nơi camera quan sát** (`REAL`) với **hình ảnh hoặc hiệu ứng mô phỏng lửa** (`FAKE`). Mỗi vùng nghi có lửa được phân loại riêng, nên một ảnh có thể chứa cả hai nhãn.

## Vì sao cần nhìn cả khung hình?

Khi một người bật quẹt trước camera và khi người đó đưa điện thoại đang phát video bật quẹt lên trước camera, cả hai vùng lửa đều có thể trông giống nhau. Nếu chỉ cắt sát ngọn lửa, mô hình có thể mất dấu hiệu quan trọng nhất là viền màn hình bao quanh cả ngọn lửa và chiếc quẹt.

Việc nhìn thấy điện thoại cũng chưa đủ để kết luận. Một chiếc quẹt đang cháy **bên cạnh** điện thoại vẫn là lửa thật. Vì vậy, giải pháp giữ nguyên toàn cảnh và yêu cầu mô hình mô tả quan hệ giữa ngọn lửa, nguồn cháy và vật đang hiển thị hình ảnh.

## Giải pháp hoạt động thế nào?

![Sơ đồ phân loại lửa thật và lửa giả theo ngữ cảnh](model-architecture.png)

1. **YOLO** tìm vùng nghi có lửa (lớp 0). Mỗi lần xử lý một vùng, chương trình vẽ khung xanh lá lên bản sao của toàn ảnh.
2. **Qwen3-VL-2B-Instruct** nhìn toàn ảnh và mô tả vùng được đánh dấu bằng một cụm tiếng Anh ngắn. Nếu ngọn lửa nằm trong màn hình, bản in, hình chiếu hoặc hiệu ứng, lời nhắc yêu cầu nêu phương tiện đó trước. Chương trình bỏ qua mô tả rỗng hoặc `No visible flame.`.
3. **all-MiniLM-L6-v2** chuyển mô tả thành vector 384 chiều. **Logistic Regression** dùng vector này để chọn `REAL` hoặc `FAKE`.

Ví dụ minh hoạ cho cùng một nguồn lửa, với nhãn mong muốn như sau.

| Mô tả | Nhãn |
| --- | --- |
| A lighter burning beside a phone. | REAL |
| A phone screen showing a burning lighter. | FAKE |

Việc tách bước mô tả khỏi bước phân loại giúp kiểm tra từng lỗi. Nếu Qwen bỏ sót màn hình, bộ phân loại chỉ nhận được câu mô tả chiếc quẹt. Nếu câu đã mô tả đúng màn hình mà nhãn vẫn sai, có thể kiểm tra riêng bộ phân loại bằng `--caption`.

Dự án chỉ huấn luyện Logistic Regression (C = 0.1). Các mô hình còn lại dùng trọng số có sẵn. [create_dataset.py](create_dataset.py) tạo các cặp mô tả tổng hợp và giữ biến thể cùng nhóm trong cùng một tập để hạn chế trùng lặp giữa train, validation và test.

## Cài đặt

Môi trường đã thử là Python 3.14 trên macOS. Chạy các lệnh từ thư mục gốc dự án. Trên Ubuntu thiếu thư viện đồ hoạ cho OpenCV, chạy `sudo apt-get update && sudo apt-get install -y libxcb1 libgl1 libglib2.0-0`.

```bash
git clone https://github.com/TruongHaiDang/RealFakeFire-VisualContextReasoning.git
cd RealFakeFire-VisualContextReasoning
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Trên Windows PowerShell, tạo môi trường bằng `py -3.14 -m venv .venv` và kích hoạt bằng `.venv\Scripts\Activate.ps1` trước khi chạy lệnh pip.

### Chạy thử bằng văn bản

Không cần ảnh, webcam hay GPU. Lần đầu cần Internet để tải MiniLM. Lệnh đầu tạo lại và ghi đè `dataset/embeddings.json`.

```bash
python create_dataset.py
python train.py train
python train.py predict --caption "A phone screen shows a candle flame."
```

Ví dụ trên cho kết quả `FAKE` trong lần chạy thử. Checkpoint nằm ở `models/experiments/a_caption/<run>/pipeline.joblib`. Lệnh dự đoán mặc định dùng lần huấn luyện mới nhất.

### Chạy trên ảnh hoặc webcam

Sau khi huấn luyện ở bước trên, tải các trọng số còn thiếu vào `models/`. Dành khoảng 5 GB ổ đĩa cho trọng số. Script lấy [YOLO fire-smoke R3E6](https://github.com/Supakorn289/fire-smoke-detection-r3e6/releases/tag/v1.0.0-r3e6) và kiểm tra SHA-256, tải [Qwen](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) và [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) từ Hugging Face.

```bash
python download_models.py
```

Thay `photo.jpg` bằng đường dẫn ảnh của bạn.

```bash
python train.py predict --image photo.jpg
```

Trong `detections`, mỗi vùng có toạ độ pixel `bbox_xyxy` theo thứ tự trái, trên, phải, dưới. `detector_confidence` là điểm phát hiện của YOLO. `caption` là mô tả Qwen. `scores` là điểm quyết định của bộ phân loại, không phải xác suất. Danh sách rỗng nghĩa là không có vùng được giữ lại.

```bash
python inference.py
```

Webcam cần quyền camera và màn hình đồ hoạ. Dùng `--camera 1` để đổi camera. YOLO chạy trên CPU, Qwen ưu tiên CUDA rồi MPS rồi CPU. Khung vàng đang chờ xử lý, đỏ là REAL, xanh dương là FAKE. Qwen xử lý lần lượt từng vùng nên nhãn có độ trễ. Nhấn Q hoặc Esc để thoát.

## Kiểm thử và giới hạn

```bash
python -m unittest modules.test_caption modules.test_dataset
python test/context_check.py
```

Lệnh thứ hai cần checkpoint đã huấn luyện. Nó kiểm tra 12 cặp mô tả và đếm số cặp đúng cả hai vế. Xem `context_check.json` và `synthetic_test.json` trong `reports/experiments/a_caption/<run>/` của lần huấn luyện.

Các phép đo trên văn bản không đánh giá khả năng phát hiện của YOLO hay chất lượng mô tả của Qwen. Webcam ghép vùng giữa các khung hình để hiển thị nhãn, còn mỗi dự đoán chỉ dựa trên một ảnh. Khi màn hình chiếm trọn khung hình hoặc bị che viền, ảnh có thể thiếu thông tin để phân biệt. Không dùng kết quả này làm căn cứ duy nhất để loại trừ nguy cơ cháy.

[Thí nghiệm phân loại toàn ảnh](modules/README.md) dùng bộ ảnh và manifest riêng, không cần cho quy trình trên. Nếu đã huấn luyện toàn ảnh, chạy lại `python train.py train --embeddings dataset/embeddings.json` để quay về phân loại từng vùng.
