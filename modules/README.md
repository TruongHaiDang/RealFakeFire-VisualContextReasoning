# A-caption — bộ phân loại từ caption

Đã có `models/experiments/a_caption/embeddings.json` thì chỉ cần chạy `.venv/bin/python train.py train`. Giữ file này để train lại mà không cần ảnh, Qwen hay MiniLM. Dùng `--embeddings PATH` để chọn file khác.

Chạy tại thư mục gốc với Python 3.14 và môi trường riêng cho nghiên cứu. Đặt checkpoint Qwen3-VL-2B-Instruct đầy đủ trong `models/Qwen3-VL-2B-Instruct/`. MiniLM tải lần đầu vào `models/all-MiniLM-L6-v2/`. Lệnh predict với caption có sẵn không cần Qwen. Inference bằng A-caption dùng lệnh `train.py predict`.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py audit
.venv/bin/python train.py extract
.venv/bin/python train.py train
.venv/bin/python train.py evaluate
.venv/bin/python train.py diagnose
.venv/bin/python train.py predict --caption "No visible flame."
.venv/bin/python train.py predict --image dataset/real/0099_jpg.rf.15f607a07016c576db332a4ecac4ed34.jpg
.venv/bin/python -m unittest modules.test_caption
```

## Dữ liệu

Nếu chưa có `dataset/frame_manifest.jsonl`, audit kiểm tra và sao chép `modules/pilot.jsonl` sau khi kiểm tra ảnh gốc trong dataset. Bộ thử gồm 42 ảnh được duyệt trực quan, chọn một biến thể mỗi tên nguồn. Tên nguồn chỉ là đại diện, chưa xác minh được quan hệ giữa mọi ảnh trên Internet. Dữ liệu ảnh không nằm trong Git. Không tự suy ra nhãn từ vùng YOLO. Audit xuất danh sách chờ duyệt từ manifest vùng và review cũ.

Để mở rộng, dùng `--manifest path/to/frames.jsonl`. Mỗi dòng theo schema của pilot, path tương đối với dataset. Gán cùng source_group cho mọi ảnh của một sự kiện, kể cả bản phát lại. Giữ split hợp lệ hoặc chia theo nhóm nguồn với seed 42 trước khi chạy. Mọi split phải có REAL và FAKE, thêm NO_FIRE nếu đủ cả ba split. REAL ưu tiên khi có cả lửa thật và hình ảnh lửa. FAKE chỉ có hình ảnh hoặc hiệu ứng lửa. NO_FIRE không thấy cả hai. Loại mẫu chưa rõ, ảnh ghép, ảnh che và clip webcam chẩn đoán khỏi tập đánh giá chính.

## Cách chạy

- `--limit 1` lấy một ảnh mỗi lớp mỗi split để thử. Dùng cùng giới hạn khi evaluate. `--device auto` ưu tiên CUDA, MPS rồi CPU cho Qwen. MiniLM và classifier chạy CPU. Trích từng ảnh để cache và tiếp tục khi gián đoạn.
- Với dữ liệu mới, chạy audit rồi extract để tạo embeddings.json. Train chỉ fit trên train và đo trên validation. Evaluate cần ảnh gốc để đối chiếu Qwen. Cache riêng cho caption, embedding và Qwen trực tiếp trong `models/experiments/a_caption/cache/`. MiniLM dùng mean pooling có attention mask, giới hạn 256 token và chuẩn hóa L2. Logistic Regression dùng alpha = 1/C trong scikit-learn 1.10.
- Chỉ huấn luyện Logistic Regression với C = 0.1 trên embedding MiniLM. Validation dùng để đo hiệu quả. Checkpoint tại `models/experiments/a_caption/<run>/pipeline.joblib`. Mặc định dùng lần train mới nhất, tách riêng chạy thử có limit. Dùng `--checkpoint` để chọn file joblib do mình tạo. Điểm từng lớp là decision score, không phải xác suất.
- evaluate chấm test và Qwen trực tiếp. Thời gian trung bình ước tính từ lần tạo cache cộng thời gian phân loại, có thể gồm tải model ở mẫu đầu. diagnose cần video và CSV review gốc, sinh lại caption từng frame E0 rồi so với bản lưu. Không dùng clip này để chọn model.
- Báo cáo từng lần ở `reports/experiments/a_caption/<run>/`. Giá trị null nghĩa là không tính được. errors.json đánh dấu từ phủ định hoặc mô tả hình ảnh để đọc lại, không tự kết luận nguyên nhân lỗi.
