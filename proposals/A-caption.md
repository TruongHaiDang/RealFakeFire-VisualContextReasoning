# A — Phân loại từ mô tả của Qwen

Kiểm tra liệu một classifier riêng có thể kết luận đúng khi Qwen mô tả đúng ngữ cảnh. Đầu vào duy nhất của classifier là câu mô tả. Không đưa ảnh, tên file, đường dẫn hoặc nhãn nguồn vào classifier.

1. Dùng toàn ảnh E0 và prompt mô tả trong `test/yolo_qwen_compare.py`. Sinh tối đa 64 token, greedy, mỗi ảnh một hội thoại mới. Lưu nguyên văn caption, kể cả phủ định và câu tự mâu thuẫn. Không hỏi Qwen kết luận, không lọc theo YOLO.
2. Dùng `sentence-transformers/all-MiniLM-L6-v2` đóng băng làm encoder tiếng Anh ban đầu. Mã hóa cả câu, chuẩn hóa L2 và cache vector cùng phiên bản encoder. Nếu thiếu model, tải vào `models/` khi có thể. Tách cache caption khỏi cache embedding để thay encoder không cần sinh lại câu.
3. Trên cùng embedding, huấn luyện Logistic Regression, SVM (linear và RBF) và MLP một tầng ẩn 128, ReLU, dropout 0.2. Thử C ∈ {0.1, 1, 10} cho hai mô hình đầu. So sánh thêm TF-IDF unigram và bigram + Logistic Regression để đo hiệu quả của từ khóa. Fit từ điển trên train.
4. Đo tỷ lệ caption giống hệt nhau nhưng khác nhãn, xem riêng lỗi phủ định và nhầm vật thể được mô tả với vật thể trong cảnh. Trên clip chẩn đoán, đối chiếu caption E0 đã lưu theo frame khi cùng cấu hình. Không lấy đánh giá thủ công làm feature.
5. Inference hỗ trợ cả ảnh và caption có sẵn. In caption, nhãn dự đoán và điểm từng lớp. Lưu trọn pipeline thắng trên validation. Test rằng hai caption giống nhau cho cùng đầu ra dù tên ảnh khác nhau.

## Chỉ dẫn thực hiện độc lập cho Codex

Khi người dùng yêu cầu thực hiện file này, hãy triển khai mã, chạy thử, huấn luyện và đánh giá trong repo hiện tại theo dữ liệu và tài nguyên thực có. Không cần chạy proposal khác trước. Đọc `draf.md`, `test/yolo_qwen_compare.py`, `test/qwen_direct.py`, `modules/prepare_dataset.py` và kiểm tra dữ liệu thực tế. Tái sử dụng phần chung nếu đã có. Giữ nguyên các thí nghiệm cũ và báo cáo gốc.

### Chuẩn dữ liệu toàn khung hình

- REAL khi thấy ít nhất một ngọn lửa do cháy vật lý trong cảnh, kể cả khi có thêm hình ảnh lửa. FAKE khi chỉ thấy hình ảnh hoặc hiệu ứng mô phỏng lửa, bất kể phương tiện. NO_FIRE khi không thấy cả hai. Đưa mẫu không đủ bằng chứng vào danh sách chờ duyệt.
- Kiểm kê `dataset/manifest.jsonl`, `dataset/review.jsonl` và nguồn nhãn khác. Manifest cũ dùng nhãn vùng 0/1. Một ảnh `pairs/` có thể có hai nhãn trái nhau vì giữ cả lửa gốc và bản sao. Không chuyển từng dòng thành nhãn toàn ảnh. Tách ảnh simulated và masked khỏi đánh giá chính. Không tự gán NO_FIRE khi YOLO bỏ sót hoặc khi Qwen nói không lửa.
- Tạo hoặc dùng lại `dataset/frame_manifest.jsonl` với sample_id, path, source_group, label, split, provenance, loại cảnh và thiết bị nếu biết. Một bản ghi cho một ảnh, lưu nguồn xác minh nhãn. Kiểm tra trùng ảnh, xung đột nhãn, số mẫu theo lớp và số nguồn độc lập. Giữ video gốc, các frame, biến thể và bản phát lại cùng nguồn trong một split. Tôn trọng split đã có nếu hợp lệ. Nếu cần chia mới, chia theo nhóm nguồn với seed 42, lưu và dùng chung cho A–D. Không sửa manifest gốc.
- Clip `webcam_20261219_170458_832263.mp4` đã dùng để khảo sát prompt. Dùng riêng để chẩn đoán theo các dòng E0 trong `reports/*_comparison_review.csv` (18 FAKE, 5 NO_FIRE, không có REAL). Không dùng clip này để train hoặc làm test độc lập. Nếu chỉ có REAL và FAKE đủ nguồn, chạy thí nghiệm nhị phân riêng. Nếu thiếu split hợp lệ, vẫn hoàn thành pipeline, kiểm thử và báo rõ dữ liệu còn thiếu.

### Triển khai và kiểm chứng

- Tạo entry point `experiments/a_caption.py` chạy bằng `python -m experiments.a_caption` với các lệnh con `audit`, `extract`, `train`, `evaluate`, `predict`. Đặt cấu hình mặc định đầu file, hỗ trợ đổi manifest, thiết bị, batch size, seed và giới hạn mẫu để chạy thử. Ghi hướng dẫn cài đặt và lệnh một dòng đã kiểm tra. Dùng môi trường `.venv` nếu có. Giữ trọng số và cache Hugging Face trong `models/`.
- Dùng Qwen3-VL-2B-Instruct tại `models/Qwen3-VL-2B-Instruct`, eval, đóng băng. E0 là toàn ảnh RGB giữ tỉ lệ, cạnh dài tối đa 1024 px, không vẽ box. Lưu chính xác prompt, phiên bản model, preprocessing và hash manifest. Cache theo nội dung ảnh và cấu hình trích xuất, hỗ trợ tiếp tục sau gián đoạn. Không dùng tên file hoặc metadata nguồn làm tín hiệu dự đoán.
- Fit mọi phép biến đổi học từ dữ liệu trên train. Với đầu neural dùng AdamW, lr 0.001, tối đa 50 epoch, early stopping sau 5 epoch không cải thiện validation accuracy. Chọn cấu hình theo **Accuracy trên validation**, hòa thì xét Macro-F1 rồi Recall REAL. Không chọn theo độ phức tạp. Khóa cấu hình trước khi đánh giá test. Chỉ so sánh trực tiếp các phương pháp trên cùng sample_id và split.
- Chạy Qwen trực tiếp theo `test/qwen_direct.py` làm mốc trên cùng tập đánh giá hoặc dùng lại dự đoán khớp mẫu và cấu hình. Với bài toán nhị phân, ghi riêng NO_FIRE ngoài tập nhãn và tính là sai. Không bỏ dự đoán INVALID. Báo Accuracy, Macro-F1, precision/recall từng lớp, ma trận nhầm lẫn, tỷ lệ báo lửa thật sai trên toàn bộ mẫu không REAL và thời gian suy luận gồm trích đặc trưng. Ghi N/A nếu mẫu số bằng 0. Phân tích lỗi theo bối cảnh khi đủ dữ liệu.
- Lưu checkpoint và cache tại `models/experiments/a_caption/`. Mỗi lần chạy tạo thư mục riêng trong `reports/experiments/a_caption/` chứa cấu hình, thống kê split, dự đoán từng mẫu, metrics và nhận xét lỗi. Không ghi đè kết quả cũ. In dự đoán một ảnh ra terminal.
- Kiểm thử rò rỉ nguồn, ánh xạ nhãn, cache, metrics và việc nạp lại checkpoint cho cùng dự đoán. Chạy thử từ đầu đến cuối trên tập nhỏ trước khi chạy đầy đủ. Báo riêng kết quả kiểm thử, chạy thử và đánh giá thật. Khi thiếu dữ liệu hoặc tài nguyên, ghi chính xác bước đã chạy, trở ngại và lệnh tiếp tục. Chỉ bổ sung kết quả thực đo vào `draf.md`, nêu rõ phạm vi và đường dẫn báo cáo. Không tự commit hoặc push.
