# B — Phân loại từ trạng thái ẩn cuối của Qwen

Kiểm tra thông tin phân lớp có thể đọc được từ Qwen trước khi sinh câu trả lời hay không. Không sinh caption trong đường chạy chính.

1. Tạo hội thoại một lượt gồm ảnh và prompt mô tả E0 bằng processor của Qwen với `add_generation_prompt=True`. Chạy forward một lần với `output_hidden_states=True`, `use_cache=False`. Xác định đúng backbone đa phương thức theo phiên bản Transformers đã cài. Phải truyền cả pixel và thông tin lưới ảnh.
2. Lấy vector cuối của decoder ngôn ngữ tại vị trí token hợp lệ cuối cùng trước khi sinh. Dùng chỉ số lớn nhất có attention mask bằng 1, hỗ trợ padding cả hai phía. Ghi vị trí, layer, kích thước thực tế. Cache một vector float32 mỗi ảnh trên CPU. Không dùng logits từ vựng.
3. Train Logistic Regression với C ∈ {0.1, 1, 10} để đo khả năng phân tách tuyến tính. So sánh MLP 128, ReLU, dropout 0.2 trên cùng vector. Thêm đối chứng dùng prompt hỏi trực tiếp trong `test/qwen_direct.py`, giữ nguyên ảnh, split và quy trình huấn luyện.
4. Kiểm thử vector của cùng ảnh chạy riêng và trong batch khác độ dài gần bằng nhau trong sai số dtype. Kiểm tra thay ảnh có làm thay đổi vector. Lưu prompt và cách pooling vào checkpoint để inference trích đúng feature.
5. Báo cáo riêng trường hợp classifier sửa được lỗi của Qwen trực tiếp và trường hợp làm sai mẫu Qwen từng trả lời đúng. Chỉ kết luận về khả năng đọc thông tin từ feature, không suy diễn cơ chế suy luận bên trong.

## Chỉ dẫn thực hiện độc lập cho Codex

Khi người dùng yêu cầu thực hiện file này, hãy triển khai mã, chạy thử, huấn luyện và đánh giá trong repo hiện tại theo dữ liệu và tài nguyên thực có. Không cần chạy proposal khác trước. Đọc `draf.md`, `test/yolo_qwen_compare.py`, `test/qwen_direct.py`, `modules/prepare_dataset.py` và kiểm tra dữ liệu thực tế. Tái sử dụng phần chung nếu đã có. Giữ nguyên các thí nghiệm cũ và báo cáo gốc.

### Chuẩn dữ liệu toàn khung hình

- REAL khi thấy ít nhất một ngọn lửa do cháy vật lý trong cảnh, kể cả khi có thêm hình ảnh lửa. FAKE khi chỉ thấy hình ảnh hoặc hiệu ứng mô phỏng lửa, bất kể phương tiện. NO_FIRE khi không thấy cả hai. Đưa mẫu không đủ bằng chứng vào danh sách chờ duyệt.
- Kiểm kê `dataset/manifest.jsonl`, `dataset/review.jsonl` và nguồn nhãn khác. Manifest cũ dùng nhãn vùng 0/1. Một ảnh `pairs/` có thể có hai nhãn trái nhau vì giữ cả lửa gốc và bản sao. Không chuyển từng dòng thành nhãn toàn ảnh. Tách ảnh simulated và masked khỏi đánh giá chính. Không tự gán NO_FIRE khi YOLO bỏ sót hoặc khi Qwen nói không lửa.
- Tạo hoặc dùng lại `dataset/frame_manifest.jsonl` với sample_id, path, source_group, label, split, provenance, loại cảnh và thiết bị nếu biết. Một bản ghi cho một ảnh, lưu nguồn xác minh nhãn. Kiểm tra trùng ảnh, xung đột nhãn, số mẫu theo lớp và số nguồn độc lập. Giữ video gốc, các frame, biến thể và bản phát lại cùng nguồn trong một split. Tôn trọng split đã có nếu hợp lệ. Nếu cần chia mới, chia theo nhóm nguồn với seed 42, lưu và dùng chung cho A–D. Không sửa manifest gốc.
- Clip `webcam_20261219_170458_832263.mp4` đã dùng để khảo sát prompt. Dùng riêng để chẩn đoán theo các dòng E0 trong `reports/*_comparison_review.csv` (18 FAKE, 5 NO_FIRE, không có REAL). Không dùng clip này để train hoặc làm test độc lập. Nếu chỉ có REAL và FAKE đủ nguồn, chạy thí nghiệm nhị phân riêng. Nếu thiếu split hợp lệ, vẫn hoàn thành pipeline, kiểm thử và báo rõ dữ liệu còn thiếu.

### Triển khai và kiểm chứng

- Tạo entry point `experiments/b_hidden_state.py` chạy bằng `python -m experiments.b_hidden_state` với các lệnh con `audit`, `extract`, `train`, `evaluate`, `predict`. Đặt cấu hình mặc định đầu file, hỗ trợ đổi manifest, thiết bị, batch size, seed và giới hạn mẫu để chạy thử. Ghi hướng dẫn cài đặt và lệnh một dòng đã kiểm tra. Dùng môi trường `.venv` nếu có. Giữ trọng số và cache Hugging Face trong `models/`.
- Dùng Qwen3-VL-2B-Instruct tại `models/Qwen3-VL-2B-Instruct`, eval, đóng băng. E0 là toàn ảnh RGB giữ tỉ lệ, cạnh dài tối đa 1024 px, không vẽ box. Lưu chính xác prompt, phiên bản model, preprocessing và hash manifest. Cache theo nội dung ảnh và cấu hình trích xuất, hỗ trợ tiếp tục sau gián đoạn. Không dùng tên file hoặc metadata nguồn làm tín hiệu dự đoán.
- Fit mọi phép biến đổi học từ dữ liệu trên train. Với đầu neural dùng AdamW, lr 0.001, tối đa 50 epoch, early stopping sau 5 epoch không cải thiện validation accuracy. Chọn cấu hình theo **Accuracy trên validation**, hòa thì xét Macro-F1 rồi Recall REAL. Không chọn theo độ phức tạp. Khóa cấu hình trước khi đánh giá test. Chỉ so sánh trực tiếp các phương pháp trên cùng sample_id và split.
- Chạy Qwen trực tiếp theo `test/qwen_direct.py` làm mốc trên cùng tập đánh giá hoặc dùng lại dự đoán khớp mẫu và cấu hình. Với bài toán nhị phân, ghi riêng NO_FIRE ngoài tập nhãn và tính là sai. Không bỏ dự đoán INVALID. Báo Accuracy, Macro-F1, precision/recall từng lớp, ma trận nhầm lẫn, tỷ lệ báo lửa thật sai trên toàn bộ mẫu không REAL và thời gian suy luận gồm trích đặc trưng. Ghi N/A nếu mẫu số bằng 0. Phân tích lỗi theo bối cảnh khi đủ dữ liệu.
- Lưu checkpoint và cache tại `models/experiments/b_hidden_state/`. Mỗi lần chạy tạo thư mục riêng trong `reports/experiments/b_hidden_state/` chứa cấu hình, thống kê split, dự đoán từng mẫu, metrics và nhận xét lỗi. Không ghi đè kết quả cũ. In dự đoán một ảnh ra terminal.
- Kiểm thử rò rỉ nguồn, ánh xạ nhãn, cache, metrics và việc nạp lại checkpoint cho cùng dự đoán. Chạy thử từ đầu đến cuối trên tập nhỏ trước khi chạy đầy đủ. Báo riêng kết quả kiểm thử, chạy thử và đánh giá thật. Khi thiếu dữ liệu hoặc tài nguyên, ghi chính xác bước đã chạy, trở ngại và lệnh tiếp tục. Chỉ bổ sung kết quả thực đo vào `draf.md`, nêu rõ phạm vi và đường dẫn báo cáo. Không tự commit hoặc push.
