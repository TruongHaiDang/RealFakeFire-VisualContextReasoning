## Hạn chế khi xác định lửa thật và lửa giả từ hình ảnh

### 1. Khó khăn của bài toán

Trong nghiên cứu này, **lửa thật** là ngọn lửa nhìn thấy được do sự cháy đang diễn ra trong môi trường vật lý mà camera quan sát. **Lửa giả** là trường hợp chỉ nhìn thấy hình ảnh hoặc hiệu ứng mô phỏng ngọn lửa. **Không có lửa** là trường hợp không nhìn thấy cả hai. Nếu lửa thật và hình ảnh lửa cùng xuất hiện, khung hình được xếp vào nhóm lửa thật.

Một đoạn phim có thể ghi lại quá trình cháy thật của bật lửa. Khi camera quay lại đoạn phim đang phát trên điện thoại, cả ngọn lửa, chiếc bật lửa và bàn tay đều có thể xuất hiện đúng vị trí tương đối như trong cảnh gốc. Vì vậy, ngay cả mô tả đúng rằng “ngọn lửa đang cháy từ bật lửa” vẫn chưa đủ để xác định sự cháy có đang diễn ra trước camera hay không.

Việc khoanh vùng ngọn lửa chỉ trả lời được câu hỏi ngọn lửa xuất hiện ở đâu trong ảnh. Nếu vùng cắt làm mất đường viền thiết bị hoặc bàn tay đang cầm thiết bị, người quan sát có thể thiếu dữ kiện để phân biệt cảnh gốc với cảnh được phát lại. Ngược lại, sự xuất hiện của điện thoại cũng chưa đủ để kết luận lửa giả vì một người có thể bật lửa thật ngay cạnh điện thoại. Điều cần xác định là ngọn lửa thuộc cảnh vật lý hay thuộc nội dung được tái hiện trong cảnh đó.

Trong trường hợp nội dung phát lại chiếm toàn bộ khung hình và không còn dấu hiệu phân biệt, một ảnh đơn lẻ có thể tương thích với cả hai tình huống. Đây là giới hạn về thông tin quan sát. Cần phân biệt trường hợp thiếu bằng chứng với trường hợp ảnh có đủ dấu hiệu nhưng mô hình vẫn kết luận sai.

### 2. Hạn chế quan sát được ở Qwen3-VL-2B-Instruct

VLM duy nhất được đánh giá trong các thí nghiệm dưới đây là **Qwen3-VL-2B-Instruct**. Các kết quả chỉ áp dụng cho checkpoint, dữ liệu và cấu hình đã thử.

Thí nghiệm sử dụng 23 khung hình lấy cách nhau một giây từ video `webcam_20261219_170458_832263.mp4`. Theo [bảng đánh giá thủ công](reports/webcam_20261219_170458_832263_comparison_review.csv), 18 khung hình nhìn thấy lửa trong video phát trên điện thoại, 5 khung hình không nhìn thấy lửa. Không có khung hình nào chứa lửa thật trong môi trường camera. Qwen xử lý từng khung hình độc lập.

#### 2.1. Mô tả đúng ngữ cảnh nhưng kết luận sai

Ở giây thứ 5, khi được yêu cầu mô tả toàn khung hình, Qwen sinh câu sau.

> A flame is visible on a smartphone screen, which displays a lighter being lit.

Khi nhận lại ảnh cùng mô tả này và được hỏi liệu ngọn lửa có hiện diện vật lý trong môi trường camera hay không, Qwen chọn `REAL`. Câu hỏi đã nêu rõ rằng bản ghi một đám cháy thật được phát lại không được tính là lửa hiện diện vật lý.

Trong 18 khung hình lửa giả, Qwen nhắc đến màn hình điện thoại trong cả 18 mô tả. Khi được yêu cầu [kết luận dựa trên ảnh và mô tả](reports/webcam_20261219_170458_832263_verdict_presence.csv), Qwen vẫn chọn `REAL` ở 12/18 khung hình. Khi [chỉ nhận mô tả và câu hỏi](reports/webcam_20261219_170458_832263_verdict_caption_only.csv), Qwen chọn phương án A (`REAL`) ở cả 23/23 mẫu, kể cả khi mô tả là “No visible flame.”

Kết quả cho thấy sự thiếu nhất quán giữa mô tả và quyết định. Chưa thể kết luận nguyên nhân nằm ở khả năng suy luận, cách diễn đạt câu hỏi hay xu hướng chọn một vị trí đáp án. Cũng chưa có bằng chứng rằng thông tin cần thiết có thể được tách ra bằng một bộ phân loại tuyến tính từ trạng thái ẩn của Qwen.

#### 2.2. Kết quả thay đổi theo cách đặt câu hỏi

Ba lần thử dưới đây dùng cùng 23 ảnh toàn khung hình. Mỗi lần Qwen chỉ nhận ảnh và câu hỏi trực tiếp, không nhận mô tả trước đó hoặc lịch sử hội thoại.

| Cách hỏi | Nhận đúng lửa giả | Nhận đúng khi không có lửa | Tổng số đúng |
|---|---:|---:|---:|
| [Hỏi trực tiếp real hay fake](reports/webcam_20261219_170458_832263_direct.csv) | 0/18 | 1/5 | 1/23 (4,35%) |
| [Phân biệt lửa vật lý với lửa trên màn hình hoặc bản in](reports/webcam_20261219_170458_832263_direct_20261220_192934_874002.csv) | 15/18 | 5/5 | 20/23 (86,96%) |
| [Hỏi về sự cháy tại chỗ, không nêu phương tiện tái hiện](reports/webcam_20261219_170458_832263_direct_20261220_193024_264943.csv) | 0/18 | 5/5 | 5/23 (21,74%) |

Với câu hỏi “real or fake”, Qwen gán cả 18 khung hình lửa giả là lửa thật. Với câu hỏi về sự cháy tại chỗ, Qwen gán 17/18 khung hình này là không có lửa và 1/18 là lửa thật. Hai cách hỏi đều không nhận đúng mẫu lửa giả nào nhưng dẫn đến hai kiểu lỗi khác nhau. Đặc biệt, câu trả lời “không có sự cháy tại chỗ” vẫn để ngỏ hai khả năng là có hình ảnh lửa hoặc hoàn toàn không thấy lửa.

Kết quả cao nhất xuất hiện khi câu hỏi nêu trực tiếp phương tiện tái hiện có trong video. Các lần thử đồng thời thay đổi cách hỏi, định nghĩa và tên nhãn nên chưa thể tách riêng tác động của từ “màn hình”. Chưa biết cấu hình này có hiệu quả với các dạng lửa giả khác hay không.

#### 2.3. Bổ sung thông tin từ YOLO chưa cải thiện mô tả trên clip này

Trong 18 khung hình nhìn thấy lửa giả, số mô tả được đánh giá “Đạt” lần lượt là 16/18 khi dùng ảnh toàn cảnh, 14/18 khi vẽ hộp giới hạn, 11/18 khi thêm vùng cắt rộng và 8/18 khi thêm cả vùng cắt gần lẫn vùng cắt rộng. Một số mô tả đặt chiếc bật lửa ở phía trước điện thoại dù nó thuộc nội dung đang phát. Các cấu hình có vùng cắt vẫn giữ ảnh toàn cảnh. Do đó, chưa thể quy lỗi cho việc mất ngữ cảnh khi cắt ảnh. Đây là đánh giá chất lượng mô tả, không phải độ chính xác phân loại.

### 3. Giới hạn của bằng chứng hiện tại

Các khung hình liên tiếp trong cùng một video có nội dung tương tự nhau. Kết quả trên 23 khung hình chỉ mô tả hành vi của Qwen3-VL-2B-Instruct trong một tình huống phát lại. Do thiếu mẫu lửa thật, thí nghiệm chưa đo được khả năng phát hiện sự cháy thật hoặc nguy cơ bỏ sót lửa thật khi có thiết bị hiển thị trong cảnh.

Để kiểm chứng nguyên nhân, cần so sánh cảnh bật lửa trực tiếp với cảnh phát lại chính đoạn quay đó, bổ sung cảnh lửa thật cạnh thiết bị và các dạng mô phỏng khác. Khi khảo sát ảnh hưởng của câu hỏi, cần giữ cố định tên nhãn và lần lượt thay đổi từng yếu tố như cách định nghĩa, gợi ý về phương tiện tái hiện và thứ tự đáp án.

## Thử nghiệm A — phân loại từ mô tả của Qwen3-VL-2B-Instruct

### Thiết kế thử nghiệm ban đầu

Chọn [42 ảnh](modules/pilot.jsonl) từ dữ liệu cục bộ, duyệt trực quan toàn ảnh và lấy một biến thể mỗi tên nguồn. Mỗi lớp có 8 ảnh train, 3 ảnh validation và 3 ảnh test. FAKE gồm hình minh họa lửa, NO_FIRE gồm nguồn sáng và vật thể không có ngọn lửa. REAL gồm các cảnh có dấu hiệu cháy vật lý. Nhãn tạm dựa trên ảnh và thư mục nguồn, chưa xác minh độc lập quá trình chụp. Các tên nguồn khác nhau chưa bảo đảm sự kiện khác nhau.

Qwen nhận toàn ảnh E0 và sinh một câu mô tả. MiniLM-L6-v2 mã hóa câu thành vector 384 chiều chuẩn hóa L2. Chỉ văn bản đi vào bước phân loại. Cả Qwen và MiniLM đều đóng băng.

Trong [13 cấu hình](reports/experiments/a_caption/20261220_195743_922261/validation.json), cả 10 cấu hình MiniLM gồm Logistic Regression, SVM tuyến tính, SVM RBF và MLP đều đúng 8/9 ảnh validation, Macro-F1 0,886 và Recall REAL 2/3. Ba cấu hình TF-IDF + Logistic Regression đúng 7/9 ảnh. Theo thứ tự duyệt khi hòa, chọn Logistic Regression với C = 0,1. Chưa có bằng chứng phân biệt hiệu quả giữa các classifier dùng MiniLM.

### Kết quả trên cùng 9 ảnh test

| Phương pháp | REAL | FAKE | NO_FIRE | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Hỏi trực tiếp Qwen về sự cháy tại chỗ | 3/3 | 0/3 | 3/3 | 6/9 | 0,556 |
| Qwen → MiniLM → Logistic Regression | 3/3 | 3/3 | 3/3 | 9/9 | 1,000 |

Toàn bộ chênh lệch đến từ ba hình minh họa lửa mà Qwen trực tiếp gán NO_FIRE. Cả hai phương pháp đều không báo nhầm REAL trong 6 mẫu âm. Xem [dự đoán từng ảnh](reports/experiments/a_caption/20261220_195747_444631/predictions.json) và [metrics](reports/experiments/a_caption/20261220_195747_444631/metrics.json). Tập test nhỏ, dễ phân biệt theo phong cách ảnh và có một số ảnh đã được dùng khi chạy thử kỹ thuật. Chưa thể dùng kết quả này để ước lượng độ chính xác triển khai.

### Chẩn đoán trên clip phát lại và giới hạn mất thông tin

Khi chạy lại từ video webcam, [23/23 caption E0](reports/experiments/a_caption/20261220_195817_146582/predictions.json) trùng bản lưu theo frame. Classifier nhận đúng 18/18 FAKE và 5/5 NO_FIRE, kể cả hai câu tự mâu thuẫn ở giây 14 và 19. Clip đã được dùng để khảo sát prompt và không có mẫu REAL. Chưa biết classifier có nhầm lửa thật cạnh điện thoại với lửa trong điện thoại hay không.

Trên cả 42 ảnh, [30 chuỗi caption khác nhau](reports/experiments/a_caption/20261220_195740_630254/conflicts.json) có một chuỗi xuất hiện ở hai lớp. Qwen sinh đúng câu “No visible flame.” cho 11 ảnh NO_FIRE và hai ảnh REAL (0128 và 1255). Với nhãn hiện tại, bất kỳ classifier tất định nào chỉ nhận caption cũng sai ít nhất 2/42 ảnh trên bộ này. Kết quả đúng cả 9 ảnh test vẫn tương thích với giới hạn đó vì hai ảnh REAL bị mất thông tin nằm trong train và validation.

## Thử nghiệm B — kiểm chứng ngữ cảnh theo thời gian (đề xuất)

### Câu hỏi nghiên cứu

Khi mô tả của một vùng lửa bỏ sót dấu hiệu màn hình, liệu các lần quan sát tiếp theo có giúp phân biệt lửa trên màn hình với lửa thật cạnh màn hình không? Nếu nhiều lần mô tả cùng bỏ sót một dấu hiệu, biểu quyết đa số có thể củng cố kết luận sai. Thử nghiệm này sẽ kiểm tra lợi ích của việc mở rộng vùng quan sát khi bằng chứng mâu thuẫn hoặc chưa đủ.

Trong `inference.py`, mỗi lần phân loại hoàn tất, hệ thống cập nhật nhãn của đối tượng đang theo dõi bằng kết quả mới nhất. Giữa hai lần phân loại, nhiều khung hình có thể hiển thị cùng một kết quả. Vì vậy, chỉ tính một lần quan sát khi hệ thống thực sự phân loại một ảnh mới.

### Bước đầu tiên — phân tích lỗi

Ghi lại từng lần phân loại trên video có nhãn chuẩn, gồm thời điểm lấy ảnh và trả kết quả, mã đối tượng, ảnh gốc, hộp phát hiện, mô tả, điểm từng lớp và nhãn dự đoán. Với mỗi lỗi, xem lại các lần quan sát trước và sau để phân biệt các trường hợp sau.

- Bộ phát hiện bỏ sót lửa, khoanh sai vùng hoặc bộ theo dõi chuyển sang đối tượng khác.
- Ảnh không cho thấy ranh giới màn hình hoặc quan hệ giữa ngọn lửa và vật đang cháy.
- Ảnh có dấu hiệu phân biệt nhưng mô tả bỏ sót hoặc diễn giải sai.
- Mô tả đủ thông tin nhưng bộ phân loại chọn sai nhãn.

Thống kê độ dài các chuỗi dự đoán sai và số lần hệ thống tự sửa ở lần quan sát kế tiếp. Đây là cơ sở để đánh giá liệu tích lũy bằng chứng có thể khắc phục những lỗi đã gặp hay không.

### Phương pháp đề xuất

Tích lũy kết quả trong một cửa sổ gồm các lần phân loại gần nhất của cùng một đối tượng. Xóa lịch sử khi mất dấu đối tượng. Đánh giá riêng độ tin cậy của bộ phân loại và mức đầy đủ của mô tả. Chẳng hạn, câu “điện thoại ở phía sau bật lửa” và câu “màn hình điện thoại hiển thị bật lửa đang cháy” đều nhắc đến điện thoại nhưng chỉ câu sau xác định ngọn lửa nằm trong màn hình.

Khi các nhãn mâu thuẫn hoặc mô tả chưa xác định được quan hệ này, lấy ảnh mới với vùng quan sát rộng hơn, giữ đánh dấu vùng lửa cần xét. Nếu sau số lần kiểm tra cho phép vẫn thiếu bằng chứng, trả về trạng thái **chưa đủ bằng chứng**. Trạng thái này khác với NO_FIRE. Chọn kích thước cửa sổ, ngưỡng quyết định và số lần kiểm tra trên tập validation trước khi đánh giá trên tập test.

### Thiết kế đánh giá

| Phương pháp | Mục đích so sánh |
|---|---|
| Dùng kết quả mới nhất | Đo hiệu năng hiện tại |
| Biểu quyết đa số trên cùng đối tượng | Đo lợi ích của lịch sử quan sát |
| Biểu quyết có trọng số theo điểm tin cậy | Đo lợi ích của điểm phân loại |
| Thêm đánh giá mức đầy đủ của mô tả và quan sát lại | Đo lợi ích của việc thu thập thêm ngữ cảnh |

So sánh thêm hai cách quan sát lại với cùng số lượt gọi mô hình, một cách giữ nguyên vùng ảnh và một cách mở rộng vùng ảnh. Cặp đối chứng này giúp tách tác dụng của ngữ cảnh rộng hơn khỏi tác dụng của việc lấy thêm ảnh.

Tách dữ liệu theo cảnh quay và video nguồn để bản gốc và các bản phát lại của cùng một nội dung nằm trong cùng một tập. Dùng video thực tế chưa tham gia chỉnh prompt hoặc chọn ngưỡng. Ưu tiên các cặp cảnh lửa thật cạnh điện thoại và lửa phát trên điện thoại, kể cả khi mép màn hình bị che. Bổ sung cảnh không có lửa, cảnh có cả hai loại lửa và cảnh chuyển từ lửa giả sang lửa thật để đo độ trễ do giữ nhãn cũ.

Báo cáo tỷ lệ quyết định đúng trên toàn bộ mẫu, độ chính xác trên các mẫu đã đưa ra quyết định, tỷ lệ chưa đủ bằng chứng, tỷ lệ báo nhầm REAL và tỷ lệ bỏ sót REAL. Ở cấp sự kiện, đo thời gian từ khi lửa thật xuất hiện đến lần báo REAL đầu tiên và đếm riêng các sự kiện không được báo trong suốt thời gian có lửa. Báo cáo thêm số lượt gọi mô hình mỗi phút. Kết quả đúng 100% trên các mẫu đã quyết định cần đi kèm số mẫu bị từ chối và số sự kiện bị bỏ sót.

Thử nghiệm B chưa có kết quả thực nghiệm.
