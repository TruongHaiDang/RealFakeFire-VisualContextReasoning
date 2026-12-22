# Dữ liệu cháy tại Việt Nam và demo quẹt lửa

Các bài báo cung cấp bối cảnh. Địa điểm trong caption, vị trí lửa và cảnh phát lại là giả lập. Không suy ra nguyên nhân cháy từ ảnh. Không dùng số vụ trong các bài này để ước tính tỷ lệ cháy cả nước.

| Nguồn | Chi tiết gợi ý cho camera |
|---|---|
| [Khương Hạ, Hà Nội, 2023](https://xaydungchinhsach.chinhphu.vn/thong-tin-chinh-thuc-ve-vu-chay-chung-cu-mi-ni-o-ha-noi-119230913165403418.htm) | Xe máy ở khu để xe tầng một |
| [Trung Kính, Hà Nội, 2024](https://thanglong.chinhphu.vn/ha-noi-chay-nha-tro-gay-thuong-vong-nhieu-nguoi-tai-quan-cau-giay-103240524070906379.htm) | Nhà trọ trong ngõ, sân để xe máy và xe đạp điện, hành lang hở |
| [Cư xá Độc Lập, TP.HCM, 2025](https://tphcm.chinhphu.vn/chay-cu-xa-doc-lap-8-nguoi-tu-vong-101250707092029969.htm) | Tầng trệt khu căn hộ vào ban đêm |
| [Bình Phú 1, Hà Nội, 2026](https://thanglong.chinhphu.vn/chay-lon-tai-nha-xuong-o-cum-cong-nghiep-binh-phu-1-khong-thiet-hai-ve-nguoi-103261220124850983.htm) | Cơ sở đồ gỗ trong cụm công nghiệp |

Mỗi bối cảnh tập train có cặp cháy trong cảnh và cháy xuất hiện trên màn hình. Nhóm kiểm tra bổ sung là chợ giả lập. 24 mẫu chợ chỉ là biến thể của ba vị trí và một cặp câu. Không diễn giải kết quả này thành khả năng phát hiện cháy tại Việt Nam.

## Demo

Phân loại theo vị trí ngọn lửa trong khung xanh. Quẹt đang cháy được camera điện thoại ghi trực tiếp là REAL. Ngọn lửa trong bản phát lại trên màn hình điện thoại là FAKE. Nếu khung hình chỉ chứa nội dung video mà không thấy viền hay dấu hiệu phát lại thì có thể thiếu bằng chứng để phân biệt.

Clip webcam_20261219_170458_832263.mp4 đã dùng để điều chỉnh prompt. Đánh giá trên 23 frame cùng chỉ mục E0 trong CSV review. Không đưa caption của clip vào train. Clip không có ngọn lửa thật. Cần clip độc lập của quẹt thật, quẹt cạnh điện thoại, video dọc và ngang, cả hai nguồn cùng lúc để đo khả năng phân biệt thực tế.
