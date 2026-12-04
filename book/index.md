# Đồ án Tiền xử lý dữ liệu

**Sinh viên:** Nguyễn Tuấn Khanh — **MSSV:** 24127415

Mục tiêu: khảo sát hai dạng dữ liệu, so sánh kỹ thuật bằng thực nghiệm có kiểm soát, giải thích ý nghĩa thống kê và xây dựng quy trình có thể tái lập. Phần A dùng WeatherAUS để phân loại khả năng mưa ngày hôm sau; phần B dùng IMDB để phân loại cảm xúc.

- Tách dữ liệu thời tiết theo thời điểm (80% ngày đầu huấn luyện, 20% ngày cuối kiểm tra); bỏ nhãn thiếu, không dùng ngày trực tiếp làm đặc trưng. EDA dùng dữ liệu mô tả trước xử lý; mọi lựa chọn và fit mô hình chỉ dùng train.
- IMDB giữ nguyên train/test chính thức; dùng mẫu ngẫu nhiên seed 42 cho các phương pháp tốn tài nguyên. Không dùng nhãn test để chọn cấu hình.
- Mức ý nghĩa thống kê 0.05; các kiểm định mang tính khám phá, không suy diễn nguyên nhân. Các bảng và hình được tạo bởi notebook, không điền điểm số thủ công.

## Phạm vi tính toán

EDA trên dữ liệu có sẵn; thực nghiệm bảng dùng tối đa 12.000 hàng train, phát hiện ngoại lai 5.000 hàng, văn bản 10.000 train và 5.000 test, trực quan hóa tối đa 1.200 điểm. Đây là giới hạn nhằm tái lập trên CPU; kết luận chỉ áp dụng cho cấu hình đã thử. Mỗi notebook độc lập, trừ chương tổng hợp đọc bảng kết quả của các chương trước.
