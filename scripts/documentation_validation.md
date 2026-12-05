# Kiểm chứng — Version 2.1

## Bằng chứng thực thi đã được cung cấp

- Môi trường Python 3.11 trên Windows; `pip check` báo không có xung đột ở giai đoạn nâng cấp.
- `scripts/lock_sources.py` đã tạo revision cho WeatherAUS, IMDB và MiniLM.
- Sau bản sửa thư viện: `python -m pytest -q`: 16 passed, 16 warnings (11.48s) theo ảnh terminal của sinh viên ngày 05/12/2026. Các warning nhìn thấy gồm Matplotlib/Pyparsing và unknown categories của scikit-learn; không khẳng định tất cả warning đã được phân loại.
- `python scripts/run_all.py`: 13 notebook thực thi thành công theo ảnh terminal đã cung cấp.
- `jupyter-book build book --all -W --keep-going`: build HTML thành công theo ảnh terminal đã cung cấp.
- Website công khai: https://tuankhanhfitus.github.io/Data-Preprocessing/index.html. Kiểm tra trạng thái triển khai mới nhất tại https://github.com/tuankhanhfitus/Data-Preprocessing/actions.

## Cập nhật tài liệu

Script `scripts/update_documentation.py` chỉ đọc CSV từ `data/processed`, bổ sung ô Markdown, cập nhật README và file này; giữ nguyên code cell, metadata của notebook và output hiện có. Không chạy huấn luyện, không sinh số liệu giả. Kiểm tra bằng `python scripts/update_documentation.py --check` trước khi áp dụng. Sau khi áp dụng cần build lại và kiểm tra website; workflow hiện tại có thể chạy lại notebook trên CI khi push main.

## Phạm vi và giới hạn

Các bằng chứng trên thuộc bản 2.1 trước cập nhật tài liệu, không phải một lần chạy độc lập mới. Unit tests và execution không chứng minh toàn bộ phương pháp thống kê đúng. UMAP là bản xấp xỉ, các thực nghiệm nặng dùng mẫu giới hạn. Không dùng dữ liệu smoke để nộp. Điểm cuối cùng do giảng viên đánh giá.
