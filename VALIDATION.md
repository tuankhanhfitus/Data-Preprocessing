# Kiểm chứng bản nguồn

## Đã thực hiện trong môi trường tạo bản nguồn

- 13/13 notebook: định dạng nbformat và cú pháp toàn bộ code cell hợp lệ.
- 4/4 unit tests: Little MCAR trên dữ liệu mô phỏng, benchmark imputation, unknown category và hàm xử lý văn bản.
- 5/5 notebook smoke run trên dữ liệu **mô phỏng**, không lưu output vào notebook: 02, 03, 06, 07, 08. Đã sửa lỗi vẽ bar plot phát hiện trong lần chạy đầu; chạy lại thành công.
- 5 phương pháp feature selection (ANOVA+Chi2, MI, RF, GB, RFE) chạy thành công 5-fold CV trên bảng mô phỏng với k=10.
- YAML config, TOC và workflow được parse thành công.
- Mọi notebook để output trống: không có số liệu thật hoặc giả bị đóng gói làm kết quả.

## Chưa xác nhận

- Môi trường kiểm thử dùng Python 3.13 và các thư viện có sẵn, không phải toàn bộ môi trường Python 3.11 pin trong requirements. Thiếu một số thư viện như missingno, category-encoders, datasets, tokenizers, umap và sentence-transformers.
- Hugging Face không phân giải được DNS trong môi trường này, nên chưa tải hai dataset thật hoặc pretrained model, chưa chạy full 13 notebook, chưa xác nhận kết quả định lượng hoặc build Jupyter Book.
- Chưa deploy GitHub Pages, chưa có URL thật, chưa điền danh tính sinh viên. Không có quyền repository cá nhân để thực hiện việc publish.

## Điều kiện trước khi nộp

Cài đúng môi trường, chạy `python -m pytest -q`, `python scripts/run_all.py`, `jupyter-book build book --all`. Kiểm tra mọi bảng/biểu đồ và nhận xét, bổ sung phân tích định lượng cụ thể dựa trên kết quả thật; kiểm tra public GitHub Pages bằng cửa sổ ẩn danh. Nếu có lỗi runtime thì sửa và chạy lại chương liên quan cũng như chương tổng hợp. Không nộp bản nguồn chưa chạy. Không dùng dữ liệu smoke để báo cáo.
