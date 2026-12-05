# Data Preprocessing — WeatherAUS & IMDB

Đồ án cá nhân — Data Mining and Applications, HCMUS.

- Họ tên: **Nguyễn Tuấn Khanh**
- MSSV: **24127415**
- Website nộp bài: https://tuankhanhfitus.github.io/Data-Preprocessing/index.html
- [Đề bài HCMUS](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)

## Phiên bản và phạm vi

Version 2.1 — WeatherAUS (dữ liệu bảng) và IMDB (văn bản), gồm 13 notebook. [Đề bài HCMUS](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/). Bản cập nhật tài liệu không thay đổi thuật toán.

## Dữ liệu và tài nguyên

- [WeatherAUS](https://huggingface.co/datasets/AiiN-aini/weatherAUS): dữ liệu thời tiết, nhãn RainTomorrow.
- [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb): 50.000 review có nhãn, giữ split 25.000 train/25.000 test.
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): pretrained embedding.
- `source_revisions.json` lưu revision nguồn; `src/common.py` tải dữ liệu khi notebook chạy. Không commit dữ liệu thô. Nếu dùng CSV WeatherAUS local, cần đảm bảo đúng nguồn đã khóa.

## Cấu trúc repository

```text
book/                 # 13 notebook, index, TOC, config, references
src/                  # common, tabular, text, allowed_methods, word2vec_torch, minilm_hf
scripts/run_all.py    # chạy notebook và lưu output
scripts/lock_sources.py
scripts/update_documentation.py
source_revisions.json
tests/                # test_core.py, test_allowed_methods.py
requirements.txt
VALIDATION.md
LIBRARY_COMPLIANCE.md
.github/workflows/deploy.yml
```

## Cài đặt và tái lập (Windows CMD)

Cần Python 3.11, Git, Internet để tải dữ liệu, NLTK và model lần đầu.

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python scripts/run_all.py
jupyter-book build book --all -W --keep-going
python -m http.server 8000 --directory book/_build/html
```

Mở http://localhost:8000/. Linux/macOS dùng `source .venv/bin/activate`. Giữ revision đã commit khi tái lập; chỉ chạy `lock_sources.py` khi chủ động cập nhật nguồn. `--only 04` chạy riêng chương; chạy lại chương 13 nếu thay đổi kết quả chương trước. `--smoke --no-save` chỉ dùng dữ liệu mô phỏng, không dùng để báo cáo. Khi chỉ sửa Markdown, không cần thực thi notebook lại; build đọc output đã lưu. Script cập nhật Markdown cần CSV kết quả thật trong `data/processed`.

## Thiết kế thực nghiệm và giới hạn

WeatherAUS chia theo ngày duy nhất, cách một ngày giữa train và validation/test để giảm rò rỉ nhãn ngày mai. CV gồm 5 fold theo thời gian. Date không làm đặc trưng; bỏ nhãn thiếu. Target Encoding theo lịch sử; fit preprocessing trên train/fold train, không resample test. Imputation che 10% ô số đã quan sát ở validation và lặp ba seed. IMDB giữ split chính thức. Các thực nghiệm nặng dùng mẫu cố định (TAB_N=12.000, OUT_N=5.000, TEXT_N=10.000, VIZ_N=1.200; MiniLM 4.000/2.000); giới hạn giúp chạy CPU. Seed chính 42.

Little MCAR phụ thuộc giả định Gaussian; KS trước/sau ngoại lai trên mẫu lồng nhau chỉ mô tả. UMAP tự cài là xấp xỉ phục vụ học tập. Word2Vec tự cài SGNS bằng PyTorch. Binary Encoding dùng NumPy/Pandas, Word Cloud dùng Matplotlib, MiniLM dùng Hugging Face Transformers. Xem `LIBRARY_COMPLIANCE.md` và `book/references.md`.

## Đối chiếu nội dung

| Chương | Kỹ thuật |
|---|---|
| 01–02 | EDA, Pearson/Spearman, Little MCAR, Mean/Median/Mode, KNN, MICE |
| 03–04 | Outlier, Jaccard, KS, scaling, Levene, encoding, VIF |
| 05–06 | Feature selection, PCA/t-SNE/UMAP, CV, resampling |
| 07–08 | Text EDA, Word Cloud, Zipf, TTR, normalization |
| 09–10 | Tokenization/BPE/OOV, stopwords, MI, morphology |
| 11–12 | BoW, TF-IDF, Word2Vec, cosine, silhouette, MiniLM, K-Means/SVM |
| 13 | Baseline, ablation, confusion matrix, kết luận và giới hạn |

## Triển khai và kiểm chứng

GitHub Pages dùng GitHub Actions trên main, workflow cài dependencies, test, chạy notebook và build HTML trước deploy. [Theo dõi Actions](https://github.com/tuankhanhfitus/Data-Preprocessing/actions). Nộp duy nhất URL Jupyter Book, giữ ổn định tới hết kỳ chấm.

Version 2.1 đã có bằng chứng thực thi trên máy sinh viên: 16 unit tests, 13 notebook, build HTML thành công. Xem `VALIDATION.md` để phân biệt bằng chứng cũ với kiểm tra tài liệu mới. Không suy diễn PASS runtime là chứng minh mọi thuật toán đúng. AI hỗ trợ code, thiết kế và diễn giải; sinh viên cần hiểu và kiểm tra kết quả trước vấn đáp.
