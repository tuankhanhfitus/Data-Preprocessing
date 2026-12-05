# Đồ Án Tiền Xử Lý Dữ Liệu (Data Preprocessing) — `WeatherAUS` & `IMDB`

Phân tích thống kê khám phá (EDA), xây dựng pipeline tiền xử lý, so sánh định lượng các kỹ thuật và đánh giá tác động đến mô hình học máy trên **dữ liệu bảng (WeatherAUS)** và **dữ liệu văn bản (IMDB)** bằng **Python**. Báo cáo được tổ chức thành 13 Jupyter Notebook và xuất bản bằng Jupyter Book trên GitHub Pages.

---

## 1. Thông tin sinh viên

| Họ và tên | MSSV | Hình thức | Môn học |
| :--- | :---: | :---: | :--- |
| Nguyễn Tuấn Khanh | `24127415` | Cá nhân | Khai thác dữ liệu và ứng dụng |

---

## 2. Liên kết Jupyter Book & tài nguyên

| Tài nguyên | Liên kết | Ghi chú |
| :--- | :--- | :--- |
| **Jupyter Book — Báo cáo chính thức** | [Data Preprocessing](https://tuankhanhfitus.github.io/Data-Preprocessing/) | Đường dẫn nộp bài trên Moodle |
| **Đề bài** | [HCMUS — Tiền xử lý dữ liệu](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/) | Yêu cầu triển khai và rubric |
| **WeatherAUS** | [Hugging Face Dataset](https://huggingface.co/datasets/AiiN-aini/weatherAUS) | 145.460 bản ghi, 23 cột; nhãn `RainTomorrow` |
| **IMDB** | [Hugging Face Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) | 50.000 văn bản có nhãn; 25.000 train và 25.000 test |
| **MiniLM** | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Mô hình pretrained, embedding 384 chiều |
| **Tài liệu tham khảo** | [References](https://tuankhanhfitus.github.io/Data-Preprocessing/references.html) | Bài báo và tài liệu thư viện |
| **GitHub Actions** | [Build and deploy](https://github.com/tuankhanhfitus/Data-Preprocessing/actions) | Kiểm thử, thực thi notebook, build và deploy |

> **Nguồn gốc dữ liệu (Data Provenance):** Dataset được tải tự động từ Hugging Face khi chạy notebook. Revision của WeatherAUS, IMDB và MiniLM được lưu trong `source_revisions.json` để hỗ trợ tái lập. Không commit dữ liệu thô dung lượng lớn vào repository. Nếu sử dụng CSV WeatherAUS có sẵn trên máy, cần bảo đảm dữ liệu tương ứng với nguồn đã khóa.

---

## 3. Cấu trúc thư mục dự án

| Thư mục / Tệp | Vai trò chính |
| :--- | :--- |
| `book/01_*` – `book/06_*` | Phần A — EDA và tiền xử lý dữ liệu bảng |
| `book/07_*` – `book/12_*` | Phần B — EDA và tiền xử lý văn bản |
| `book/13_final_report.ipynb` | Tổng hợp, ablation study, đánh giá và thảo luận |
| `src/` | Các hàm tiền xử lý, thống kê và thuật toán tái sử dụng |
| `scripts/` | Thực thi notebook, khóa revision và cập nhật nhận xét Markdown |
| `tests/` | Kiểm thử tự động các thành phần |
| `data/` | Dữ liệu gốc và kết quả xử lý được tạo khi chạy |
| `.github/workflows/` | CI/CD cho Jupyter Book |

```text
Data-Preprocessing/
├── .github/
│   └── workflows/
│       └── deploy.yml                    # Kiểm thử, build và deploy GitHub Pages
├── .gitignore
├── README.md                             # Tổng quan, hướng dẫn và kiểm chứng
├── requirements.txt                      # Phiên bản thư viện Python
├── source_revisions.json                 # Revision của dataset và MiniLM
├── LIBRARY_COMPLIANCE.md                 # Giải thích lựa chọn thư viện
│
├── book/
│   ├── _config.yml                       # Cấu hình Jupyter Book
│   ├── _toc.yml                          # Mục lục
│   ├── index.md                          # Trang giới thiệu
│   ├── 01_tabular_eda.ipynb               # A1: EDA và Little's MCAR
│   ├── 02_missing_values.ipynb            # A2: Điền khuyết
│   ├── 03_outlier_detection.ipynb         # A3: Ngoại lai
│   ├── 04_scaling_encoding.ipynb          # A4: Chuẩn hóa và mã hóa
│   ├── 05_feature_selection.ipynb         # A5: Chọn và giảm chiều đặc trưng
│   ├── 06_class_imbalance.ipynb            # A6: Mất cân bằng lớp
│   ├── 07_text_eda.ipynb                  # B1: Text EDA
│   ├── 08_text_normalization.ipynb        # B2: Chuẩn hóa văn bản
│   ├── 09_tokenization.ipynb              # B3: Tokenization và BPE
│   ├── 10_stopwords_morphology.ipynb       # B4: Stop words và morphology
│   ├── 11_text_vectorization.ipynb        # B5: BoW, TF-IDF, Word2Vec
│   ├── 12_sentence_transformer.ipynb      # B6: MiniLM
│   ├── 13_final_report.ipynb              # Báo cáo tổng hợp
│   └── references.md
│
├── src/
│   ├── __init__.py
│   ├── common.py                         # Tải dữ liệu, cấu hình và chia tập
│   ├── tabular.py                        # Phương pháp dữ liệu bảng
│   ├── text.py                           # Phương pháp văn bản
│   ├── allowed_methods.py                # Binary Encoding, UMAP, Word Cloud
│   ├── word2vec_torch.py                  # Skip-gram Negative Sampling
│   └── minilm_hf.py                       # Embedding qua Hugging Face
├── scripts/
│   ├── run_all.py                        # Thực thi notebook theo thứ tự
│   ├── lock_sources.py                   # Khóa revision nguồn
│   ├── update_documentation.py           # Bổ sung Markdown từ CSV thực nghiệm
│   ├── documentation_readme_body.md
│   └── documentation_validation.md
├── tests/
│   ├── test_core.py
│   └── test_allowed_methods.py
└── data/
    ├── raw/                              # Dữ liệu tải về khi cần
    └── processed/                        # CSV kết quả thực nghiệm
```

Cây trên mô tả các thành phần chính; các tài liệu lịch sử như `UPGRADE_GUIDE.md` và `VALIDATION.md` có thể được giữ riêng nếu cần.

---

## 4. Hướng dẫn cài đặt & chạy

### Yêu cầu môi trường

- **Python 3.11**, Git và kết nối Internet để tải thư viện, dataset, tài nguyên NLTK và mô hình lần đầu.
- Có thể chạy bằng CPU; các thực nghiệm nặng sử dụng tập con với seed cố định để giới hạn chi phí tính toán.

### Bước 1: Clone repository & cài đặt môi trường (Windows CMD)

```cmd
git clone https://github.com/tuankhanhfitus/Data-Preprocessing.git
cd Data-Preprocessing
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Linux/macOS có thể tạo môi trường bằng `python3.11 -m venv .venv` và kích hoạt bằng `source .venv/bin/activate`.

### Bước 2: Chạy kiểm thử tự động

```cmd
python -m pytest -q
```

### Bước 3: Thực thi toàn bộ 13 notebook

```cmd
python scripts/run_all.py
```

Hoặc chạy riêng một chương, ví dụ:

```cmd
python scripts/run_all.py --only 04
```

Khi tái lập toàn bộ báo cáo, chạy các chương theo thứ tự để chương 13 đọc được kết quả của các chương trước. Giữ nguyên revision đã commit; chỉ chạy `python scripts/lock_sources.py` khi chủ động cập nhật nguồn dữ liệu hoặc mô hình. Chế độ `--smoke --no-save` chỉ phục vụ kiểm thử trên dữ liệu mô phỏng, không dùng để tạo kết quả nộp bài.

### Bước 4: Build Jupyter Book và xem trên máy cá nhân

```cmd
jupyter-book build book --all -W --keep-going
python -m http.server 8000 --directory book/_build/html
```

Truy cập <http://localhost:8000/>. Khi chỉ sửa văn bản Markdown, không cần huấn luyện lại trên máy nếu output thực nghiệm đã được lưu.

### Bước 5: Triển khai GitHub Pages

Workflow `.github/workflows/deploy.yml` thực hiện cài đặt môi trường Python 3.11, kiểm thử, chạy notebook, build HTML và triển khai khi push lên `main` hoặc kích hoạt thủ công. Kiểm tra kết quả tại tab [Actions](https://github.com/tuankhanhfitus/Data-Preprocessing/actions).

---

## 5. Kết quả kiểm thử đã ghi nhận

| Hạng mục | Kết quả | Môi trường / Ghi chú |
| :--- | :---: | :--- |
| Kiểm thử đơn vị (`pytest`) | **16/16 PASS** | Python 3.11, Windows, 05/12/2026 |
| Thực thi notebook | **13/13 PASS** | Bản 2.1, dữ liệu thực nghiệm |
| Build Jupyter Book | **PASS** | `--all -W --keep-going`, bản 2.1 |
| GitHub Pages | Đã xuất bản | Kiểm tra workflow mới nhất qua Actions |

```text
16 passed, 16 warnings in 11.48s
```

Các cảnh báo nhìn thấy trong lần kiểm thử gồm Matplotlib/Pyparsing và danh mục chưa gặp của scikit-learn; chúng không làm lần chạy thất bại. Các kết quả trên là bằng chứng đã ghi nhận của bản 2.1 trước cập nhật tài liệu, không phải cam kết rằng mọi lần chạy hay phiên bản sau đều thành công. Unit tests và build thành công cũng không thay thế việc đánh giá tính đúng đắn thống kê.

---

## 6. Nội dung thực nghiệm

### Phần A — Dữ liệu bảng (WeatherAUS)

| Chương | Kỹ thuật | Đánh giá định lượng |
| :--- | :--- | :--- |
| [A1 — EDA](book/01_tabular_eda.ipynb) | Shapiro-Wilk, D’Agostino-Pearson, Pearson/Spearman, Little's MCAR | p-value, tương quan, tỷ lệ thiếu |
| [A2 — Điền khuyết](book/02_missing_values.ipynb) | Mean, Median, Mode, KNN (3/5/10), MICE | MCAR nhân tạo 10%, RMSE qua 3 seed |
| [A3 — Ngoại lai](book/03_outlier_detection.ipynb) | IQR, Z-score, Isolation Forest, LOF, DBSCAN | Tỷ lệ ngoại lai, Jaccard, KS, ablation |
| [A4 — Scaling & Encoding](book/04_scaling_encoding.ipynb) | Min-Max, Standard, Robust, Quantile; One-Hot, Ordinal, Target, Binary, Frequency | Levene, VIF, explained variance, CV |
| [A5 — Feature Selection](book/05_feature_selection.ipynb) | ANOVA, Chi-square, MI, RF, Gradient Boosting, RFE, PCA, t-SNE, UMAP | F1 5-fold CV, baseline, trực quan giảm chiều |
| [A6 — Class Imbalance](book/06_class_imbalance.ipynb) | SMOTE, ADASYN, Random Under-sampling | Precision, Recall, F1-macro, AUC-ROC |

### Phần B — Dữ liệu văn bản (IMDB)

| Chương | Kỹ thuật | Đánh giá định lượng |
| :--- | :--- | :--- |
| [B1 — Text EDA](book/07_text_eda.ipynb) | Phân phối độ dài, Mann–Whitney U, Word Cloud, Top-50, Zipf | p-value, TTR, phân phối tần suất |
| [B2 — Normalization](book/08_text_normalization.ipynb) | Lowercase, HTML, URL, mention, hashtag, ký tự và khoảng trắng | Thay đổi từ vựng và độ dài |
| [B3 — Tokenization](book/09_tokenization.ipynb) | Word, Sentence, Character, BPE | Vocabulary size, OOV rate, token length |
| [B4 — Morphology](book/10_stopwords_morphology.ipynb) | Stop words, Porter, Snowball, WordNet | MI, Naive Bayes, collision rate, Logistic Regression 5-fold CV |
| [B5 — Vectorization](book/11_text_vectorization.ipynb) | BoW, TF-IDF n-gram 1–3, Word2Vec | Số chiều, sparsity, cosine, t-SNE, silhouette, F1 |
| [B6 — Semantic Embedding](book/12_sentence_transformer.ipynb) | MiniLM, TF-IDF, K-Means, Linear SVM | Silhouette, F1-macro, so sánh cùng số chiều |

Chương [Tổng hợp và thảo luận](book/13_final_report.ipynb) trình bày baseline, ablation study, confusion matrix, các chỉ số đánh giá và giới hạn của hai pipeline.

---

## 7. Thư viện & lưu ý phương pháp

| Phương pháp | Công cụ triển khai |
| :--- | :--- |
| Thống kê, ML và trực quan hóa | NumPy, Pandas, SciPy, Statsmodels, Scikit-learn, Matplotlib, Seaborn, Missingno |
| NLP và mất cân bằng | NLTK, Hugging Face Tokenizers, Imbalanced-learn |
| Binary Encoding | Tự cài bằng NumPy/Pandas |
| UMAP | Cài đặt xấp xỉ bằng NumPy/PyTorch, phục vụ học tập |
| Word Cloud | Tự bố trí bằng Matplotlib |
| Word2Vec | Skip-gram Negative Sampling tự cài bằng PyTorch |
| MiniLM | Hugging Face AutoModel, AutoTokenizer và mean pooling |

**Lưu ý phương pháp:**

- WeatherAUS chia theo ngày với temporal gap để hạn chế rò rỉ nhãn ngày tiếp theo; CV gồm 5 fold theo thời gian. Tiền xử lý được fit trên train hoặc fold train, không tái cân bằng test.
- IMDB giữ phân chia train/test chính thức. Vectorizer và các mô hình học từ dữ liệu huấn luyện; kết quả test dùng để đánh giá cấu hình.
- Các thực nghiệm nặng sử dụng mẫu cố định và random seed chính 42. Giới hạn mẫu và phần cứng ảnh hưởng đến tính khái quát của kết quả.
- Little's MCAR dựa trên giả định mô hình Gaussian; bác bỏ MCAR không tự chứng minh MAR hay MNAR. KS trên mẫu trước/sau loại ngoại lai có tính mô tả do các mẫu không độc lập.
- UMAP tự cài không được tuyên bố tương đương hoàn toàn với `umap-learn`. Loss Word2Vec giảm không đồng nghĩa chất lượng ngữ nghĩa hoặc F1 luôn tăng.
- Không khẳng định mọi bước tiền xử lý đều cải thiện mô hình; sử dụng baseline và ablation để phân tích tác động thực tế.

Công cụ AI được sử dụng để hỗ trợ mã nguồn, thiết kế thực nghiệm và diễn giải. Sinh viên có trách nhiệm kiểm tra kết quả và hiểu các phương pháp khi vấn đáp. Xem thêm [tài liệu tham khảo](book/references.md).
