# Data Preprocessing — WeatherAUS & IMDB

Đồ án cá nhân — Data Mining and Applications, HCMUS.

- Họ tên: **Nguyễn Tuấn Khanh**
- MSSV: **24127415**
- Website nộp bài: [`https://<github-username>.github.io/Data-Preprocessing/` (sau deploy)](https://tuankhanhfitus.github.io/Data-Preprocessing/)
- [Đề bài HCMUS](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)

## Dữ liệu

- [WeatherAUS](https://huggingface.co/datasets/AiiN-aini/weatherAUS): dữ liệu quan trắc thời tiết, gồm thuộc tính số và danh mục; nhãn RainTomorrow. Notebook kiểm tra điều kiện số hàng, cột, tỷ lệ thiếu khi tải.
- [IMDB](https://huggingface.co/datasets/stanfordnlp/imdb): 50.000 đánh giá có nhãn, 25.000 train và 25.000 test; bỏ phần unsupervised. Giữ split chính thức.
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): mô hình pretrained cho phần nâng cao.

Dữ liệu được tải trong `src/common.py` (import từ notebook). Hugging Face tự cache; không commit dữ liệu thô. Có thể đặt `weatherAUS.csv` gốc vào `data/raw/`. Cần Internet khi chạy lần đầu để tải dataset, model, tài nguyên NLTK.

## Cấu trúc

```text
Data-Preprocessing/
├── .github/workflows/deploy.yml
├── book/                     # Jupyter Book v1
│   ├── _config.yml, _toc.yml, index.md
│   ├── 01_tabular_eda.ipynb ... 06_class_imbalance.ipynb
│   ├── 07_text_eda.ipynb ... 12_sentence_transformer.ipynb
│   ├── 13_final_report.ipynb
│   └── references.md
├── src/                      # tải dữ liệu, thống kê, mô hình
├── scripts/run_all.py         # chạy notebook theo thứ tự
├── tests/test_core.py
├── data/{raw,processed}/      # không theo dõi dữ liệu bằng Git
├── requirements.txt
└── README.md
```

## Cài đặt Windows 11 / PowerShell

Cài Python **3.11** 64-bit và Git, mở thư mục dự án trong VS Code:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

Nếu PowerShell chặn activation, chạy `Set-ExecutionPolicy -Scope Process Bypass` rồi activate lại. Linux/macOS: `python3.11 -m venv .venv`, `source .venv/bin/activate`. Không cần GPU, nhưng nên có RAM 16GB và đủ ổ trống. Full run có thể tốn nhiều giờ tùy cấu hình.

## Chạy notebook và build book

```powershell
python scripts/run_all.py
jupyter-book build book --all
python -m http.server 8000 --directory book/_build/html
```

Mở `http://localhost:8000`. Chạy riêng nếu cần: `python scripts/run_all.py --only 04` (sau đó chạy lại 13 khi đã chạy đủ chương). Script chạy notebook bằng kernel Python của môi trường và dừng ở lỗi đầu tiên. `_config.yml` tắt tự thực thi khi build để tránh chạy hai lần: **phải chạy script trước build**. CSV kết quả ở `data/processed/`; notebook lưu output thực. `--smoke --no-save` chỉ dùng dữ liệu giả kiểm thử, kết quả lưu tách riêng `data/smoke/`, không nộp.

## Thiết kế và giới hạn

- Seed 42, EDA trên train chưa tiền xử lý, kiểm tra kích thước dữ liệu gốc. WeatherAUS chia theo ngày (80% ngày đầu train, 20% ngày cuối test); 5-fold TimeSeriesSplit cho lựa chọn đặc trưng. Bỏ nhãn thiếu, loại Date khỏi đặc trưng. Imputation dùng tập validation theo thời gian và mask đúng 10% ô đã quan sát.
- Giới hạn mẫu train 12.000, outliers 5.000, test 5.000; IMDB 10.000 train/5.000 test, MiniLM 4.000/2.000, t-SNE tối đa 1.200. Có thể chỉnh tại `src/common.py`, notebook 12. EDA dùng toàn train. Các giới hạn nhằm chạy trên CPU.
- Fit scaler, imputer, encoder, vectorizer trên train hoặc fold train. Không resample test. Target Encoding cross-fitting nội bộ xáo trộn fold, không mô phỏng dự báo online. MICE benchmark dùng 5 posterior draws, pipeline cuối dùng một point estimator nếu MICE thắng.
- MCAR chỉ xét biến số và giả định Gaussian; không dùng p-value để khẳng định MAR hoặc MNAR. KS trước/sau loại ngoại lai mang tính mô tả do mẫu phụ thuộc; Levene so phương sai giữa lớp. RMSE chuẩn hóa giúp so giữa đơn vị khác nhau.
- Kết quả độc lập có thể không cộng dồn; chương 13 dùng cấu hình thắng theo validation, không chọn theo test. Tự đọc kết quả và bổ sung thảo luận cụ thể trước nộp.

## Deploy GitHub Pages

1. Điền họ tên/MSSV tại README, `book/index.md`, author trong `book/_config.yml`.
2. Tạo public repository `Data-Preprocessing` trên GitHub cá nhân, không tạo README sẵn. Tại root:

```powershell
git init
git add .
git commit -m "Implement tabular and text preprocessing experiments"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Data-Preprocessing.git
git push -u origin main
```

3. Settings → Pages → Build and deployment → Source: GitHub Actions. Actions → Build and deploy Jupyter Book → Run workflow nếu cần.
4. Workflow cài thư viện, chạy tests, notebook, build và deploy. Nếu CI vượt giới hạn, chạy đầy đủ ở máy cá nhân, kiểm tra output, chuyển Pages sang Deploy from a branch (gh-pages), chạy `ghp-import -n -p -f book/_build/html`. Không trộn hai chế độ.
5. Chỉ nộp URL thực từ Settings → Pages sau khi mở được trong cửa sổ ẩn danh; không nộp URL repository. Giữ link tới hết kỳ chấm.

## Đối chiếu yêu cầu

| Yêu cầu | Chương |
|---|---|
| Phân phối, tương quan, missingno, Little MCAR | 01 |
| Mean, median, mode, KNN 3/5/10, MICE, RMSE MCAR | 02 |
| IQR, Z-score, IF 3 contamination, LOF 3 k, DBSCAN, Jaccard, KS | 03 |
| MinMax, Standard, Robust, Quantile uniform/normal, Levene, violin, OneHot, Ordinal, Target OOF, Binary, Frequency, VIF | 04 |
| ANOVA, chi-square, MI, RF, GB, RFE 5-fold, PCA, t-SNE, UMAP | 05 |
| SMOTE, ADASYN, Under-sampling, 4 metrics | 06 |
| Mann-Whitney, length, top-50, word cloud, TTR, Zipf | 07 |
| Chuẩn hóa từng bước, vocabulary và length | 08 |
| Word, sentence, character, BPE, OOV | 09 |
| Stopwords, MI, NB, Porter, Snowball, WordNet, collision, Logistic 5-fold | 10 |
| BoW, TF-IDF 1–3, Word2Vec, sparsity, cosine, t-SNE, silhouette | 11 |
| MiniLM, K-Means, Linear SVM | 12 |
| Tổng hợp, pipeline cuối, giới hạn | 13 |

## Kiểm chứng và liêm chính

Bản nguồn có code và lý thuyết; số liệu thật chỉ sinh khi chạy notebook. Môi trường tạo nguồn không truy cập được Hugging Face và thiếu một số thư viện: chưa xác nhận toàn bộ runtime, chưa build HTML và chưa deploy. Xem `VALIDATION.md`. Không xem bản chưa chạy là đồ án sẵn sàng nộp. AI hỗ trợ code và thiết kế; sinh viên cần hiểu thuật toán, kiểm tra và bổ sung phân tích thực nghiệm của bản thân.
