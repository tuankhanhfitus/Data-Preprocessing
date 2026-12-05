"""Documentation-only update. Run from the existing project; does not execute notebooks."""
from pathlib import Path
import csv, json, re, hashlib, math
ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / 'book'
OUT = ROOT / 'data' / 'processed'
TAG = '<!-- documentation-review-v2.1 -->'
# Each item: code-cell anchor, interpretation, result table names and selected columns.
PLAN = {
'01': [
 ('01_normality', 'Các p-value nhỏ hơn 0,05 cho thấy có bằng chứng chống giả thuyết chuẩn; không bác bỏ không đồng nghĩa chứng minh chuẩn. Với mẫu lớn, sai khác nhỏ cũng có thể có ý nghĩa thống kê. Robust hoặc Quantile là ứng viên khi lệch mạnh; quyết định cuối dựa trên CV ở A4.', [('01_normality',['feature','n','p_value','scaling_candidate'])]),
 ('01_correlations','Pearson và Spearman đo hai dạng liên hệ khác nhau. Các cặp vượt ngưỡng 0,9 là ứng viên kiểm tra đa cộng tuyến, không phải lý do tự động xóa biến. Đối chiếu kết quả chọn đặc trưng ở A5.', [('01_correlations',['method','feature1','feature2','r'])]),
 ('01_mcar','Little kiểm tra giả thuyết MCAR trên biến số. Nếu p < 0,05 và thuật toán hội tụ, có bằng chứng chống MCAR dưới giả định của kiểm định; chưa thể phân biệt MAR với MNAR. Sự phụ thuộc theo trạm/ngày và phân phối phi chuẩn giới hạn cách diễn giải.', [('01_mcar',None)])],
'02': [('02_categorical_mode','RMSE được tính trên các ô số đã biết rồi che nhân tạo; không đánh giá trực tiếp các ô thiếu tự nhiên. Với biến phân loại, accuracy của mode là thước đo riêng, không so trực tiếp với RMSE.', [('02_imputation',['method','RMSE_standardized','RMSE_raw']),('02_categorical_mode',['feature','accuracy'])]),('02_imputation_stability','So sánh trung bình và độ lệch chuẩn qua ba mặt nạ cùng thiết kế. Ưu tiên RMSE chuẩn hóa thấp; nếu chênh lệch gần mức dao động giữa seed, không khẳng định phương pháp thắng ổn định. MCAR mô phỏng không đại diện đầy đủ cho MAR/MNAR.', [('02_imputation_stability',None)])],
'03': [('03_outliers','Tỷ lệ phát hiện phụ thuộc ngưỡng và định nghĩa ngoại lai. IQR và Z-score gắn cờ cả hàng khi bất kỳ biến nào vượt ngưỡng; Isolation Forest có contamination định trước, không phải ước lượng tỷ lệ lỗi thực.', [('03_outliers',None)]),('03_ks','Jaccard đo độ trùng tập ngoại lai; KS D càng lớn thì phân phối trước/sau càng khác. Vì hai mẫu lồng nhau, p-value chỉ dùng mô tả, không diễn giải như kiểm định hai mẫu độc lập.', [('03_ks',['method','feature','KS_D','p_value_descriptive'])]),('03_outlier_ablation','So sánh với baseline trên cùng test; đọc F1 cùng tỷ lệ lớp dương còn lại và recall. Xóa điểm cực trị có thể mất tín hiệu mưa thực. Không chọn detector dựa trên kết quả test.', [('03_outlier_ablation',None)])],
'04': [('04_levene','Levene kiểm tra phương sai giữa hai lớp, không phải kiểm định chuẩn. Scaling tuyến tính không tự đảm bảo đồng nhất phương sai; violin plot giúp kiểm tra độ lệch và đuôi. Kết quả holdout chỉ mô tả.', [('04_levene',['method','feature','p_value'])]),('04_encoding','Đọc VIF cùng số chiều và phương sai giải thích PCA. VIF lớn cho thấy khả năng đa cộng tuyến; mã nhị phân giảm số cột nhưng không bảo đảm giữ mọi quan hệ phân loại. Target Encoding cần fit từ dữ liệu quá khứ, không dùng nhãn validation.', [('04_encoding',None)]),('04_scaler_cv','So sánh F1 trung bình và độ lệch chuẩn trên cùng các fold theo ngày. Chọn scaler theo validation, không theo p-value Levene trên test. StandardScaler vẫn có thể phù hợp với dữ liệu không chuẩn.', [('04_scaler_cv',None)])],
'05': [('05_feature_cv','Đọc đường cong F1 theo số đặc trưng cùng baseline toàn bộ biến. Giảm chiều chỉ đáng chọn nếu đạt trade-off phù hợp; CV và holdout có thể khác vì phân phối thay đổi theo thời gian. Không chọn cấu hình theo holdout.', [('05_feature_cv',None),('05_holdout',None)]),('05_pca','PCA đo phương sai giữ lại, không trực tiếp đo khả năng phân loại. t-SNE và UMAP xấp xỉ dùng để khám phá lân cận, không chứng minh lớp tách biệt hay bảo toàn khoảng cách toàn cục. UMAP tự cài là bản học tập, không tuyên bố tương đương umap-learn.', [('05_pca',None)])],
'06': [('06_imbalance','Đọc Precision, Recall, F1-macro và AUC cùng nhau. Tái cân bằng có thể tăng Recall nhưng giảm Precision; test giữ tỷ lệ lớp tự nhiên. Các mẫu tổng hợp trong không gian đã mã hóa có thể không tương ứng bản ghi thời tiết thực.', [('06_imbalance',None)])],
'07': [('07_length','Mann–Whitney U so sánh phân phối hạng; p-value nhỏ không tự chứng minh khác biệt lớn. Đọc trung vị và rank-biserial cùng biểu đồ.', [('07_length',None)]),('07_zipf','TTR phụ thuộc kích thước corpus; so sánh hai lớp cần chú ý số token. Zipf được đánh giá trên các hạng đã chọn, R² cao không chứng minh luật đúng trên toàn bộ đuôi. Word cloud mô tả tần suất, không đo tầm quan trọng dự báo.', [('07_zipf',None)])],
'08': [('08_normalization','Đọc thay đổi kích thước từ vựng, khoảng cách Jaccard và độ dài qua từng bước. Giảm từ vựng không mặc nhiên tăng hiệu năng; giữ phủ định có ích cho cảm xúc. Kết quả là tác động tuần tự, không phải hiệu ứng độc lập.', [('08_normalization',None)])],
'09': [('09_tokenization','OOV thấp không đồng nghĩa biểu diễn tốt hơn: character/BPE có thể tạo chuỗi dài hơn, sentence-level có không gian từ vựng khác. So sánh OOV trên test với từ vựng học từ train; giữ độ chính xác hiển thị để tránh nhầm tỷ lệ rất nhỏ với 0.', [('09_tokenization',None)])],
'10': [('10_stopwords','Đọc MI trung bình và F1 cùng số chiều. MI trung bình có thể đổi do tập từ được giữ khác nhau; bỏ stop words có thể mất tín hiệu phủ định. Không chọn phương pháp chỉ vì giảm từ vựng.', [('10_stopwords',None)]),('10_morphology','Collision cao cho thấy nhiều dạng từ bị gộp, có thể giảm độ thưa nhưng cũng mất phân biệt ngữ nghĩa. So sánh F1 CV và độ lệch chuẩn với baseline không stemming; không dùng test để chọn morphology.', [('10_morphology',None)])],
'11': [('11_vectors','So sánh F1, số chiều, độ thưa, cosine cùng/khác lớp và silhouette. Embedding dense không bảo đảm phân loại tốt hơn; TF-IDF giữ tín hiệu từ cảm xúc trực tiếp. Loss SGNS giảm chỉ chứng minh tối ưu mục tiêu huấn luyện tiến triển. t-SNE không bảo toàn khoảng cách toàn cục.', [('11_vectors',None),('11_word2vec_loss',None)])],
'12': [('12_semantics','So sánh trên cùng mẫu test và mô hình Linear SVM. MiniLM ít chiều hơn nhưng pretrained trên nhiệm vụ khác; trung bình các đoạn dài có thể làm loãng tín hiệu cảm xúc. Silhouette phân cụm và F1 phân loại đo mục tiêu khác nhau.', [('12_semantics',None)]),('12_matched_dimensions','Cùng số chiều giúp kiểm soát một biến gây nhiễu trong K-Means, nhưng không làm hai không gian có hình học giống nhau. Không kết luận một biểu diễn luôn vượt trội từ một lần thử.', [('12_matched_dimensions',None)])],
'13': [('13_tabular_ablation','Đọc từng thay đổi so với baseline, cùng train/test. Các hiệu ứng không cộng tuyến tính vì có tương tác; kết quả test mô tả cấu hình đã chọn bằng validation. Confusion Matrix giúp đọc lỗi bỏ sót và báo nhầm. Thời gian fit phụ thuộc phần cứng và không bao gồm mọi bước ngoài pipeline.', [('13_tabular_ablation', ['method','precision','recall','F1_binary','F1_macro','AUC_ROC','dimensions']),('13_text_ablation',['method','precision','recall','F1_macro','AUC_ROC','dimensions'])])]
}
def fmt(v):
    try:
        x=float(v)
        if math.isfinite(x): return f'{x:.6g}'
    except (ValueError,TypeError): pass
    return str(v).replace('|','\\|').replace('\n',' ')
def table(name,cols):
    with (OUT/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); rows=list(reader); cols=cols or reader.fieldnames
    if not cols or any(c not in reader.fieldnames for c in cols): raise ValueError(f'Unexpected CSV schema: {name}')
    # Avoid very long duplicate tables: summary plus a clearly marked excerpt.
    limit=12
    lines=[f'**{name}** (trích {min(limit,len(rows))}/{len(rows)} dòng; bảng đầy đủ ở ô kết quả hoặc CSV).','', '| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    lines += ['| '+' | '.join(fmt(r[c]) for c in cols)+' |' for r in rows[:limit]]
    return '\n'.join(lines)
def numeric_summary(name):
    # Only rank results actually present; no invented values or model selection on test.
    specs={'02_imputation_stability':('method','RMSE_mean',False), '03_outliers':('method','fraction',True), '04_scaler_cv':('method','F1_mean',True), '05_feature_cv':('method','F1_mean',True), '06_imbalance':('method','F1_macro',True), '09_tokenization':('method','OOV_rate',False), '10_morphology':('method','CV_F1_macro_mean',True), '11_vectors':('method','F1_macro',True), '12_semantics':('method','F1_macro',True)}
    with (OUT/f'{name}.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if name in ('13_tabular_ablation','13_text_ablation'):
        metric='F1_binary' if name=='13_tabular_ablation' else 'F1_macro'
        a=next(r for r in rows if r['method']=='Baseline'); b=next(r for r in rows if r['method']=='Final')
        x,y=float(a[metric]),float(b[metric]); return f'Baseline {metric} = {x:.4f}; Final = {y:.4f}; chênh lệch {(y-x)*100:+.2f} điểm phần trăm trên holdout này.'
    if name not in specs: return ''
    label,metric,high=specs[name]; valid=[]
    for r in rows:
        try:
            v=float(r[metric]);
            if math.isfinite(v): valid.append((v,r[label]))
        except (KeyError,ValueError,TypeError): continue
    if not valid: return ''
    valid.sort(key=lambda t:t[0],reverse=high); v,l=valid[0]; direction='cao nhất' if high else 'thấp nhất'
    return f'Trong bảng này, {l} có {metric} {direction} ({v:.6g}). Đây là mô tả kết quả quan sát, không phải bằng chứng ưu thế phổ quát.'

def cell_text(c):
    s=c.get('source',''); return ''.join(s) if isinstance(s,list) else s

def build():
    updates={}
    for prefix,items in PLAN.items():
        files=list(BOOK.glob(prefix+'_*.ipynb'))
        if len(files)!=1: raise ValueError(f'Expected one notebook for {prefix}')
        p=files[0]; nb=json.loads(p.read_text(encoding='utf-8')); old=[c for c in nb['cells'] if not (c['cell_type']=='markdown' and TAG in cell_text(c))]; cells=[]; seen=set()
        for c in old:
            cells.append(c)
            if c['cell_type']!='code': continue
            for anchor,comment,tables in items:
                if f"save_table('{anchor}'" not in cell_text(c): continue
                text=TAG+'\n\n### Nhận xét kết quả — '+anchor.replace('_',' ')+'\n\n'+comment+'\n\n'+ '\n\n'.join(table(*t)+'\n\n'+numeric_summary(t[0]) for t in tables)+'\n'
                new={'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)}
                if nb.get('nbformat_minor',0)>=5: new['id']=hashlib.sha256(anchor.encode()).hexdigest()[:12]
                cells.append(new); seen.add(anchor)
        if seen!={x[0] for x in items}: raise ValueError(f'Missing anchors: {p.name}: {seen}')
        assert [c for c in old if c['cell_type']=='code']==[c for c in cells if c['cell_type']=='code']
        nb['cells']=cells; updates[p]=json.dumps(nb,ensure_ascii=False,indent=1)+'\n'
    readme=ROOT/'README.md'; original=readme.read_text(encoding='utf-8')
    # Preserve the student's existing introduction and identity; replace only the documentation body.
    intro=re.split(r'^##\s',original,maxsplit=1,flags=re.M)[0].strip()
    intro=re.sub(r'(?m)^-\s*Website[^\n]*', '- Website nộp bài: https://tuankhanhfitus.github.io/Data-Preprocessing/index.html',intro)
    if 'tuankhanhfitus.github.io' not in intro: intro+='\n\nWebsite: https://tuankhanhfitus.github.io/Data-Preprocessing/index.html'
    updates[readme]=intro+'\n\n'+(ROOT/'scripts'/'documentation_readme_body.md').read_text(encoding='utf-8')
    updates[ROOT/'VALIDATION.md']=(ROOT/'scripts'/'documentation_validation.md').read_text(encoding='utf-8')
    return updates
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--check',action='store_true'); args=p.parse_args()
    updates=build()
    if not args.check:
        for path,content in updates.items(): path.write_text(content,encoding='utf-8')
    print(('Checked' if args.check else 'Updated')+f' {len(updates)} files; {sum(map(len,PLAN.values()))} Markdown analyses; code cells and outputs preserved.')
