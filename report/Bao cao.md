# Báo cáo phân tích dữ liệu MRI mô phỏng và dự đoán nhãn chẩn đoán `DX`

**Người thực hiện:** Trần Đức Kiên | **MSSV:** 25020206

> **Tóm tắt.** Báo cáo trình bày kết quả phân tích bảy tệp dữ liệu MRI mô phỏng theo cấu trúc nghiên cứu ADNI (mỗi tệp gồm 2.175 dòng), tập trung vào bài toán phân loại ba nhãn chẩn đoán `CN`, `MCI` và `AD` trên bảng `01_mri_summary_dx.csv`. Quy trình sử dụng phép chia phân tầng theo `SYNTH_ID` (`60/20/20`, `random_state = 42`) và khóa riêng tập kiểm tra (`n = 435`) để tránh rò rỉ dữ liệu. Trên bảng `01`, các mô hình học máy đạt Macro-F1 từ `0,5017` đến `0,5353` (cao hơn mốc `Dummy` là `0,2056`); việc bật `class_weight='balanced'` nâng khả năng phát hiện lớp thiểu số `AD` lên `63,8%` đến `69,6%`, song phần lớn sai số vẫn tập trung quanh vùng chồng lấn hình thái giữa `MCI` và hai lớp biên. Trong thí nghiệm đối chứng giữa dữ liệu đa phương thức đầy đủ (`04`) và dữ liệu thiếu (`05`), việc bổ sung `APOE4`, mạng `Default`, CSF và PET giúp Macro-F1 tăng lên `0,6084` đến `0,6271`. Đáng chú ý, tỷ lệ thiếu ít nhất một chỉ số sinh học hoặc PET tăng dần theo mức độ bệnh (`p = 0,0127`), khiến cờ chỉ báo thiếu có nguy cơ tạo đường tắt phụ thuộc nguồn dữ liệu và cần được kiểm định thêm trên tệp bệnh viện ngoài `06`.

## Tổng quan bài toán, phương pháp và kết quả chính

Mục tiêu của bài đánh giá là khảo sát cấu trúc bảy bảng dữ liệu MRI mô phỏng theo chuẩn ADNI, xây dựng quy trình dự đoán nhãn chẩn đoán ba lớp (`CN`: bình thường, `MCI`: suy giảm nhận thức nhẹ, `AD`: Alzheimer), phân tích nguyên nhân sai số và đánh giá tác động của dữ liệu thiếu trên cùng tập cá nhân nội bộ. **Đầu vào (Input)** của bài toán chính trên bảng `01_mri_summary_dx.csv` gồm 10 đặc trưng sạch (`AGE`, `PTGENDER`, `PTEDUCAT`, sáu tỷ lệ `*_ICV_ratio` và `ICV`); ở thí nghiệm đa phương thức (`04` so với `05`), đầu vào mở rộng lên 18 đặc trưng khi bổ sung `APOE4`, bốn tiểu vùng mạng `Default`, ba chỉ số CSF (`ABETA`, `TAU`, `PTAU`) và hai chỉ số PET (`AMYLOID_PET`, `FDG`). Các cột `SYNTH_ID`, `SYNTH_COHORT`, `DX_AD_CN`, `MMSE` và sáu thể tích gốc đa cộng tuyến đều bị loại khỏi đầu vào. **Đầu ra (Output)** gồm nhãn dự đoán `DX` thuộc `{CN, MCI, AD}` cho từng mẫu kiểm tra, ma trận nhầm lẫn 3×3, các thước đo `Macro-F1`, `Balanced Accuracy`, `Recall` từng lớp, cùng chẩn đoán lỗi và sai số tái tạo ô thiếu.

*Bảng 0. Tóm tắt định hướng phương pháp và kết quả chính trên tập test đã khóa (n = 435).*

| Thành phần / Định hướng | Phương pháp áp dụng | Kết quả chính trên test (n = 435) |
| --- | --- | --- |
| 1. Quy trình sạch & chia dữ liệu | Kiểm tra trùng SYNTH_ID, khóa chia phân tầng 60/20/20 (random_state = 42), bọc tiền xử lý trong ColumnTransformer + Pipeline (chỉ fit trên train). | Train = 1.305, val = 435, test = 435 (0 ID trùng giữa các tập); 15/15 kiểm tra logic/nhiễu PASS. |
| 2. Mô hình bảng 01 (MRI tổng hợp) | So sánh Dummy baseline với LogisticRegression (alpha = 1/C), RandomForest (300 cây) và HistGradientBoosting; thử class_weight='balanced'. | Dummy F1 = 0,2056; HistGB F1 = 0,5353 (Rec AD 0,3333); LogReg bal F1 = 0,5131 (Rec AD 0,6957); RF bal F1 = 0,5017 (Rec AD 0,6377). |
| 3. Đa phương thức đầy đủ (04) | Giữ cố định tập chia SYNTH_ID và hai mô hình chốt (LogReg bal, RF bal), mở rộng từ 10 đặc trưng (01) lên 18 đặc trưng đa phương thức (04). | LogReg F1: 0,5131 → 0,6084 (+0,0953); RF F1: 0,5017 → 0,6193 (+0,1176); Rec AD tăng lên 0,7101–0,7391. |
| 4. Dữ liệu thiếu & điền thiếu (05) | Đối chiếu 05 với gốc 04 bằng 4 cách điền thiếu chỉ fit trên train: Median, Median+Ind, IterativeImputer, Iterative+Ind. | Iterative tái tạo tốt hơn Median (R² = 0,28–0,62 so với ≈ 0); LogReg Iter+Ind đạt F1 = 0,6271 (cảnh báo shortcut trên 06). |

## 1. Hiểu dữ liệu, từ điển cột và phân tích khám phá (EDA)

### 1.1. Tổng quan bảy tệp dữ liệu và kiểm tra trùng lặp `SYNTH_ID`

Bộ dữ liệu gồm bảy tệp CSV cùng chứa 2.175 dòng và không có mã `SYNTH_ID` trùng lặp trong phạm vi từng tệp (Bảng 1). Khi chỉ xét các ô trống ngoài cột nhãn phụ `DX_AD_CN`, năm tệp `01`, `02`, `03`, `03b`, `04` đều đầy đủ hoàn toàn; chỉ `05_multimodal_missing.csv` (1.606 ô thiếu đầu vào, `2,38%`) và `06_external_hospital.csv` (2.564 ô thiếu đầu vào, `3,80%`) thực sự có dữ liệu thiếu ở đặc trưng.

*Bảng 1. Tổng quan bảy tệp dữ liệu được cấp.*

| Tên tệp | Dòng | Cột | ID duy nhất | Cột có thể làm đích | Ô thiếu tổng | Trừ DX_AD_CN |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 01_mri_summary_dx.csv | 2.175 | 19 | 2.175 | DX, DX_AD_CN | 969 (2,34%) | 0 (0,00%) |
| 02_mri_summary_mmse.csv | 2.175 | 18 | 2.175 | MMSE | 0 (0,00%) | 0 (0,00%) |
| 03_cortical_thickness_reduced.csv | 2.175 | 37 | 2.175 | DX, DX_AD_CN, MMSE | 969 (1,20%) | 0 (0,00%) |
| 03b_cortical_thickness_full.csv | 2.175 | 254 | 2.175 | DX, DX_AD_CN, MMSE | 969 (0,18%) | 0 (0,00%) |
| 04_multimodal_complete.csv | 2.175 | 32 | 2.175 | DX, DX_AD_CN, MMSE | 969 (1,39%) | 0 (0,00%) |
| 05_multimodal_missing.csv | 2.175 | 32 | 2.175 | DX, DX_AD_CN, MMSE | 2.575 (3,70%) | 1.606 (2,38%) |
| 06_external_hospital.csv | 2.175 | 32 | 2.175 | DX, DX_AD_CN, MMSE | 3.538 (5,08%) | 2.564 (3,80%) |

Sáu bảng nội bộ (`01` đến `05`) dùng chung chính xác 2.175/2.175 mã `SYN_INT_*`, với `max_abs_diff = 0,0` trên toàn bộ cột chung (bao gồm 30 vùng vỏ não của `03` so với `03b` và 5 chỉ số mạng `Default` của `03b` so với `04`). Riêng `06_external_hospital.csv` (`SYN_EXT_*`) có 0 ID trùng với nhóm nội bộ. Do đó, khi ghép bảng nội bộ phải nối theo `SYNTH_ID`, chia `train/val/test` một lần duy nhất trên danh sách ID dùng chung và giữ tách biệt tệp `06` để kiểm định ngoài.

### 1.2. Tóm tắt từ điển dữ liệu theo nhóm cột

Các cột được phân thành bảy nhóm chính (bảng chi tiết tại Phụ lục A): định danh và nguồn cohort (`SYNTH_ID`, `SYNTH_COHORT`), nhân khẩu học và di truyền (`AGE`, `PTGENDER`, `PTEDUCAT`, `APOE4`), bảy thể tích MRI tổng hợp (`Ventricles`, `Hippocampus`, `WholeBrain`, `Entorhinal`, `Fusiform`, `MidTemp`, `ICV`), sáu tỷ lệ `*_ICV_ratio`, các đặc trưng độ dày vỏ não Schaefer 2018 (200 vùng ở `03b`, 30 vùng ở `03`), năm dấu ấn CSF/PET (`ABETA`, `TAU`, `PTAU`, `AMYLOID_PET`, `FDG`) và ba cột nhãn (`DX`, `DX_AD_CN`, `MMSE`). Do không có tài liệu metadata gốc kèm theo, các đơn vị như mm³ (MRI), mm (vỏ não), pg/mL (CSF) và SUVR (PET) được đánh dấu là suy luận theo chuẩn ADNI/FreeSurfer. Các công thức dẫn xuất đều khớp khi kiểm chứng bằng code (`*_ICV_ratio` có sai số tối đa `5,35e-8`; các biến tổng hợp mạng `03b` có sai số tối đa `7,50e-8`).

Để trực quan hóa bối cảnh giải phẫu và đối chiếu các bộ dữ liệu mở tham chiếu (**ADNI**, **OASIS 1–4**, **AIBL**, **PPMI**), Hình 1 minh họa ảnh MRI T1 thực tế qua ba giai đoạn `CN`, `MCI`, `AD` cùng so sánh giải phẫu vùng hồi hải mã, entorhinal và não thất; Hình 2 minh họa bản đồ 7 mạng lưới chức năng Schaefer 2018 tương ứng với các bảng vỏ não `03` và `03b`.

![Hình 1a — MRI T1 ADNI (Normal, MCI, AD), Chandra et al. 2019 (CC BY 4.0)](../outputs/reference_brains/adni_control_mci_ad_t1.jpg)
![Hình 1b — So sánh giải phẫu não Bình thường vs Alzheimer, NIH/NIA (Public Domain)](../outputs/reference_brains/nia_normal_vs_ad_brain.jpg)
![Hình 2 — Bản đồ phân vùng vỏ não 7 mạng lưới Schaefer 2018 (ThomasYeoLab)](../outputs/reference_brains/schaefer2018_7network_atlas.png)

### 1.3. Phân tích khám phá bảng `01` trên tập phát triển (`dev`, n = 1.740)

Toàn bộ phân tích có sử dụng nhãn `DX` chỉ chạy trên `dev = train + val` (`n = 1.740`) sau khi khóa riêng tập `test` (`n = 435`).

**Phát hiện 1 (mất cân bằng lớp `DX`).** Trên toàn bảng `01`, `MCI` chiếm `44,55%` (969 mẫu), `CN` chiếm `39,45%` (858 mẫu) và `AD` chỉ chiếm `16,00%` (348 mẫu). Một bộ dự đoán luôn trả về `MCI` vẫn đạt Accuracy `44,6%` dù bỏ sót toàn bộ ca `AD`. Vì vậy, báo cáo dùng `Macro-F1`, `Balanced Accuracy` và `Recall` từng lớp làm thước đo chính và thử nghiệm `class_weight='balanced'` trên `validation`.

![Hình 3](../outputs/figures/fig01_dx_distribution.png)

**Phát hiện 2 (xu hướng đơn điệu và chồng lấn `MCI`).** Các tỷ lệ MRI biến đổi đúng chiều thoái hóa thần kinh từ `CN` sang `MCI` sang `AD` (Bảng 2, Hình 4), trong khi `ICV` (`p = 0,906`) và `PTEDUCAT` (`p = 0,972`) gần như không phân biệt lớp. Dù vậy, khoảng tứ phân vị của `MCI` chồng lấn sâu với cả `CN` lẫn `AD`, báo hiệu sai số mô hình sẽ tập trung quanh ranh giới `MCI`.

*Bảng 2. Trung vị (IQR) một số đặc trưng tiêu biểu theo DX trên tập dev (n = 1.740).*

| Đặc trưng | CN (n = 686) | MCI (n = 775) | AD (n = 279) | Cohen's d (AD-CN) | Kruskal p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hippocampus_ICV_ratio | 0,00461 (0,00042) | 0,00440 (0,00044) | 0,00419 (0,00045) | -1,19 | 2.71e-56 |
| Entorhinal_ICV_ratio | 0,00237 (0,00027) | 0,00225 (0,00027) | 0,00213 (0,00024) | -1,15 | 3.64e-52 |
| Ventricles_ICV_ratio | 0,02325 (0,00722) | 0,02556 (0,00685) | 0,02794 (0,00763) | 0,90 | 4.62e-37 |
| MidTemp_ICV_ratio | 0,01296 (0,00090) | 0,01265 (0,00102) | 0,01229 (0,00114) | -0,93 | 1.92e-36 |
| WholeBrain_ICV_ratio | 0,67394 (0,03566) | 0,66562 (0,03178) | 0,65306 (0,03563) | -0,78 | 6.33e-25 |
| AGE | 72,95 (4,59) | 73,80 (4,57) | 74,23 (4,93) | 0,46 | 2.00e-09 |
| ICV | 1.527.159 (89.846) | 1.528.115 (91.445) | 1.529.899 (94.437) | 0,03 | 0,9060 |
| PTEDUCAT | 16,00 (2,00) | 16,00 (2,00) | 16,00 (2,00) | -0,02 | 0,9720 |

![Hình 4](../outputs/figures/fig02_mri_by_dx_boxplots.png)

**Phát hiện 3 (đa cộng tuyến thể tích gốc và `*_ICV_ratio`).** Tương quan Pearson giữa cặp gốc và tỷ lệ rất cao (`Ventricles`: `0,9829`, `Entorhinal`: `0,8871`, `Hippocampus`: `0,8371`, `Fusiform`: `0,7547`, `MidTemp`: `0,7491`). Nam giới (`n = 883`) cũng có trung vị `ICV` (`1.543.854`) cao hơn nữ giới (`n = 857`; `1.510.868`) dù tỷ lệ bệnh gần tương đồng (`AD`: `16,99%` so với `15,05%`). Do đó, mô hình chính ưu tiên sáu tỷ lệ `*_ICV_ratio` cùng biến nhân khẩu học và kiểm tra thêm/bớt cột `ICV` trên `validation`.

![Hình 5a](../outputs/figures/fig03_correlation_heatmap.png)
![Hình 5b](../outputs/figures/fig04_gender_icv_and_raw_vs_ratio.png)

## 2. Đánh giá dữ liệu thiếu và nhiễu (`04` so với `05`)

### 2.1. Mức độ thiếu theo cột, giải thích `DX_AD_CN` và phân tích theo `DX`

Ở bảng `05`, `1.174/2.175` mẫu (`53,98%`) thiếu ít nhất một trong năm cột sinh học/PET (`13,75%` đến `15,68%` mỗi cột; Bảng 3). Toàn bộ 969 ô trống ở `DX_AD_CN` ứng chính xác với 969 ca `MCI` (thiếu có cấu trúc, không phải lỗi dữ liệu). Tương quan đồng thiếu giữa năm cột sát `0` (`-0,035` đến `+0,057`, Hình A.1), khác với dữ liệu ADNI thực tế nơi bộ ba CSF thường cùng thiếu. Trên `dev`, xét từng cột riêng lẻ chưa có cột nào đạt `p < 0,05`, nhưng xét chỉ số thiếu ít nhất một biến thì tỷ lệ tăng dần từ `CN` (`342/686 = 49,85%`) lên `MCI` (`425/775 = 54,84%`) và `AD` (`167/279 = 59,86%`, `χ² = 8,737`, `p = 0,0127`). Đối chứng từ `04` cũng cho thấy `ABETA` bị ẩn có xu hướng thấp hơn nhẹ (`p = 0,082`) và `TAU` bị ẩn cao hơn nhẹ (`p = 0,078`). Giới hạn của bằng chứng là chưa có nhật ký nguyên nhân bỏ xét nghiệm nên chưa thể phân tách dứt khoát MAR và MNAR.

*Bảng 3. Tỷ lệ thiếu ở bảng 05 trên toàn mẫu và theo nhóm DX trên dev.*

| Biến / Chỉ số | Toàn mẫu 05 | CN (dev) | MCI (dev) | AD (dev) | p-value (χ²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ABETA | 299 (13,75%) | 83/686 (12,1%) | 107/775 (13,8%) | 46/279 (16,5%) | 0,1893 |
| TAU | 314 (14,44%) | 86/686 (12,5%) | 126/775 (16,3%) | 42/279 (15,1%) | 0,1288 |
| PTAU | 316 (14,53%) | 96/686 (14,0%) | 105/775 (13,6%) | 54/279 (19,4%) | 0,0517 |
| AMYLOID_PET | 336 (15,45%) | 95/686 (13,8%) | 126/775 (16,3%) | 48/279 (17,2%) | 0,3026 |
| FDG | 341 (15,68%) | 97/686 (14,1%) | 127/775 (16,4%) | 49/279 (17,6%) | 0,3214 |
| Thiếu ≥ 1 biến | 1.174 (53,98%) | 342/686 (49,9%) | 425/775 (54,8%) | 167/279 (59,9%) | 0,0127 |

![Hình 6](../outputs/figures/fig05_missingness_overview.png)

### 2.2. Kiểm tra nhiễu, bất nhất và điểm ngoại lệ

Toàn bộ 15/15 phép kiểm tra logic, công thức, miền sinh học và tính nhất quán nhãn đều đạt `PASS` với 0 dòng vi phạm (Bảng A.2); các ô không thiếu của `05` khớp tuyệt đối `04` (`max_diff = 0,0`). Ngoại lệ IQR chỉ chiếm `0,18%` đến `1,70%` mỗi biến và phản ánh các ca nặng thật (4/4 ngoại lệ `MMSE` và 4/6 ngoại lệ `AMYLOID_PET` trên `dev` là `AD`) nên được giữ nguyên.

### 2.3. Chiến lược xử lý dữ liệu thiếu cho bảng `05`

Phương án đề xuất ban đầu là `SimpleImputer(strategy='median', add_indicator=True)` đặt trong `Pipeline`, chỉ `.fit()` trên `train` và `.transform()` lên dữ liệu mới. Rủi ro giảm phương sai, bỏ qua tương quan liên biến và khả năng cờ báo thiếu phụ thuộc nguồn dữ liệu được kiểm chứng trực tiếp ở Phần 4.

## 3. Thiết lập mô hình, đánh giá trên tập kiểm tra và phân tích lỗi

### 3.1. Chia dữ liệu và chọn cấu hình trên `validation`

Bài toán dự đoán 3 lớp `DX` trên bảng `01` loại bỏ `SYNTH_ID`, `DX_AD_CN` (`MMSE` không có mặt). Bảng 4 trình bày số lượng mẫu mỗi lớp sau khi chia phân tầng (`random_state = 42`). Trên `validation`, bộ `demo+ratios+ICV` (10 cột) đạt trung bình best Macro-F1 `0,4655`, cao hơn `demo+ratios` (`0,4544`).

*Bảng 4. Phân bố các lớp DX trong từng phần chia dữ liệu.*

| Tập dữ liệu | Tổng mẫu | Tỷ lệ | CN | MCI | AD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ bảng 01 | 2.175 | 100,0% | 858 (39,45%) | 969 (44,55%) | 348 (16,00%) |
| Phát triển (dev = train + val) | 1.740 | 80,0% | 686 (39,43%) | 775 (44,54%) | 279 (16,03%) |
| Huấn luyện (train) | 1.305 | 60,0% | 515 (39,46%) | 581 (44,52%) | 209 (16,02%) |
| Kiểm định nội bộ (val) | 435 | 20,0% | 171 (39,31%) | 194 (44,60%) | 70 (16,09%) |
| Kiểm tra cuối (test, đã khóa) | 435 | 20,0% | 172 (39,54%) | 194 (44,60%) | 69 (15,86%) |

![Hình 7](../outputs/figures/fig07_val_model_comparison.png)

### 3.2. Kết quả đánh giá trên tập `test` đã khóa (`n = 435`)

*Bảng 5. Kết quả đối chiếu giữa validation và test đã khóa trên bảng 01.*

| Mô hình (đã chốt) | VAL F1 | TEST F1 | BalAcc | Accuracy | Rec CN | Rec MCI | Rec AD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy(most_frequent) | 0,2056 | 0,2056 | 0,3333 | 0,4460 | 0,0000 | 1,0000 | 0,0000 (0/69) |
| LogReg(a=0.1, bal) | 0,4546 | 0,5131 | 0,5684 | 0,5264 | 0,6744 | 0,3351 | 0,6957 (48/69) |
| RF(d=6, bal) | 0,4679 | 0,5017 | 0,5398 | 0,5080 | 0,6105 | 0,3711 | 0,6377 (44/69) |
| HistGB(d=3, none) | 0,4741 | 0,5353 | 0,5167 | 0,5655 | 0,5930 | 0,6237 | 0,3333 (23/69) |

![Hình 8](../outputs/figures/fig08_test_confusion_matrices.png)

`HistGB(d=3, none)` đạt Macro-F1 (`0,5353`) và Accuracy (`0,5655`) cao nhất nhưng bỏ sót 46/69 ca `AD` (`66,7%`). Hai mô hình cân bằng trọng số phát hiện `63,8%` đến `69,6%` ca `AD`, đổi lại giảm Recall ở lớp `MCI`. Điểm `test` cao hơn `val` khoảng `+0,03` đến `+0,06` phù hợp với dao động lấy mẫu tự nhiên ở `n = 435`.

### 3.3. Phân tích lỗi sâu trên `RF(d=6, bal)`

Trong 194 ca `MCI` trên `test`, mô hình đoán đúng 72 (`37,1%`), nhầm `CN` 70 (`36,1%`) và nhầm `AD` 52 (`26,8%`). Nhóm `MCI → CN` có hồi hải mã lớn hơn (`0,00466` so với `0,00435`, `p < 1e-4`) và não thất nhỏ hơn (`0,02186` so với `0,02466`); nhóm `MCI → AD` lại teo rõ hơn (`0,00408`) và lớn tuổi hơn (`74,67` so với `71,86`). Trong 69 ca `AD`, 25 ca bị bỏ sót (`36,2%`: 18 → `MCI`, 7 → `CN`) có trung vị `Hippocampus_ICV_ratio = 0,00436` (so với `0,00390` ở nhóm đoán đúng, `p < 1e-4`), gần trùng nhóm `MCI` đúng (`0,00435`). Ba đặc trưng quan trọng nhất trên `train` là `Hippocampus_ICV_ratio` (`0,234`), `Entorhinal_ICV_ratio` (`0,190`) và `Ventricles_ICV_ratio` (`0,139`).

![Hình 9a](../outputs/figures/fig09_error_analysis_mci.png)
![Hình 9b](../outputs/figures/fig10_error_analysis_ad_and_importance.png)

## 4. Thí nghiệm tự chọn (`04` so với `05`) và hướng nghiên cứu ưu tiên

### 4.1. Thiết kế đối chứng và kết quả

Giữ cố định danh sách `SYNTH_ID`, hai mô hình (`LogReg(a=0.1, bal)`, `RF(d=6, bal)`) và 18 đặc trưng đa phương thức (loại `MMSE`), chỉ thay đổi dữ liệu đầu vào và bộ điền thiếu (chỉ `.fit()` trên `train` của `05`).

*Bảng 6. Kết quả đối chứng giữa 01, 04 (đầy đủ) và 05 theo bốn cách điền thiếu.*

| Mô hình | Cấu hình dữ liệu | VAL F1 | TEST F1 | BalAcc | Rec CN | Rec MCI | Rec AD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LogReg(a=0.1, bal) | 01 MRI-only | 0,4546 | 0,5131 | 0,5684 | 0,6744 | 0,3351 | 0,6957 |
| LogReg(a=0.1, bal) | 04 Complete (oracle) | 0,5408 | 0,6084 | 0,6521 | 0,7791 | 0,4381 | 0,7391 |
| LogReg(a=0.1, bal) | 05 Median | 0,5140 | 0,6091 | 0,6543 | 0,7907 | 0,4330 | 0,7391 |
| LogReg(a=0.1, bal) | 05 Median + Ind | 0,5498 | 0,6076 | 0,6588 | 0,7907 | 0,4175 | 0,7681 |
| LogReg(a=0.1, bal) | 05 Iterative | 0,5303 | 0,6262 | 0,6699 | 0,8023 | 0,4536 | 0,7536 |
| LogReg(a=0.1, bal) | 05 Iterative + Ind | 0,5546 | 0,6271 | 0,6770 | 0,7907 | 0,4433 | 0,7971 |
| RF(d=6, bal) | 01 MRI-only | 0,4679 | 0,5017 | 0,5398 | 0,6105 | 0,3711 | 0,6377 |
| RF(d=6, bal) | 04 Complete (oracle) | 0,5467 | 0,6193 | 0,6515 | 0,7907 | 0,4536 | 0,7101 |
| RF(d=6, bal) | 05 Median | 0,5468 | 0,5992 | 0,6330 | 0,7849 | 0,4330 | 0,6812 |
| RF(d=6, bal) | 05 Median + Ind | 0,5551 | 0,5983 | 0,6373 | 0,7791 | 0,4227 | 0,7101 |
| RF(d=6, bal) | 05 Iterative | 0,5563 | 0,5977 | 0,6301 | 0,7616 | 0,4330 | 0,6957 |
| RF(d=6, bal) | 05 Iterative + Ind | 0,5541 | 0,6080 | 0,6393 | 0,7791 | 0,4433 | 0,6957 |

![Hình 10](../outputs/figures/fig11_exp_04_vs_05_comparison.png)
![Hình 11](../outputs/figures/fig12_exp_subgroup_and_imputation_error.png)

Đa phương thức nâng `Test Macro-F1` thêm `+0,0953` (`LogReg`) và `+0,1176` (`RF`). Về tái tạo ô thiếu trên `test` (Bảng A.3), `IterativeImputer` vượt `Median` trên cả 5/5 cột (`R² = 0,2807` đến `0,6227` so với xấp xỉ `0`). Trên `LogReg`, cấu hình `05 Iterative + Ind` (`0,6271`) nhỉnh hơn cả bản đầy đủ `04` (`0,6084`), nhiều khả năng do cờ báo thiếu khai thác tín hiệu thiếu liên quan tới `DX` (*shortcut learning*).

### 4.2. Hướng nghiên cứu ưu tiên và giới hạn

Hướng ưu tiên là đóng băng hai pipeline (`Iterative` và `Iterative + Ind`) và kiểm định trực tiếp trên `06_external_hospital.csv` (2.564 ô thiếu đầu vào so với 1.606 ở `05`), kết hợp kiểm tra độ nhạy bằng cách cân bằng/đảo ngược tỷ lệ thiếu theo `DX`. Giữ hướng loại bỏ cờ báo thiếu nếu `Iterative + Ind` tụt hơn `Iterative` từ `0,03` Macro-F1 trở lên trên `06`; đổi hướng sang đặc trưng vỏ não `03b` hoặc dữ liệu dọc nếu cả hai tụt tương đương do dịch chuyển phân bố sinh học. Mọi kết luận giới hạn trong phạm vi bộ dữ liệu mô phỏng.

## Phụ lục

### Phụ lục A. Bảng kiểm tra chi tiết và sai số tái tạo

*Bảng A.2. Tổng hợp 15 phép kiểm tra nhiễu và tính nhất quán.*

| Nhóm | Tệp | Nội dung | Vi phạm | Kết quả |
| --- | --- | --- | ---: | ---: |
| 1. Trùng lặp | 01_mri_summary_dx.csv | Trùng SYNTH_ID hoặc trùng toàn dòng | 0 | PASS |
| 1. Trùng lặp | 04_multimodal_complete.csv | Trùng SYNTH_ID hoặc trùng toàn dòng | 0 | PASS |
| 1. Trùng lặp | 05_multimodal_missing.csv | Trùng SYNTH_ID hoặc trùng toàn dòng | 0 | PASS |
| 2. Nhất quán công thức | 01_mri_summary_dx.csv | 6 cột *_ICV_ratio khớp raw / ICV | 0 | PASS |
| 2. Nhất quán công thức | 04_multimodal_complete.csv | 6 cột *_ICV_ratio khớp raw / ICV | 0 | PASS |
| 2. Nhất quán công thức | 05 vs 04 | Ô không thiếu ở 05 khớp giá trị gốc ở 04 | 0 | PASS |
| 3. Miền giá trị sinh học | 01_mri_summary_dx.csv | AGE ngoài khoảng [18, 110] | 0 | PASS |
| 3. Miền giá trị sinh học | 01_mri_summary_dx.csv | PTEDUCAT ngoài khoảng [0, 25] | 0 | PASS |
| 3. Miền giá trị sinh học | 01_mri_summary_dx.csv | Thể tích MRI <= 0 | 0 | PASS |
| 3. Miền giá trị sinh học | 01_mri_summary_dx.csv | WholeBrain >= ICV | 0 | PASS |
| 3. Miền giá trị sinh học | 01_mri_summary_dx.csv | Ventricles >= ICV | 0 | PASS |
| 3. Miền giá trị sinh học | 04_multimodal_complete.csv | APOE4 không thuộc {0, 1, 2} | 0 | PASS |
| 3. Miền giá trị sinh học | 04_multimodal_complete.csv | MMSE ngoài khoảng [0, 30] | 0 | PASS |
| 3. Miền giá trị sinh học | 04_multimodal_complete.csv | CSF/PET <= 0 | 0 | PASS |
| 4. Nhất quán nhãn | 05_multimodal_missing.csv | DX khớp DX_AD_CN khi không trống; MCI luôn trống DX_AD_CN | 0 | PASS |

*Bảng A.3. Sai số tái tạo ô thiếu trên test của bảng 05 so với bảng 04.*

| Bộ điền thiếu | Biến | Số ô ẩn (test) | MAE | RMSE | NRMSE/SD | R² |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Median | ABETA | 63 | 150,8107 | 194,7210 | 1,0573 | -0,0030 |
| Median | TAU | 60 | 42,9795 | 54,0824 | 0,9213 | -0,0002 |
| Median | PTAU | 61 | 5,5235 | 7,0851 | 1,0698 | -0,0098 |
| Median | AMYLOID_PET | 67 | 0,0697 | 0,0839 | 0,9623 | -0,0067 |
| Median | FDG | 68 | 0,0606 | 0,0755 | 1,0696 | -0,0031 |
| IterativeImputer | ABETA | 63 | 121,0678 | 153,4470 | 0,8332 | 0,3771 |
| IterativeImputer | TAU | 60 | 37,1998 | 45,8644 | 0,7813 | 0,2807 |
| IterativeImputer | PTAU | 61 | 3,5556 | 4,3307 | 0,6539 | 0,6227 |
| IterativeImputer | AMYLOID_PET | 67 | 0,0444 | 0,0528 | 0,6056 | 0,6013 |
| IterativeImputer | FDG | 68 | 0,0487 | 0,0621 | 0,8797 | 0,3215 |

![Hình A.1](../outputs/figures/fig06_comissingness_and_patterns.png)

### Phụ lục B. Ghi chép sử dụng LLM và kiểm chứng công thức

Sử dụng công cụ LLM (ChatGPT, OpenAI) để tra cứu ý nghĩa cột theo chuẩn ADNI, quy ước 200 vùng Schaefer 2018 và khung lập từ điển dữ liệu (không dùng LLM để dự đoán nhãn). Các prompt chính: (1) *"Giải thích ý nghĩa, vai trò và đơn vị giả định của các nhóm cột MRI tổng hợp, `*_ICV_ratio`, `APOE4`, `ABETA`, `TAU`, `PTAU`, `AMYLOID_PET` và `FDG` theo chuẩn ADNI."* (2) *"Giải thích cấu trúc đặt tên `LH_*`, `RH_*`, `Bilateral_*_mean` và `*_asymmetry` theo bản đồ vỏ não Schaefer 2018."*

*Bảng B.1. Kiểm chứng công thức `*_asymmetry` trên 7 mạng lưới của bảng `03b` (n = 2.175).*

| Cột kiểm tra | Sai số max: (LH-RH)/Bilateral | Đánh giá | Sai số max: (LH-RH)/(LH+RH) | Đánh giá |
| --- | ---: | ---: | ---: | ---: |
| Vis_asymmetry | 5.01e-08 | Khớp | 0,0395 | Không khớp |
| SomMot_asymmetry | 4.66e-08 | Khớp | 0,0272 | Không khớp |
| DorsAttn_asymmetry | 4.69e-08 | Khớp | 0,0317 | Không khớp |
| SalVentAttn_asymmetry | 4.01e-08 | Khớp | 0,0294 | Không khớp |
| Limbic_asymmetry | 3.78e-08 | Khớp | 0,0573 | Không khớp |
| Cont_asymmetry | 4.56e-08 | Khớp | 0,0447 | Không khớp |
| Default_asymmetry | 4.22e-08 | Khớp | 0,0329 | Không khớp |

### Phụ lục C. Tài liệu tham khảo và tái lập

1. Alzheimer's Disease Neuroimaging Initiative (ADNI): https://adni.loni.usc.edu
2. Schaefer, A. et al. (2018). *Local-Global Parcellation of the Human Cerebral Cortex from Intrinsic Functional Connectivity MRI.* Cerebral Cortex, 29(8), 3095–3114.
3. van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.). https://stefvanbuuren.name/fimd/
4. scikit-learn Documentation — Common pitfalls and recommended practices: https://scikit-learn.org/stable/common_pitfalls.html
5. Chandra, A., Dervenoulas, G., & Politis, M. (2019). *Magnetic resonance imaging in Alzheimer's disease and mild cognitive impairment.* Journal of Neurology, 266, 1293–1302 (ảnh T1 MPRAGE từ ADNI, CC BY 4.0).
6. National Institute on Aging / NIH. Alzheimer's disease brain comparison illustration (Public Domain).
7. Các bộ dữ liệu hình ảnh thần kinh tham chiếu: OASIS (1–4) (https://www.oasis-brains.org), AIBL (https://aibl.org.au) và PPMI (https://www.ppmi-info.org); bản đồ Schaefer 2018 (https://github.com/ThomasYeoLab/CBIG).
