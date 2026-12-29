# Phân tích dữ liệu MRI mô phỏng và dự đoán nhãn chẩn đoán `DX`

Thư mục này chứa báo cáo, mã nguồn, các notebook đã thực thi và kết quả phân tích cho bài đánh giá đầu vào nhóm nghiên cứu. Toàn bộ kết quả (bảng số liệu, biểu đồ và tệp chia dữ liệu) được tạo tự động từ bảy tệp CSV gốc trong `data/entrance_test/` với seed cố định `random_state = 42`.

## 1. Cấu trúc thư mục

```text
mri-dx-alzheimer-analysis/
├── data/
│   └── entrance_test/                   # 7 tệp dữ liệu gốc (01 đến 06)
├── src/                                 # Mã nguồn Python chạy độc lập theo từng bước
│   ├── day01_overview.py                # Tổng quan 7 tệp, kiểm tra trùng ID và công thức dẫn xuất
│   ├── create_splits.py                 # Chia phân tầng 60/20/20 theo SYNTH_ID (seed = 42)
│   ├── day02_eda_01.py                  # EDA bảng 01 trên tập phát triển và xuất fig01 - fig04
│   ├── day03_missing_and_noise.py       # Đánh giá thiếu (04 vs 05), kiểm tra nhiễu và fig05 - fig06
│   ├── day04_train_and_select.py        # Huấn luyện, chọn đặc trưng và cấu hình trên validation (fig07)
│   ├── day05_test_eval_and_errors.py    # Đánh giá một lần trên test và phân tích lỗi (fig08 - fig10)
│   └── day06_exp_missingness_04_vs_05.py # Thí nghiệm đối chứng 04 vs 05 và fig11 - fig12
├── notebooks/                           # 6 Jupyter Notebook đã chạy và lưu sẵn kết quả
├── outputs/                             # Bảng CSV/JSON, splits_synth_id.csv và environment_versions.txt
│   └── figures/                         # 12 biểu đồ PNG (fig01 đến fig12)
├── report/
│   ├── Bao_Cao_Phan_Tich_MRI_DX.pdf     # Báo cáo chính dạng PDF (khuyên dùng khi đọc/chấm)
│   ├── Bao_Cao_Phan_Tich_MRI_DX.docx    # Báo cáo chính dạng Word (có thể chỉnh sửa)
│   └── Bao_Cao_Phan_Tich_MRI_DX.md      # Phiên bản Markdown tham khảo
├── run_all.py                           # Chạy lại toàn bộ 7 script theo đúng thứ tự
├── requirements.txt                     # Phiên bản thư viện chính
└── README.md                            # Hướng dẫn sử dụng và tái lập kết quả
```

## 2. Môi trường và tái lập kết quả

- Python: `3.14.0`
- Thư viện chính: `pandas 3.1.2`, `numpy 2.5.5`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `scikit-learn 1.10.0`, `scipy 1.18.1`, `nbconvert 7.18.0`, `ipykernel 7.4.0` (chi tiết trong `outputs/environment_versions.txt`).
- Seed cố định: `random_state = 42`. Danh sách ID theo từng phần chia (`train` = 1.305, `val` = 435, `test` = 435) được khóa tại `outputs/splits_synth_id.csv`.
- Đường dẫn dữ liệu: `data/entrance_test/` (tất cả script đều dùng đường dẫn tương đối tính từ thư mục gốc `mri-dx-alzheimer-analysis/`).

## 3. Cách chạy lại từ đầu

Mở terminal tại thư mục `mri-dx-alzheimer-analysis/`:

```bash
# 1. (Tùy chọn) Cài đặt thư viện
python -m venv .venv
pip install -r requirements.txt

# 2. Chạy toàn bộ quy trình sinh lại bảng số liệu và 12 biểu đồ
python run_all.py
```

Hoặc chạy từng bước riêng lẻ trong `src/` theo thứ tự: `day01_overview.py`, `create_splits.py`, `day02_eda_01.py`, `day03_missing_and_noise.py`, `day04_train_and_select.py`, `day05_test_eval_and_errors.py`, `day06_exp_missingness_04_vs_05.py`.

Để thực thi lại các notebook từ đầu và lưu kết quả:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
*(Trên Windows PowerShell, lặp qua từng tệp bằng `Get-ChildItem notebooks\*.ipynb | Sort-Object Name | ForEach-Object { jupyter nbconvert --to notebook --execute --inplace $_.FullName }`.)*
