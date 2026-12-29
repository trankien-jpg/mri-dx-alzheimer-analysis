"""Day 1 exploratory script: dataset overview, ID overlap, column checks, and formula verification."""

from pathlib import Path
import re
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "entrance_test"
OUT_DIR = PROJECT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "01_mri_summary_dx.csv",
    "02_mri_summary_mmse.csv",
    "03_cortical_thickness_reduced.csv",
    "03b_cortical_thickness_full.csv",
    "04_multimodal_complete.csv",
    "05_multimodal_missing.csv",
    "06_external_hospital.csv",
]

TARGET_CANDIDATES = ["DX", "DX_AD_CN", "MMSE"]
SCHAEFER_NETWORKS = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]


def load_all_tables() -> dict[str, pd.DataFrame]:
    """Load all 7 CSV files into a dictionary keyed by filename."""
    tables = {}
    for fname in FILES:
        path = DATA_DIR / fname
        tables[fname] = pd.read_csv(path)
    return tables


def build_file_overview(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize row/column counts, unique IDs, target columns, and missingness."""
    rows = []
    for fname, df in tables.items():
        n_rows, n_cols = df.shape
        n_unique = df["SYNTH_ID"].nunique(dropna=False)
        n_dup = int(df["SYNTH_ID"].duplicated().sum())
        targets = [c for c in TARGET_CANDIDATES if c in df.columns]

        total_cells = n_rows * n_cols
        missing_cells = int(df.isna().sum().sum())
        missing_pct = 100.0 * missing_cells / total_cells

        df_no_adcn = df.drop(columns=["DX_AD_CN"]) if "DX_AD_CN" in df.columns else df
        missing_no_adcn = int(df_no_adcn.isna().sum().sum())
        missing_no_adcn_pct = 100.0 * missing_no_adcn / (n_rows * df_no_adcn.shape[1])

        rows.append(
            {
                "file": fname,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "n_unique_ids": n_unique,
                "n_dup_ids": n_dup,
                "target_columns": ", ".join(targets),
                "total_missing_cells": missing_cells,
                "total_missing_pct": round(missing_pct, 4),
                "missing_excl_dx_ad_cn_cells": missing_no_adcn,
                "missing_excl_dx_ad_cn_pct": round(missing_no_adcn_pct, 4),
            }
        )
    return pd.DataFrame(rows)


def build_id_overlap_and_consistency(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute pairwise SYNTH_ID overlaps and verify shared-column consistency across 01-05."""
    id_sets = {fname: set(df["SYNTH_ID"]) for fname, df in tables.items()}
    overlap = pd.DataFrame(index=FILES, columns=FILES, dtype=int)
    for f1 in FILES:
        for f2 in FILES:
            overlap.loc[f1, f2] = len(id_sets[f1] & id_sets[f2])

    # Check common columns across internal files 01-05 against 01 (or 04 for columns not in 01)
    internal_files = [f for f in FILES if f != "06_external_hospital.csv"]
    check_cols = ["AGE", "PTGENDER", "PTEDUCAT", "Hippocampus", "DX"]
    ref_01 = tables["01_mri_summary_dx.csv"].set_index("SYNTH_ID")

    consistency_rows = []
    for fname in internal_files:
        df_idx = tables[fname].set_index("SYNTH_ID").loc[ref_01.index]
        for col in check_cols:
            if col not in df_idx.columns or col not in ref_01.columns:
                continue
            s_ref = ref_01[col]
            s_cur = df_idx[col]
            if pd.api.types.is_numeric_dtype(s_ref):
                diff = (s_ref - s_cur).abs()
                max_diff = float(diff.max())
                n_mismatch = int((diff > 1e-9).sum())
            else:
                n_mismatch = int((s_ref.fillna("__NA__") != s_cur.fillna("__NA__")).sum())
                max_diff = float(n_mismatch)
            consistency_rows.append(
                {
                    "file": fname,
                    "ref_file": "01_mri_summary_dx.csv",
                    "column": col,
                    "n_mismatch": n_mismatch,
                    "max_abs_diff": max_diff,
                }
            )

    # Also verify 03 region columns against 03b on same SYNTH_ID
    df03 = tables["03_cortical_thickness_reduced.csv"].set_index("SYNTH_ID")
    df03b = tables["03b_cortical_thickness_full.csv"].set_index("SYNTH_ID").loc[df03.index]
    parcel_cols_03 = [c for c in df03.columns if c.startswith(("LH_", "RH_"))]
    max_diff_03 = float((df03[parcel_cols_03] - df03b[parcel_cols_03]).abs().max().max())
    consistency_rows.append(
        {
            "file": "03_cortical_thickness_reduced.csv",
            "ref_file": "03b_cortical_thickness_full.csv",
            "column": f"all_{len(parcel_cols_03)}_parcel_cols",
            "n_mismatch": int(((df03[parcel_cols_03] - df03b[parcel_cols_03]).abs() > 1e-9).to_numpy().sum()),
            "max_abs_diff": max_diff_03,
        }
    )

    return overlap, pd.DataFrame(consistency_rows)


def summarize_schaefer_structure(df03: pd.DataFrame, df03b: pd.DataFrame) -> pd.DataFrame:
    """Count parcel columns per hemisphere and Schaefer 7-network in 03 and 03b."""
    pattern = re.compile(r"^(LH|RH)_([A-Za-z]+)_(.+)$")
    rows = []
    for fname, df in [("03_cortical_thickness_reduced.csv", df03), ("03b_cortical_thickness_full.csv", df03b)]:
        for net in SCHAEFER_NETWORKS:
            lh_cols = []
            rh_cols = []
            for c in df.columns:
                m = pattern.match(c)
                if m and m.group(2) == net and m.group(3) != "mean":
                    if m.group(1) == "LH":
                        lh_cols.append(c)
                    else:
                        rh_cols.append(c)
            rows.append(
                {
                    "file": fname,
                    "network": net,
                    "lh_parcel_count": len(lh_cols),
                    "rh_parcel_count": len(rh_cols),
                    "total_parcel_count": len(lh_cols) + len(rh_cols),
                    "sample_cols": ", ".join((lh_cols[:2] + rh_cols[:1])),
                }
            )
    return pd.DataFrame(rows)


def build_column_checks(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize representative columns from all 7 semantic groups."""
    specs = [
        ("1. Định danh & nguồn", "01_mri_summary_dx.csv", "SYNTH_ID"),
        ("1. Định danh & nguồn", "04_multimodal_complete.csv", "SYNTH_COHORT"),
        ("1. Định danh & nguồn", "06_external_hospital.csv", "SYNTH_COHORT"),
        ("2. Nhân khẩu học & di truyền", "01_mri_summary_dx.csv", "AGE"),
        ("2. Nhân khẩu học & di truyền", "01_mri_summary_dx.csv", "PTGENDER"),
        ("2. Nhân khẩu học & di truyền", "01_mri_summary_dx.csv", "PTEDUCAT"),
        ("2. Nhân khẩu học & di truyền", "04_multimodal_complete.csv", "APOE4"),
        ("3. MRI tổng hợp (thể tích gốc)", "01_mri_summary_dx.csv", "Ventricles"),
        ("3. MRI tổng hợp (thể tích gốc)", "01_mri_summary_dx.csv", "Hippocampus"),
        ("3. MRI tổng hợp (thể tích gốc)", "01_mri_summary_dx.csv", "WholeBrain"),
        ("3. MRI tổng hợp (thể tích gốc)", "01_mri_summary_dx.csv", "Entorhinal"),
        ("3. MRI tổng hợp (thể tích gốc)", "01_mri_summary_dx.csv", "Fusiform"),
        ("3. MRI tổng hợp (thể tích gốc)", "01_mri_summary_dx.csv", "MidTemp"),
        ("3. MRI tổng hợp (thể tích gốc)", "01_mri_summary_dx.csv", "ICV"),
        ("4. Tỷ lệ chuẩn hóa theo ICV", "01_mri_summary_dx.csv", "Ventricles_ICV_ratio"),
        ("4. Tỷ lệ chuẩn hóa theo ICV", "01_mri_summary_dx.csv", "Hippocampus_ICV_ratio"),
        ("4. Tỷ lệ chuẩn hóa theo ICV", "01_mri_summary_dx.csv", "WholeBrain_ICV_ratio"),
        ("4. Tỷ lệ chuẩn hóa theo ICV", "01_mri_summary_dx.csv", "Entorhinal_ICV_ratio"),
        ("4. Tỷ lệ chuẩn hóa theo ICV", "01_mri_summary_dx.csv", "Fusiform_ICV_ratio"),
        ("4. Tỷ lệ chuẩn hóa theo ICV", "01_mri_summary_dx.csv", "MidTemp_ICV_ratio"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03_cortical_thickness_reduced.csv", "LH_Limbic_OFC_1"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03_cortical_thickness_reduced.csv", "RH_Cont_Par_1"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03b_cortical_thickness_full.csv", "LH_Vis_1"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03b_cortical_thickness_full.csv", "LH_Default_mean"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03b_cortical_thickness_full.csv", "RH_Default_mean"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03b_cortical_thickness_full.csv", "Bilateral_Default_mean"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03b_cortical_thickness_full.csv", "Default_asymmetry"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03b_cortical_thickness_full.csv", "Default_combined_mean"),
        ("5. Độ dày vỏ não (vùng & tổng hợp)", "03b_cortical_thickness_full.csv", "Global_cortical_mean"),
        ("6. Sinh học & PET (bảng 04 đầy đủ)", "04_multimodal_complete.csv", "ABETA"),
        ("6. Sinh học & PET (bảng 04 đầy đủ)", "04_multimodal_complete.csv", "TAU"),
        ("6. Sinh học & PET (bảng 04 đầy đủ)", "04_multimodal_complete.csv", "PTAU"),
        ("6. Sinh học & PET (bảng 04 đầy đủ)", "04_multimodal_complete.csv", "AMYLOID_PET"),
        ("6. Sinh học & PET (bảng 04 đầy đủ)", "04_multimodal_complete.csv", "FDG"),
        ("6. Sinh học & PET (bảng 05 có thiếu)", "05_multimodal_missing.csv", "ABETA"),
        ("6. Sinh học & PET (bảng 05 có thiếu)", "05_multimodal_missing.csv", "TAU"),
        ("6. Sinh học & PET (bảng 05 có thiếu)", "05_multimodal_missing.csv", "PTAU"),
        ("6. Sinh học & PET (bảng 05 có thiếu)", "05_multimodal_missing.csv", "AMYLOID_PET"),
        ("6. Sinh học & PET (bảng 05 có thiếu)", "05_multimodal_missing.csv", "FDG"),
        ("7. Nhãn / Biến đích", "01_mri_summary_dx.csv", "DX"),
        ("7. Nhãn / Biến đích", "01_mri_summary_dx.csv", "DX_AD_CN"),
        ("7. Nhãn / Biến đích", "02_mri_summary_mmse.csv", "MMSE"),
    ]

    records = []
    for group, fname, col in specs:
        s = tables[fname][col]
        n_miss = int(s.isna().sum())
        miss_pct = 100.0 * n_miss / len(s)
        n_uniq = int(s.nunique(dropna=True))
        if pd.api.types.is_numeric_dtype(s):
            col_min = round(float(s.min()), 6)
            col_med = round(float(s.median()), 6)
            col_max = round(float(s.max()), 6)
            col_mean = round(float(s.mean()), 6)
            sample_vals = ""
        else:
            col_min = col_med = col_max = col_mean = np.nan
            vc = s.value_counts(dropna=False).head(4).to_dict()
            sample_vals = "; ".join(f"{k}: {v}" for k, v in vc.items())

        records.append(
            {
                "group": group,
                "source_file": fname,
                "column": col,
                "dtype": str(s.dtype),
                "n_missing": n_miss,
                "missing_pct": round(miss_pct, 2),
                "n_unique_non_na": n_uniq,
                "min": col_min,
                "median": col_med,
                "mean": col_mean,
                "max": col_max,
                "top_value_counts": sample_vals,
            }
        )
    return pd.DataFrame(records)


def verify_formulas(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Verify derived columns mathematically against raw columns."""
    df01 = tables["01_mri_summary_dx.csv"]
    df03b = tables["03b_cortical_thickness_full.csv"]
    df04 = tables["04_multimodal_complete.csv"]
    rows = []

    # 1. *_ICV_ratio in 01
    for raw_col in ["Ventricles", "Hippocampus", "WholeBrain", "Entorhinal", "Fusiform", "MidTemp"]:
        ratio_col = f"{raw_col}_ICV_ratio"
        diff = (df01[ratio_col] - (df01[raw_col] / df01["ICV"])).abs()
        rows.append(
            {
                "file": "01_mri_summary_dx.csv",
                "target_col": ratio_col,
                "candidate_formula": f"{raw_col} / ICV",
                "max_abs_diff": float(diff.max()),
                "mean_abs_diff": float(diff.mean()),
                "exact_match_1e-6": bool(diff.max() < 1e-6),
            }
        )

    # 2. Bilateral_*_mean and *_asymmetry in 03b
    for net in SCHAEFER_NETWORKS:
        lh_col = f"LH_{net}_mean"
        rh_col = f"RH_{net}_mean"
        bi_col = f"Bilateral_{net}_mean"
        asym_col = f"{net}_asymmetry"

        diff_bi = (df03b[bi_col] - (df03b[lh_col] + df03b[rh_col]) / 2.0).abs()
        rows.append(
            {
                "file": "03b_cortical_thickness_full.csv",
                "target_col": bi_col,
                "candidate_formula": f"({lh_col} + {rh_col}) / 2",
                "max_abs_diff": float(diff_bi.max()),
                "mean_abs_diff": float(diff_bi.mean()),
                "exact_match_1e-6": bool(diff_bi.max() < 1e-6),
            }
        )

        diff_asym_bi = (df03b[asym_col] - (df03b[lh_col] - df03b[rh_col]) / df03b[bi_col]).abs()
        rows.append(
            {
                "file": "03b_cortical_thickness_full.csv",
                "target_col": asym_col,
                "candidate_formula": f"({lh_col} - {rh_col}) / {bi_col}",
                "max_abs_diff": float(diff_asym_bi.max()),
                "mean_abs_diff": float(diff_asym_bi.mean()),
                "exact_match_1e-6": bool(diff_asym_bi.max() < 1e-6),
            }
        )

        diff_asym_sum = (df03b[asym_col] - (df03b[lh_col] - df03b[rh_col]) / (df03b[lh_col] + df03b[rh_col])).abs()
        rows.append(
            {
                "file": "03b_cortical_thickness_full.csv",
                "target_col": asym_col,
                "candidate_formula": f"({lh_col} - {rh_col}) / ({lh_col} + {rh_col}) [doi chieu]",
                "max_abs_diff": float(diff_asym_sum.max()),
                "mean_abs_diff": float(diff_asym_sum.mean()),
                "exact_match_1e-6": bool(diff_asym_sum.max() < 1e-6),
            }
        )

    # 3. Default_combined_mean vs mean of 4 sub-means
    sub_means = ["Default_Temporal_mean", "Default_Parietal_mean", "Default_pCunPCC_mean", "Default_PHC_mean"]
    diff_def_comb = (df03b["Default_combined_mean"] - df03b[sub_means].mean(axis=1)).abs()
    rows.append(
        {
            "file": "03b_cortical_thickness_full.csv",
            "target_col": "Default_combined_mean",
            "candidate_formula": "mean(Default_Temporal_mean, Default_Parietal_mean, Default_pCunPCC_mean, Default_PHC_mean)",
            "max_abs_diff": float(diff_def_comb.max()),
            "mean_abs_diff": float(diff_def_comb.mean()),
            "exact_match_1e-6": bool(diff_def_comb.max() < 1e-6),
        }
    )

    # 4. Global_cortical_mean vs mean of all 200 parcels
    parcel_cols = [
        c for c in df03b.columns
        if re.match(r"^(LH|RH)_([A-Za-z]+)_(.+)$", c) and not c.endswith("_mean")
    ]
    diff_global = (df03b["Global_cortical_mean"] - df03b[parcel_cols].mean(axis=1)).abs()
    rows.append(
        {
            "file": "03b_cortical_thickness_full.csv",
            "target_col": "Global_cortical_mean",
            "candidate_formula": f"mean({len(parcel_cols)} parcel columns LH_*/RH_*)",
            "max_abs_diff": float(diff_global.max()),
            "mean_abs_diff": float(diff_global.mean()),
            "exact_match_1e-6": bool(diff_global.max() < 1e-6),
        }
    )

    # 5. Cross-file check between 03b and 04 on Default summary columns
    df03b_idx = df03b.set_index("SYNTH_ID")
    df04_idx = df04.set_index("SYNTH_ID").loc[df03b_idx.index]
    for col in ["LH_Default_mean", "RH_Default_mean", "Bilateral_Default_mean", "Default_asymmetry", "Default_combined_mean"]:
        diff_cross = (df03b_idx[col] - df04_idx[col]).abs()
        rows.append(
            {
                "file": "03b vs 04 (by SYNTH_ID)",
                "target_col": col,
                "candidate_formula": "03b[col] == 04[col]",
                "max_abs_diff": float(diff_cross.max()),
                "mean_abs_diff": float(diff_cross.mean()),
                "exact_match_1e-6": bool(diff_cross.max() < 1e-6),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    tables = load_all_tables()

    overview_df = build_file_overview(tables)
    overview_df.to_csv(OUT_DIR / "day01_file_overview.csv", index=False)

    overlap_df, consistency_df = build_id_overlap_and_consistency(tables)
    overlap_df.to_csv(OUT_DIR / "day01_id_overlap.csv")
    consistency_df.to_csv(OUT_DIR / "day01_cross_file_consistency.csv", index=False)

    schaefer_df = summarize_schaefer_structure(
        tables["03_cortical_thickness_reduced.csv"],
        tables["03b_cortical_thickness_full.csv"],
    )
    schaefer_df.to_csv(OUT_DIR / "day01_schaefer_networks.csv", index=False)

    col_checks_df = build_column_checks(tables)
    col_checks_df.to_csv(OUT_DIR / "day01_column_checks.csv", index=False)

    formula_df = verify_formulas(tables)
    formula_df.to_csv(OUT_DIR / "day01_formula_verification.csv", index=False)

    print("=== FILE OVERVIEW ===")
    print(overview_df.to_string(index=False))
    print("\n=== ID OVERLAP ===")
    print(overlap_df.to_string())
    print("\n=== CROSS-FILE CONSISTENCY ===")
    print(consistency_df.to_string(index=False))
    print("\n=== SCHAEFER NETWORKS ===")
    print(schaefer_df.to_string(index=False))
    print("\n=== FORMULA VERIFICATION ===")
    print(formula_df.to_string(index=False))


if __name__ == "__main__":
    main()
