"""Day 3: Missing data comparison (04 vs 05), structural missingness, and noise/consistency checks."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "entrance_test"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

CLASS_ORDER = ["CN", "MCI", "AD"]
PALETTE = {"CN": "#2a9d8f", "MCI": "#e9c46a", "AD": "#e76f51"}
META_AND_TARGETS = ["SYNTH_ID", "SYNTH_COHORT", "DX", "DX_AD_CN", "MMSE"]


def analyze_missingness(df04: pd.DataFrame, df05: pd.DataFrame, splits: pd.DataFrame) -> dict:
    """Compare 04 and 05 aligned by SYNTH_ID and evaluate missingness patterns."""
    df04i = df04.set_index("SYNTH_ID")
    df05i = df05.set_index("SYNTH_ID").loc[df04i.index]
    assert len(df04i) == len(df05i) == 2175

    feat_cols = [c for c in df05i.columns if c not in META_AND_TARGETS]

    # 1. Missing by column (04 vs 05)
    col_rows = []
    for c in df05i.columns:
        role = "input_feature" if c in feat_cols else ("target" if c in ["DX", "DX_AD_CN", "MMSE"] else "meta")
        m4 = int(df04i[c].isna().sum())
        m5 = int(df05i[c].isna().sum())
        col_rows.append(
            {
                "column": c,
                "role": role,
                "missing_04_n": m4,
                "missing_04_pct": round(100.0 * m4 / len(df04i), 2),
                "missing_05_n": m5,
                "missing_05_pct": round(100.0 * m5 / len(df05i), 2),
                "diff_n": m5 - m4,
            }
        )
    missing_by_col = pd.DataFrame(col_rows)
    missing_by_col.to_csv(OUT_DIR / "day03_missing_by_column.csv", index=False)

    miss_cols = [c for c in feat_cols if df05i[c].isna().sum() > 0]
    n_missing_per_row = df05i[feat_cols].isna().sum(axis=1)
    any_feat_miss = n_missing_per_row > 0

    # 2. Co-missingness correlation & patterns
    comiss_corr = df05i[miss_cols].isna().astype(int).corr()
    comiss_corr.to_csv(OUT_DIR / "day03_comissing_corr.csv")

    pat_series = df05i[miss_cols].isna().astype(int).apply(lambda r: "".join(r.astype(str)), axis=1)
    pat_df = pat_series.value_counts().reset_index()
    pat_df.columns = ["pattern_ABETA_TAU_PTAU_AMYLOID_FDG", "n_samples"]
    pat_df["pct_samples"] = (100.0 * pat_df["n_samples"] / len(df05i)).round(2)
    pat_df["n_missing_cols"] = pat_df["pattern_ABETA_TAU_PTAU_AMYLOID_FDG"].apply(lambda s: s.count("1"))
    pat_df.to_csv(OUT_DIR / "day03_missing_patterns.csv", index=False)

    # 3. Crosstab DX vs DX_AD_CN
    dx_ct = pd.crosstab(df05["DX"], df05["DX_AD_CN"].fillna("<NA>"), margins=True)
    dx_ct.to_csv(OUT_DIR / "day03_dx_vs_dx_ad_cn.csv")

    # 4. Missingness by DX on dev split (n=1740)
    dev_ids = set(splits.loc[splits["split"].isin(["train", "val"]), "SYNTH_ID"])
    df05_dev = df05i.loc[df05i.index.isin(dev_ids)].copy()
    df04_dev = df04i.loc[df05_dev.index].copy()
    df05_dev["any_feat_miss"] = df05_dev[feat_cols].isna().any(axis=1)

    by_dx_rows = []
    for c in miss_cols + ["any_feat_miss"]:
        is_miss = df05_dev[c] if c == "any_feat_miss" else df05_dev[c].isna()
        ct = pd.crosstab(df05_dev["DX"], is_miss)
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        row = {"feature": c, "chi2_vs_dx": round(float(chi2), 4), "chi2_p": round(float(p_val), 5)}
        for cls in CLASS_ORDER:
            sub_mask = df05_dev["DX"] == cls
            denom = int(sub_mask.sum())
            numer = int(is_miss[sub_mask].sum())
            row[f"{cls}_n_miss"] = numer
            row[f"{cls}_denom"] = denom
            row[f"{cls}_pct"] = round(100.0 * numer / denom, 2)
        by_dx_rows.append(row)
    missing_by_dx_dev = pd.DataFrame(by_dx_rows)
    missing_by_dx_dev.to_csv(OUT_DIR / "day03_missing_by_dx_dev.csv", index=False)

    # 5. Oracle check using 04 on dev: do hidden values in 05 differ from observed values? (MNAR hint)
    oracle_rows = []
    for c in miss_cols:
        miss_mask = df05_dev[c].isna()
        vals_miss = df04_dev.loc[miss_mask, c]
        vals_obs = df04_dev.loc[~miss_mask, c]
        u_stat, u_p = stats.mannwhitneyu(vals_miss, vals_obs, alternative="two-sided")
        oracle_rows.append(
            {
                "feature": c,
                "n_hidden_in_05_dev": int(miss_mask.sum()),
                "n_observed_in_05_dev": int((~miss_mask).sum()),
                "median_true_when_hidden": round(float(vals_miss.median()), 4),
                "median_true_when_observed": round(float(vals_obs.median()), 4),
                "mannwhitney_u": round(float(u_stat), 1),
                "mannwhitney_p": round(float(u_p), 5),
            }
        )
    oracle_df = pd.DataFrame(oracle_rows)
    oracle_df.to_csv(OUT_DIR / "day03_oracle_hidden_vs_obs_dev.csv", index=False)

    return {
        "feat_cols": feat_cols,
        "miss_cols": miss_cols,
        "missing_by_col": missing_by_col,
        "comiss_corr": comiss_corr,
        "pat_df": pat_df,
        "n_missing_per_row": n_missing_per_row,
        "n_any_feat_miss": int(any_feat_miss.sum()),
        "pct_any_feat_miss": 100.0 * any_feat_miss.mean(),
        "dx_ct": dx_ct,
        "missing_by_dx_dev": missing_by_dx_dev,
        "oracle_df": oracle_df,
    }


def run_noise_and_consistency_checks(
    df01: pd.DataFrame, df04: pd.DataFrame, df05: pd.DataFrame, splits: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run domain range, formula consistency, 04 vs 05 integrity, label consistency, and outlier checks."""
    checks = []

    # 1. Duplicate rows / SYNTH_ID
    for fname, df in [("01_mri_summary_dx.csv", df01), ("04_multimodal_complete.csv", df04), ("05_multimodal_missing.csv", df05)]:
        checks.append(
            {
                "check_group": "1. Trùng lặp",
                "file": fname,
                "check_name": "Trùng SYNTH_ID hoặc trùng toàn dòng",
                "n_affected": int(df["SYNTH_ID"].duplicated().sum() + df.duplicated().sum()),
                "criterion": "SYNTH_ID duy nhất & không có dòng lặp",
                "status": "PASS" if (df["SYNTH_ID"].duplicated().sum() + df.duplicated().sum()) == 0 else "FLAG",
            }
        )

    # 2. Formula consistency *_ICV_ratio in 01 and 04
    for fname, df in [("01_mri_summary_dx.csv", df01), ("04_multimodal_complete.csv", df04)]:
        max_err = 0.0
        n_bad = 0
        for raw in ["Ventricles", "Hippocampus", "WholeBrain", "Entorhinal", "Fusiform", "MidTemp"]:
            diff = (df[f"{raw}_ICV_ratio"] - df[raw] / df["ICV"]).abs()
            max_err = max(max_err, float(diff.max()))
            n_bad += int((diff > 1e-6).sum())
        checks.append(
            {
                "check_group": "2. Nhất quán công thức",
                "file": fname,
                "check_name": "6 cột *_ICV_ratio khớp raw / ICV",
                "n_affected": n_bad,
                "criterion": f"|diff| <= 1e-6 (max_err={max_err:.2e})",
                "status": "PASS" if n_bad == 0 else "FLAG",
            }
        )

    # 3. Non-missing cells in 05 exactly match 04
    df04i = df04.set_index("SYNTH_ID")
    df05i = df05.set_index("SYNTH_ID").loc[df04i.index]
    feat_cols = [c for c in df05i.columns if c not in META_AND_TARGETS]
    n_diff_05_04 = 0
    max_diff_05_04 = 0.0
    for c in feat_cols:
        mask = df05i[c].notna()
        if pd.api.types.is_numeric_dtype(df04i[c]):
            diff = (df05i.loc[mask, c] - df04i.loc[mask, c]).abs()
            max_diff_05_04 = max(max_diff_05_04, float(diff.max()))
            n_diff_05_04 += int((diff > 0).sum())
        else:
            n_diff_05_04 += int((df05i.loc[mask, c] != df04i.loc[mask, c]).sum())
    checks.append(
        {
            "check_group": "2. Nhất quán công thức",
            "file": "05 vs 04",
            "check_name": "Ô không thiếu ở 05 khớp giá trị gốc ở 04",
            "n_affected": n_diff_05_04,
            "criterion": f"diff == 0 (max_diff={max_diff_05_04:.2e})",
            "status": "PASS" if n_diff_05_04 == 0 else "FLAG",
        }
    )

    # 4. Domain & anatomical checks
    domain_tests = [
        ("01_mri_summary_dx.csv", "AGE ngoài khoảng [18, 110]", int(((df01["AGE"] < 18) | (df01["AGE"] > 110)).sum()), "18 <= AGE <= 110"),
        ("01_mri_summary_dx.csv", "PTEDUCAT ngoài khoảng [0, 25]", int(((df01["PTEDUCAT"] < 0) | (df01["PTEDUCAT"] > 25)).sum()), "0 <= PTEDUCAT <= 25"),
        ("01_mri_summary_dx.csv", "Thể tích MRI <= 0", int(((df01[["Ventricles", "Hippocampus", "WholeBrain", "Entorhinal", "Fusiform", "MidTemp", "ICV"]] <= 0).any(axis=1)).sum()), "Tất cả thể tích > 0"),
        ("01_mri_summary_dx.csv", "WholeBrain >= ICV", int((df01["WholeBrain"] >= df01["ICV"]).sum()), "Nhu mô não phải nhỏ hơn hộp sọ"),
        ("01_mri_summary_dx.csv", "Ventricles >= ICV", int((df01["Ventricles"] >= df01["ICV"]).sum()), "Não thất phải nhỏ hơn hộp sọ"),
        ("04_multimodal_complete.csv", "APOE4 không thuộc {0, 1, 2}", int((~df04["APOE4"].isin([0, 1, 2])).sum()), "Số alen nguyên thuộc {0, 1, 2}"),
        ("04_multimodal_complete.csv", "MMSE ngoài khoảng [0, 30]", int(((df04["MMSE"] < 0) | (df04["MMSE"] > 30)).sum()), "0 <= MMSE <= 30"),
        ("04_multimodal_complete.csv", "CSF/PET <= 0", int(((df04[["ABETA", "TAU", "PTAU", "AMYLOID_PET", "FDG"]] <= 0).any(axis=1)).sum()), "Chỉ số sinh học & PET > 0"),
    ]
    for fname, name, n_aff, crit in domain_tests:
        checks.append(
            {
                "check_group": "3. Miền giá trị sinh học",
                "file": fname,
                "check_name": name,
                "n_affected": n_aff,
                "criterion": crit,
                "status": "PASS" if n_aff == 0 else "FLAG",
            }
        )

    # 5. Label consistency between DX and DX_AD_CN
    non_na = df05[df05["DX_AD_CN"].notna()]
    mism_lbl = int((non_na["DX"] != non_na["DX_AD_CN"]).sum())
    mci_has_adcn = int(df05.loc[df05["DX"] == "MCI", "DX_AD_CN"].notna().sum())
    checks.append(
        {
            "check_group": "4. Nhất quán nhãn",
            "file": "05_multimodal_missing.csv",
            "check_name": "DX khớp DX_AD_CN khi không trống; MCI luôn trống DX_AD_CN",
            "n_affected": mism_lbl + mci_has_adcn,
            "criterion": "DX == DX_AD_CN cho AD/CN; NaN cho MCI",
            "status": "PASS" if (mism_lbl + mci_has_adcn) == 0 else "FLAG",
        }
    )

    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT_DIR / "day03_noise_consistency_checks.csv", index=False)

    # 6. Statistical outliers summary (IQR 1.5x and |z|>3) on 01 and 04 bio/PET
    dev_ids = set(splits.loc[splits["split"].isin(["train", "val"]), "SYNTH_ID"])
    out_specs = [
        ("01_mri_summary_dx.csv", df01, c)
        for c in [
            "AGE",
            "Ventricles",
            "Hippocampus",
            "WholeBrain",
            "Entorhinal",
            "Fusiform",
            "MidTemp",
            "ICV",
            "Ventricles_ICV_ratio",
            "Hippocampus_ICV_ratio",
            "WholeBrain_ICV_ratio",
        ]
    ] + [
        ("04_multimodal_complete.csv", df04, c)
        for c in ["ABETA", "TAU", "PTAU", "AMYLOID_PET", "FDG", "MMSE"]
    ]

    out_rows = []
    for fname, df, c in out_specs:
        s = df[c]
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_mask = (s < low) | (s > high)
        z_scores = (s - s.mean()) / s.std(ddof=1)
        z_mask = z_scores.abs() > 3.0

        # Check DX composition among IQR outliers strictly on dev
        dev_mask = df["SYNTH_ID"].isin(dev_ids) & iqr_mask
        dx_dev_counts = df.loc[dev_mask, "DX"].value_counts().to_dict() if "DX" in df.columns else {}
        dx_str = ", ".join(f"{k}:{dx_dev_counts.get(k, 0)}" for k in CLASS_ORDER)

        out_rows.append(
            {
                "file": fname,
                "feature": c,
                "n_iqr_outliers": int(iqr_mask.sum()),
                "pct_iqr_outliers": round(100.0 * iqr_mask.mean(), 2),
                "n_zscore_gt3": int(z_mask.sum()),
                "pct_zscore_gt3": round(100.0 * z_mask.mean(), 2),
                "iqr_low_fence": round(low, 6),
                "iqr_high_fence": round(high, 6),
                "min_val": round(float(s.min()), 6),
                "max_val": round(float(s.max()), 6),
                "dev_outlier_dx_counts": dx_str,
            }
        )
    outliers_df = pd.DataFrame(out_rows)
    outliers_df.to_csv(OUT_DIR / "day03_outliers_summary.csv", index=False)

    return checks_df, outliers_df


def plot_fig05_missingness(info: dict) -> None:
    """Plot missing rate by column (05) and missing rate by DX on dev split."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    miss_cols = info["miss_cols"]
    col_df = info["missing_by_col"].set_index("column").loc[miss_cols]
    labels = list(col_df.index) + ["≥ 1 đặc trưng\nđầu vào"]
    vals = list(col_df["missing_05_pct"].values) + [info["pct_any_feat_miss"]]
    colors = ["#457b9d"] * len(miss_cols) + ["#e63946"]

    bars = axes[0].bar(labels, vals, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Tỷ lệ dữ liệu thiếu trên bảng 05 (n = 2.175)", fontweight="bold")
    axes[0].set_ylabel("Tỷ lệ thiếu (%)")
    axes[0].set_ylim(0, max(vals) * 1.2)
    plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right", fontsize=9)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    by_dx = info["missing_by_dx_dev"].set_index("feature")
    plot_feats = miss_cols + ["any_feat_miss"]
    x_labels = [f.replace("any_feat_miss", "≥ 1 đặc trưng") for f in plot_feats]
    x = np.arange(len(plot_feats))
    width = 0.25

    for idx, cls in enumerate(CLASS_ORDER):
        denom = int(by_dx.loc["any_feat_miss", f"{cls}_denom"])
        y = [by_dx.loc[f, f"{cls}_pct"] for f in plot_feats]
        axes[1].bar(x + (idx - 1) * width, y, width=width, label=f"{cls} (n={denom})", color=PALETTE[cls], edgecolor="white")

    axes[1].set_title("Tỷ lệ thiếu theo nhóm DX trên tập phát triển (dev, n = 1.740)", fontweight="bold")
    axes[1].set_ylabel("Tỷ lệ thiếu (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels, rotation=20, ha="right", fontsize=9)
    axes[1].set_ylim(0, 72)
    axes[1].legend(title="Nhóm DX", loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_missingness_overview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig06_comissingness(info: dict) -> None:
    """Plot co-missingness correlation heatmap and distribution of missing features per row."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    sns.heatmap(
        info["comiss_corr"],
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.3,
        vmax=0.3,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.85},
        ax=axes[0],
    )
    axes[0].set_title("Tương quan đồng thiếu giữa 5 cột (bảng 05)", fontweight="bold")
    plt.setp(axes[0].get_xticklabels(), rotation=25, ha="right", fontsize=9)
    plt.setp(axes[0].get_yticklabels(), rotation=0, fontsize=9)

    counts = info["n_missing_per_row"].value_counts().sort_index()
    bars = axes[1].bar(
        [f"{k} cột" for k in counts.index],
        counts.values,
        color="#2a9d8f",
        edgecolor="black",
        linewidth=0.6,
    )
    axes[1].set_title("Số đặc trưng bị thiếu trên mỗi bệnh nhân (bảng 05)", fontweight="bold")
    axes[1].set_xlabel("Số cột đầu vào bị thiếu")
    axes[1].set_ylabel("Số lượng bệnh nhân")
    axes[1].set_ylim(0, counts.max() * 1.18)
    for b, cnt in zip(bars, counts.values):
        pct = 100.0 * cnt / len(info["n_missing_per_row"])
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            cnt + 18,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_comissingness_and_patterns.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df01 = pd.read_csv(DATA_DIR / "01_mri_summary_dx.csv")
    df04 = pd.read_csv(DATA_DIR / "04_multimodal_complete.csv")
    df05 = pd.read_csv(DATA_DIR / "05_multimodal_missing.csv")
    splits = pd.read_csv(OUT_DIR / "splits_synth_id.csv")

    info = analyze_missingness(df04, df05, splits)
    checks_df, outliers_df = run_noise_and_consistency_checks(df01, df04, df05, splits)
    plot_fig05_missingness(info)
    plot_fig06_comissingness(info)

    print("=== MISSINGNESS SUMMARY ===")
    print(f"Samples missing >=1 input feature in 05: {info['n_any_feat_miss']} / 2175 ({info['pct_any_feat_miss']:.2f}%)")
    print(info["missing_by_col"][info["missing_by_col"]["missing_05_n"] > 0].to_string(index=False))
    print("\n=== MISSING BY DX (DEV n=1740) ===")
    print(info["missing_by_dx_dev"].to_string(index=False))
    print("\n=== ORACLE CHECK: TRUE VALUES IN 04 WHEN HIDDEN vs OBSERVED IN 05 (DEV) ===")
    print(info["oracle_df"].to_string(index=False))
    print("\n=== NOISE & CONSISTENCY CHECKS ===")
    print(checks_df.to_string(index=False))
    print("\n=== OUTLIERS SUMMARY ===")
    print(outliers_df[["file", "feature", "n_iqr_outliers", "pct_iqr_outliers", "n_zscore_gt3", "dev_outlier_dx_counts"]].to_string(index=False))


if __name__ == "__main__":
    main()
