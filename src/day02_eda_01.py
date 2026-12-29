"""Day 2 EDA on 01_mri_summary_dx.csv strictly using the development split (train + val)."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "entrance_test" / "01_mri_summary_dx.csv"
SPLITS_PATH = PROJECT_DIR / "outputs" / "splits_synth_id.csv"
SPLIT_SUMMARY_PATH = PROJECT_DIR / "outputs" / "split_summary.csv"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

CLASS_ORDER = ["CN", "MCI", "AD"]
PALETTE = {"CN": "#2a9d8f", "MCI": "#e9c46a", "AD": "#e76f51"}

NUM_COLS = [
    "AGE",
    "PTEDUCAT",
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
    "Entorhinal_ICV_ratio",
    "Fusiform_ICV_ratio",
    "MidTemp_ICV_ratio",
]

STRUCTURES = ["Ventricles", "Hippocampus", "WholeBrain", "Entorhinal", "Fusiform", "MidTemp"]


def compute_summary_by_dx(dev_df: pd.DataFrame) -> pd.DataFrame:
    """Compute median, IQR, mean, std per DX, Kruskal-Wallis test, and Cohen's d (AD vs CN)."""
    rows = []
    for col in NUM_COLS:
        groups = [dev_df.loc[dev_df["DX"] == cls, col].dropna() for cls in CLASS_ORDER]
        kw_stat, kw_p = stats.kruskal(*groups)

        cn_vals = groups[0]
        ad_vals = groups[2]
        pooled_sd = np.sqrt(
            ((len(ad_vals) - 1) * ad_vals.var(ddof=1) + (len(cn_vals) - 1) * cn_vals.var(ddof=1))
            / (len(ad_vals) + len(cn_vals) - 2)
        )
        cohens_d = (ad_vals.mean() - cn_vals.mean()) / pooled_sd if pooled_sd > 0 else np.nan

        row = {
            "feature": col,
            "kw_stat": round(float(kw_stat), 4),
            "kw_p": float(kw_p),
            "cohens_d_ad_vs_cn": round(float(cohens_d), 4),
        }
        for cls, vals in zip(CLASS_ORDER, groups):
            q25 = float(vals.quantile(0.25))
            q75 = float(vals.quantile(0.75))
            row[f"{cls}_median"] = float(vals.median())
            row[f"{cls}_q25"] = q25
            row[f"{cls}_q75"] = q75
            row[f"{cls}_iqr"] = q75 - q25
            row[f"{cls}_mean"] = float(vals.mean())
            row[f"{cls}_std"] = float(vals.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def compute_raw_vs_ratio_corr(dev_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize correlations between raw MRI volumes, ICV ratios, and ICV."""
    rows = []
    for struct in STRUCTURES:
        ratio_col = f"{struct}_ICV_ratio"
        rows.append(
            {
                "structure": struct,
                "corr_raw_vs_ratio": round(float(dev_df[struct].corr(dev_df[ratio_col])), 4),
                "corr_raw_vs_icv": round(float(dev_df[struct].corr(dev_df["ICV"])), 4),
                "corr_ratio_vs_icv": round(float(dev_df[ratio_col].corr(dev_df["ICV"])), 4),
            }
        )
    return pd.DataFrame(rows)


def compute_gender_stats(dev_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize ICV and brain volumes/ratios by gender, plus PTGENDER x DX crosstab."""
    cols = ["ICV", "WholeBrain", "WholeBrain_ICV_ratio", "Hippocampus", "Hippocampus_ICV_ratio"]
    rows = []
    for gender, grp in dev_df.groupby("PTGENDER"):
        for col in cols:
            vals = grp[col]
            q25 = float(vals.quantile(0.25))
            q75 = float(vals.quantile(0.75))
            rows.append(
                {
                    "PTGENDER": gender,
                    "n": len(grp),
                    "feature": col,
                    "median": float(vals.median()),
                    "q25": q25,
                    "q75": q75,
                    "iqr": q75 - q25,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)),
                }
            )
    ct_counts = pd.crosstab(dev_df["PTGENDER"], dev_df["DX"])[CLASS_ORDER]
    ct_pct = pd.crosstab(dev_df["PTGENDER"], dev_df["DX"], normalize="index")[CLASS_ORDER] * 100.0
    gender_dx = ct_counts.copy()
    for cls in CLASS_ORDER:
        gender_dx[f"{cls}_pct"] = ct_pct[cls].round(2)
    return pd.DataFrame(rows), gender_dx.reset_index()


def plot_fig01_dx_distribution(df_full: pd.DataFrame, split_summary: pd.DataFrame) -> None:
    """Plot overall DX counts and stratified proportions across train/val/test."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    vc = df_full["DX"].value_counts().reindex(CLASS_ORDER)
    bars = axes[0].bar(
        CLASS_ORDER,
        vc.values,
        color=[PALETTE[c] for c in CLASS_ORDER],
        edgecolor="black",
        linewidth=0.7,
    )
    axes[0].set_title(f"Phân bố nhãn DX trên toàn bảng 01 (n = {len(df_full):,})", fontweight="bold")
    axes[0].set_xlabel("Nhãn chẩn đoán (DX)")
    axes[0].set_ylabel("Số lượng mẫu")
    axes[0].set_ylim(0, vc.max() * 1.18)
    for bar, cnt in zip(bars, vc.values):
        pct = 100.0 * cnt / len(df_full)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 18,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    sub = split_summary[split_summary["partition"].isin(["train", "val", "test"])].copy()
    labels = [f"{r['partition']}\n(n={int(r['n_total'])})" for _, r in sub.iterrows()]
    bottom = np.zeros(len(sub))
    for cls in CLASS_ORDER:
        vals = sub[f"pct_{cls}"].to_numpy()
        axes[1].bar(labels, vals, bottom=bottom, label=cls, color=PALETTE[cls], edgecolor="white", linewidth=0.8)
        for i, v in enumerate(vals):
            axes[1].text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold")
        bottom += vals

    axes[1].set_title("Tỷ lệ lớp DX sau chia phân tầng theo SYNTH_ID", fontweight="bold", pad=26)
    axes[1].set_ylabel("Tỷ lệ (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend(
        title=None,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_dx_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig02_boxplots(dev_df: pd.DataFrame) -> None:
    """Plot 2x3 boxplots of key MRI ratios, AGE, and ICV across DX on dev split."""
    plot_specs = [
        ("Hippocampus_ICV_ratio", "Hippocampus / ICV"),
        ("Entorhinal_ICV_ratio", "Entorhinal / ICV"),
        ("Ventricles_ICV_ratio", "Ventricles / ICV"),
        ("WholeBrain_ICV_ratio", "WholeBrain / ICV"),
        ("AGE", "Tuổi (AGE)"),
        ("ICV", "Thể tích nội sọ (ICV)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for ax, (col, title) in zip(axes.ravel(), plot_specs):
        sns.boxplot(
            data=dev_df,
            x="DX",
            y=col,
            hue="DX",
            order=CLASS_ORDER,
            hue_order=CLASS_ORDER,
            palette=PALETTE,
            legend=False,
            width=0.55,
            fliersize=2.5,
            ax=ax,
        )
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("Nhãn chẩn đoán (DX)")
        ax.set_ylabel(col)

    fig.suptitle(
        f"Phân bố một số đặc trưng theo nhãn DX trên tập phát triển (dev, n = {len(dev_df):,})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_mri_by_dx_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig03_correlation_heatmap(corr_df: pd.DataFrame, n_dev: int) -> None:
    """Plot Pearson correlation heatmap of the 15 numerical variables on dev."""
    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(
        f"Ma trận tương quan Pearson các biến số trên tập phát triển (dev, n = {n_dev:,})",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig04_gender_and_raw_vs_ratio(dev_df: pd.DataFrame) -> None:
    """Plot gender effect on ICV/WholeBrain and raw vs ratio scatter colored by DX."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    gender_palette = {"Female": "#457b9d", "Male": "#f4a261"}
    sns.boxplot(
        data=dev_df,
        x="PTGENDER",
        y="ICV",
        hue="PTGENDER",
        order=["Female", "Male"],
        hue_order=["Female", "Male"],
        palette=gender_palette,
        legend=False,
        width=0.5,
        fliersize=2.5,
        ax=axes[0],
    )
    axes[0].set_title("ICV theo giới tính (PTGENDER)", fontweight="bold")
    axes[0].set_xlabel("Giới tính")
    axes[0].set_ylabel("ICV")

    sns.boxplot(
        data=dev_df,
        x="PTGENDER",
        y="WholeBrain_ICV_ratio",
        hue="PTGENDER",
        order=["Female", "Male"],
        hue_order=["Female", "Male"],
        palette=gender_palette,
        legend=False,
        width=0.5,
        fliersize=2.5,
        ax=axes[1],
    )
    axes[1].set_title("WholeBrain_ICV_ratio theo giới tính", fontweight="bold")
    axes[1].set_xlabel("Giới tính")
    axes[1].set_ylabel("WholeBrain_ICV_ratio")

    r_hipp = dev_df["Hippocampus"].corr(dev_df["Hippocampus_ICV_ratio"])
    for cls in CLASS_ORDER:
        sub = dev_df[dev_df["DX"] == cls]
        axes[2].scatter(
            sub["Hippocampus"],
            sub["Hippocampus_ICV_ratio"],
            label=cls,
            color=PALETTE[cls],
            alpha=0.45,
            s=18,
            edgecolors="none",
        )
    axes[2].set_title(f"Hippocampus vs Hippocampus_ICV_ratio (r = {r_hipp:.2f})", fontweight="bold")
    axes[2].set_xlabel("Hippocampus (thể tích gốc)")
    axes[2].set_ylabel("Hippocampus_ICV_ratio")
    axes[2].legend(title="DX", frameon=True)

    fig.suptitle(
        f"Ảnh hưởng của ICV theo giới tính & đa cộng tuyến giữa thể tích gốc và tỷ lệ (dev, n = {len(dev_df):,})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_gender_icv_and_raw_vs_ratio.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_full = pd.read_csv(DATA_PATH)
    splits_df = pd.read_csv(SPLITS_PATH)
    split_summary = pd.read_csv(SPLIT_SUMMARY_PATH)

    merged = df_full.merge(splits_df[["SYNTH_ID", "split"]], on="SYNTH_ID", how="inner")
    assert len(merged) == len(df_full), "Merge row count mismatch!"

    dev_df = merged[merged["split"].isin(["train", "val"])].copy()
    assert len(dev_df) == 1740, f"Expected 1740 dev rows, got {len(dev_df)}"

    summary_by_dx = compute_summary_by_dx(dev_df)
    summary_by_dx.to_csv(OUT_DIR / "day02_dev_summary_by_dx.csv", index=False)

    corr_df = dev_df[NUM_COLS].corr()
    corr_df.to_csv(OUT_DIR / "day02_dev_correlations.csv")

    raw_vs_ratio = compute_raw_vs_ratio_corr(dev_df)
    raw_vs_ratio.to_csv(OUT_DIR / "day02_raw_vs_ratio_corr.csv", index=False)

    gender_icv, gender_dx = compute_gender_stats(dev_df)
    gender_icv.to_csv(OUT_DIR / "day02_dev_gender_icv.csv", index=False)
    gender_dx.to_csv(OUT_DIR / "day02_dev_gender_dx.csv", index=False)

    plot_fig01_dx_distribution(df_full, split_summary)
    plot_fig02_boxplots(dev_df)
    plot_fig03_correlation_heatmap(corr_df, len(dev_df))
    plot_fig04_gender_and_raw_vs_ratio(dev_df)

    print("=== DEV SUMMARY BY DX (selected columns) ===")
    cols_print = ["feature", "CN_median", "MCI_median", "AD_median", "cohens_d_ad_vs_cn", "kw_p"]
    print(summary_by_dx[cols_print].to_string(index=False))
    print("\n=== RAW vs RATIO CORRELATIONS (DEV) ===")
    print(raw_vs_ratio.to_string(index=False))
    print("\n=== GENDER x DX (DEV) ===")
    print(gender_dx.to_string(index=False))
    print("\nSaved 4 figures to outputs/figures/")


if __name__ == "__main__":
    main()
