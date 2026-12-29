"""Day 6 (Section 4): Controlled experiment comparing 04 (complete) vs 05 (missing + imputation).

Also includes two sensitivity / diagnostic checks:
1. Test performance broken down by complete rows vs rows with >=1 missing input feature in 05.
2. Imputation reconstruction error (MAE, RMSE, NRMSE, R2) on hidden test cells of 05 vs true 04 values.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    recall_score,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "entrance_test"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

RANDOM_STATE = 42
CLASS_ORDER = ["CN", "MCI", "AD"]
CAT_COLS = ["PTGENDER"]
FORBIDDEN_COLS = {"SYNTH_ID", "SYNTH_COHORT", "DX", "DX_AD_CN", "MMSE", "split"}

MRI_NUM_COLS = [
    "AGE",
    "PTEDUCAT",
    "ICV",
    "Ventricles_ICV_ratio",
    "Hippocampus_ICV_ratio",
    "WholeBrain_ICV_ratio",
    "Entorhinal_ICV_ratio",
    "Fusiform_ICV_ratio",
    "MidTemp_ICV_ratio",
]

MM_NUM_COLS = [
    "AGE",
    "PTEDUCAT",
    "APOE4",
    "ICV",
    "Ventricles_ICV_ratio",
    "Hippocampus_ICV_ratio",
    "WholeBrain_ICV_ratio",
    "Entorhinal_ICV_ratio",
    "Fusiform_ICV_ratio",
    "MidTemp_ICV_ratio",
    "Bilateral_Default_mean",
    "Default_asymmetry",
    "ABETA",
    "TAU",
    "PTAU",
    "AMYLOID_PET",
    "FDG",
]

MISSING_COLS = ["ABETA", "TAU", "PTAU", "AMYLOID_PET", "FDG"]


def make_models() -> dict:
    """Reuse the two balanced configurations locked in Day 4."""
    return {
        "LogReg(a=0.1, bal)": lambda: LogisticRegression(
            alpha=0.1,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "RF(d=6, bal)": lambda: RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def make_pipeline(num_cols: list[str], imputer, clf) -> Pipeline:
    num_steps = []
    if imputer is not None:
        num_steps.append(("imputer", imputer))
    num_steps.append(("scaler", StandardScaler()))
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", pre), ("classifier", clf)])


def evaluate_reconstruction(tr05: pd.DataFrame, te05: pd.DataFrame, te04: pd.DataFrame) -> pd.DataFrame:
    """Measure MAE, RMSE, NRMSE, and R2 on hidden test cells of 05 against true values in 04."""
    te04_idx = te04.set_index("SYNTH_ID").loc[te05["SYNTH_ID"]].reset_index()
    rows = []

    for imp_name, imp in [
        ("Median", SimpleImputer(strategy="median")),
        ("IterativeImputer", IterativeImputer(random_state=RANDOM_STATE, max_iter=15)),
    ]:
        imp.fit(tr05[MM_NUM_COLS])
        imputed_arr = imp.transform(te05[MM_NUM_COLS])
        imp_df = pd.DataFrame(imputed_arr, columns=MM_NUM_COLS, index=te05.index)

        for col in MISSING_COLS:
            miss_mask = te05[col].isna()
            y_true = te04_idx.loc[miss_mask, col].to_numpy()
            y_hat = imp_df.loc[miss_mask, col].to_numpy()
            sd_true = float(te04_idx[col].std(ddof=1))
            rmse = float(root_mean_squared_error(y_true, y_hat))
            rows.append(
                {
                    "imputer": imp_name,
                    "column": col,
                    "n_missing_test": int(miss_mask.sum()),
                    "MAE": round(float(mean_absolute_error(y_true, y_hat)), 4),
                    "RMSE": round(rmse, 4),
                    "NRMSE_over_SD": round(rmse / sd_true, 4),
                    "R2": round(float(r2_score(y_true, y_hat)), 4),
                }
            )
    return pd.DataFrame(rows)


def plot_fig11_comparison(res_df: pd.DataFrame) -> None:
    """Plot 1x2 comparison of Test Macro-F1 and Test Balanced Accuracy across the 6 setups."""
    order = [
        "01 MRI-only",
        "04 Complete (oracle)",
        "05 Median",
        "05 Median + Ind",
        "05 Iterative",
        "05 Iterative + Ind",
    ]
    short_labels = [
        "01\nMRI-only",
        "04\nComplete\n(oracle)",
        "05\nMedian",
        "05\nMedian\n+ Ind",
        "05\nIterative",
        "05\nIterative\n+ Ind",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), sharey=True)
    model_names = ["LogReg(a=0.1, bal)", "RF(d=6, bal)"]
    colors = ["#264653", "#2a9d8f"]
    x = np.arange(len(order))
    width = 0.36

    for ax, metric_col, title in [
        (axes[0], "test_macro_f1", "Test Macro-F1 (n = 435)"),
        (axes[1], "test_balanced_acc", "Test Balanced Accuracy (n = 435)"),
    ]:
        for idx, (m_name, col_hex) in enumerate(zip(model_names, colors)):
            sub = res_df[res_df["model"] == m_name].set_index("setup").loc[order]
            vals = sub[metric_col].to_numpy()
            bars = ax.bar(x + (idx - 0.5) * width, vals, width=width, label=m_name, color=col_hex, edgecolor="white")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_title(title, fontweight="bold", fontsize=11.5)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.8)
        ax.set_ylim(0.35, 0.72)
        if metric_col == "test_macro_f1":
            ax.set_ylabel("Điểm số")
            ax.legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Thí nghiệm đối chứng Phần 4: 01 vs 04 (đầy đủ) vs 05 (thiếu + chiến lược điền thiếu)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_exp_04_vs_05_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig12_subgroup_and_recon(sub_df: pd.DataFrame, recon_df: pd.DataFrame) -> None:
    """Plot 1x2: LogReg Test Macro-F1 by missingness subgroup & NRMSE reconstruction error."""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.1))

    # Panel A: LogReg subgroup Test Macro-F1
    lr_sub = sub_df[sub_df["model"] == "LogReg(a=0.1, bal)"].copy()
    setup_order = ["04 Complete (oracle)", "05 Median", "05 Median + Ind", "05 Iterative", "05 Iterative + Ind"]
    n_obs = int(lr_sub[lr_sub["subgroup"] == "Đủ dữ liệu ở 05"]["n_subgroup"].iloc[0])
    n_mis = int(lr_sub[lr_sub["subgroup"] == "Thiếu ≥1 biến ở 05"]["n_subgroup"].iloc[0])

    x = np.arange(len(setup_order))
    width = 0.35
    for idx, (sg_key, sg_lbl, color) in enumerate([
        ("Đủ dữ liệu ở 05", f"Đủ dữ liệu ở 05 (n={n_obs})", "#2a9d8f"),
        ("Thiếu ≥1 biến ở 05", f"Thiếu ≥1 biến ở 05 (n={n_mis})", "#e76f51"),
    ]):
        part = lr_sub[lr_sub["subgroup"] == sg_key].set_index("setup").loc[setup_order]
        vals = part["macro_f1"].to_numpy()
        bars = axes[0].bar(x + (idx - 0.5) * width, vals, width=width, label=sg_lbl, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.009, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    axes[0].set_title("LogReg Test Macro-F1 theo nhóm đủ/thiếu dữ liệu", fontweight="bold", fontsize=11)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["04\nComplete", "05\nMedian", "05\nMed+Ind", "05\nIter", "05\nIter+Ind"], fontsize=8.8)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_ylim(0.35, 0.72)
    axes[0].legend(loc="upper left", frameon=True, fontsize=8.8)

    # Panel B: Reconstruction NRMSE (RMSE / SD) on hidden test cells
    xc = np.arange(len(MISSING_COLS))
    for idx, (imp_name, color) in enumerate([("Median", "#457b9d"), ("IterativeImputer", "#f4a261")]):
        part = recon_df[recon_df["imputer"] == imp_name].set_index("column").loc[MISSING_COLS]
        vals = part["NRMSE_over_SD"].to_numpy()
        bars = axes[1].bar(xc + (idx - 0.5) * width, vals, width=width, label=imp_name, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    axes[1].set_title("Sai số tái tạo chuẩn hóa (RMSE / SD) trên ô thiếu Test", fontweight="bold", fontsize=11, pad=24)
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(MISSING_COLS, rotation=18, ha="right", fontsize=9)
    axes[1].set_ylabel("NRMSE = RMSE / SD (thấp hơn là tốt hơn)")
    axes[1].set_ylim(0, 1.24)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8.8)

    fig.suptitle(
        "Kiểm tra độ nhạy: phân nhóm đủ/thiếu & độ chính xác tái tạo giá trị thiếu (05 so với gốc 04)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_exp_subgroup_and_imputation_error.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df01 = pd.read_csv(DATA_DIR / "01_mri_summary_dx.csv")
    df04 = pd.read_csv(DATA_DIR / "04_multimodal_complete.csv")
    df05 = pd.read_csv(DATA_DIR / "05_multimodal_missing.csv")
    splits = pd.read_csv(OUT_DIR / "splits_synth_id.csv")

    # Verify strict leakage guards
    assert len(FORBIDDEN_COLS & set(MRI_NUM_COLS + CAT_COLS)) == 0
    assert len(FORBIDDEN_COLS & set(MM_NUM_COLS + CAT_COLS)) == 0

    m1 = df01.merge(splits[["SYNTH_ID", "split"]], on="SYNTH_ID", how="inner")
    m4 = df04.merge(splits[["SYNTH_ID", "split"]], on="SYNTH_ID", how="inner")
    m5 = df05.merge(splits[["SYNTH_ID", "split"]], on="SYNTH_ID", how="inner")

    # Align test rows identically by SYNTH_ID
    test_ids = sorted(splits.loc[splits["split"] == "test", "SYNTH_ID"].tolist())
    tr1, va1, te1 = m1[m1["split"] == "train"], m1[m1["split"] == "val"], m1.set_index("SYNTH_ID").loc[test_ids].reset_index()
    tr4, va4, te4 = m4[m4["split"] == "train"], m4[m4["split"] == "val"], m4.set_index("SYNTH_ID").loc[test_ids].reset_index()
    tr5, va5, te5 = m5[m5["split"] == "train"], m5[m5["split"] == "val"], m5.set_index("SYNTH_ID").loc[test_ids].reset_index()
    assert len(te1) == len(te4) == len(te5) == 435

    has_missing_test = te5[MISSING_COLS].isna().any(axis=1).to_numpy()

    setups = [
        ("01 MRI-only", tr1, va1, te1, MRI_NUM_COLS, None),
        ("04 Complete (oracle)", tr4, va4, te4, MM_NUM_COLS, None),
        ("05 Median", tr5, va5, te5, MM_NUM_COLS, lambda: SimpleImputer(strategy="median")),
        ("05 Median + Ind", tr5, va5, te5, MM_NUM_COLS, lambda: SimpleImputer(strategy="median", add_indicator=True)),
        ("05 Iterative", tr5, va5, te5, MM_NUM_COLS, lambda: IterativeImputer(random_state=RANDOM_STATE, max_iter=15)),
        ("05 Iterative + Ind", tr5, va5, te5, MM_NUM_COLS, lambda: IterativeImputer(random_state=RANDOM_STATE, max_iter=15, add_indicator=True)),
    ]

    metrics_rows = []
    subgroup_rows = []
    models = make_models()

    for model_name, clf_fn in models.items():
        for setup_name, tr, va, te, num_cols, imp_fn in setups:
            input_cols = num_cols + CAT_COLS
            pipe = make_pipeline(num_cols, imp_fn() if imp_fn else None, clf_fn())
            pipe.fit(tr[input_cols], tr["DX"])

            val_pred = pipe.predict(va[input_cols])
            test_pred = pipe.predict(te[input_cols])
            rec = recall_score(te["DX"], test_pred, labels=CLASS_ORDER, average=None, zero_division=0)

            metrics_rows.append(
                {
                    "model": model_name,
                    "setup": setup_name,
                    "n_raw_features": len(input_cols),
                    "val_macro_f1": round(float(f1_score(va["DX"], val_pred, average="macro")), 4),
                    "val_balanced_acc": round(float(balanced_accuracy_score(va["DX"], val_pred)), 4),
                    "test_macro_f1": round(float(f1_score(te["DX"], test_pred, average="macro")), 4),
                    "test_balanced_acc": round(float(balanced_accuracy_score(te["DX"], test_pred)), 4),
                    "test_accuracy": round(float(accuracy_score(te["DX"], test_pred)), 4),
                    "test_recall_CN": round(float(rec[0]), 4),
                    "test_recall_MCI": round(float(rec[1]), 4),
                    "test_recall_AD": round(float(rec[2]), 4),
                }
            )

            if setup_name != "01 MRI-only":
                for sg_label, mask in [
                    ("Đủ dữ liệu ở 05", ~has_missing_test),
                    ("Thiếu ≥1 biến ở 05", has_missing_test),
                ]:
                    yt = te["DX"].to_numpy()[mask]
                    yp = np.asarray(test_pred)[mask]
                    subgroup_rows.append(
                        {
                            "model": model_name,
                            "setup": setup_name,
                            "subgroup": sg_label,
                            "n_subgroup": int(mask.sum()),
                            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
                            "balanced_acc": round(float(balanced_accuracy_score(yt, yp)), 4),
                            "accuracy": round(float(accuracy_score(yt, yp)), 4),
                        }
                    )

    res_df = pd.DataFrame(metrics_rows)
    sub_df = pd.DataFrame(subgroup_rows)
    recon_df = evaluate_reconstruction(tr5, te5, te4)

    res_df.to_csv(OUT_DIR / "day06_exp_val_test_metrics.csv", index=False)
    sub_df.to_csv(OUT_DIR / "day06_exp_subgroup_test.csv", index=False)
    recon_df.to_csv(OUT_DIR / "day06_imputation_reconstruction_test.csv", index=False)

    plot_fig11_comparison(res_df)
    plot_fig12_subgroup_and_recon(sub_df, recon_df)

    print("=== EXPERIMENT RESULTS: 01 vs 04 vs 05 ===")
    print(res_df.to_string(index=False))
    print("\n=== SUBGROUP TEST RESULTS (COMPLETE vs MISSING >=1 IN 05) ===")
    print(sub_df.to_string(index=False))
    print("\n=== IMPUTATION RECONSTRUCTION ERROR ON HIDDEN TEST CELLS ===")
    print(recon_df.to_string(index=False))


if __name__ == "__main__":
    main()
