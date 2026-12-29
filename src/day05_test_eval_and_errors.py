"""Day 5: Single-shot locked test evaluation (n=435) and data-driven error analysis."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
    recall_score,
    precision_score,
    confusion_matrix,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "entrance_test" / "01_mri_summary_dx.csv"
SPLITS_PATH = PROJECT_DIR / "outputs" / "splits_synth_id.csv"
SELECTED_PATH = PROJECT_DIR / "outputs" / "day04_selected_models.json"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

CLASS_ORDER = ["CN", "MCI", "AD"]
FORBIDDEN_COLS = {"SYNTH_ID", "DX", "DX_AD_CN", "MMSE", "SYNTH_COHORT", "split"}
ERROR_FEATURES = [
    "Hippocampus_ICV_ratio",
    "Entorhinal_ICV_ratio",
    "Ventricles_ICV_ratio",
    "WholeBrain_ICV_ratio",
    "MidTemp_ICV_ratio",
    "AGE",
]


def build_estimator(family: str, params: dict):
    """Instantiate estimator matching Day 4 selected configuration."""
    if family == "Dummy":
        return DummyClassifier(**params)
    if family == "LogisticRegression":
        return LogisticRegression(**params)
    if family == "RandomForest":
        return RandomForestClassifier(**params, n_jobs=-1)
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(**params)
    raise ValueError(f"Unknown model family: {family}")


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop",
    )


def plot_fig08_confusion_matrices(cm_dict: dict[str, np.ndarray], model_titles: dict[str, str]) -> None:
    """Plot 1x3 row-normalized confusion matrices on locked test (n=435) with counts and row %."""
    fams = ["LogisticRegression", "RandomForest", "HistGradientBoosting"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    for ax, fam in zip(axes, fams):
        cm = cm_dict[fam]
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.where(row_sums > 0, 100.0 * cm / row_sums, 0.0)
        annot = np.array(
            [[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(3)] for i in range(3)]
        )
        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=80,
            cbar=False,
            xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER,
            linewidths=0.8,
            linecolor="white",
            annot_kws={"fontsize": 10.5, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(model_titles[fam], fontweight="bold", fontsize=11)
        ax.set_xlabel("Nhãn dự đoán (Predicted DX)")
        ax.set_ylabel("Nhãn thật (True DX)" if fam == "LogisticRegression" else "")

    fig.suptitle(
        "Ma trận nhầm lẫn trên tập Test đã khóa (n = 435; CN=172, MCI=194, AD=69)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_test_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig09_mci_errors(mci_df: pd.DataFrame) -> None:
    """Plot 1x3 boxplots comparing MCI->CN, MCI correct, and MCI->AD on key MRI ratios."""
    feats = [
        ("Hippocampus_ICV_ratio", "Hippocampus / ICV"),
        ("Entorhinal_ICV_ratio", "Entorhinal / ICV"),
        ("Ventricles_ICV_ratio", "Ventricles / ICV"),
    ]
    order_raw = ["CN", "MCI", "AD"]
    counts = {cls: int((mci_df["pred_RF"] == cls).sum()) for cls in order_raw}
    label_map = {
        "CN": f"MCI → CN\n(sai, n={counts['CN']})",
        "MCI": f"MCI → MCI\n(đúng, n={counts['MCI']})",
        "AD": f"MCI → AD\n(sai, n={counts['AD']})",
    }
    mci_df = mci_df.copy()
    mci_df["error_group"] = mci_df["pred_RF"].map(label_map)
    plot_order = [label_map[c] for c in order_raw]
    palette = {
        label_map["CN"]: "#2a9d8f",
        label_map["MCI"]: "#e9c46a",
        label_map["AD"]: "#e76f51",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9))
    for ax, (col, title) in zip(axes, feats):
        sns.boxplot(
            data=mci_df,
            x="error_group",
            y=col,
            hue="error_group",
            order=plot_order,
            hue_order=plot_order,
            palette=palette,
            legend=False,
            width=0.55,
            fliersize=3,
            ax=ax,
        )
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel(col)

    fig.suptitle(
        f"Phân tích lỗi trong lớp thật MCI (RF d=6, bal trên Test; n = {len(mci_df)})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig09_error_analysis_mci.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig10_ad_and_importance(ad_df: pd.DataFrame, imp_df: pd.DataFrame) -> None:
    """Plot AD correct vs misclassified Hippocampus_ICV_ratio and RF feature importances (from train)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    ad_df = ad_df.copy()
    n_ok = int((ad_df["pred_RF"] == "AD").sum())
    n_err = int((ad_df["pred_RF"] != "AD").sum())
    lbl_ok = f"AD đoán đúng\n(n={n_ok})"
    lbl_err = f"AD đoán nhầm\n(MCI/CN, n={n_err})"
    ad_df["ad_group"] = np.where(ad_df["pred_RF"] == "AD", lbl_ok, lbl_err)
    order = [lbl_ok, lbl_err]
    pal = {lbl_ok: "#e76f51", lbl_err: "#457b9d"}

    sns.boxplot(
        data=ad_df,
        x="ad_group",
        y="Hippocampus_ICV_ratio",
        hue="ad_group",
        order=order,
        hue_order=order,
        palette=pal,
        legend=False,
        width=0.5,
        fliersize=3,
        ax=axes[0],
    )
    sns.stripplot(
        data=ad_df,
        x="ad_group",
        y="Hippocampus_ICV_ratio",
        order=order,
        color="black",
        alpha=0.4,
        size=4,
        jitter=0.14,
        ax=axes[0],
    )
    axes[0].set_title(f"Lớp thật AD trên Test (n = {len(ad_df)}): RF(d=6, bal)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Hippocampus_ICV_ratio")

    imp_sorted = imp_df.sort_values("rf_importance", ascending=True)
    axes[1].barh(
        imp_sorted["feature"],
        imp_sorted["rf_importance"],
        color="#264653",
        edgecolor="white",
    )
    axes[1].set_title("Độ quan trọng đặc trưng (RF d=6, bal; học trên train)", fontweight="bold")
    axes[1].set_xlabel("Gini Importance (train, n = 1.305)")
    max_v = imp_sorted["rf_importance"].max()
    axes[1].set_xlim(0, max_v * 1.18)
    for idx, v in enumerate(imp_sorted["rf_importance"]):
        axes[1].text(v + max_v * 0.015, idx, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_error_analysis_ad_and_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df01 = pd.read_csv(DATA_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    with open(SELECTED_PATH, encoding="utf-8") as f:
        sel = json.load(f)

    df = df01.merge(splits[["SYNTH_ID", "split"]], on="SYNTH_ID", how="inner")
    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    assert len(train_df) == 1305 and len(test_df) == 435
    assert set(train_df["SYNTH_ID"]).isdisjoint(set(test_df["SYNTH_ID"]))

    y_train = train_df["DX"]
    y_test = test_df["DX"]

    metrics_rows = []
    cm_rows = []
    cm_dict = {}
    model_titles = {}
    preds_df = test_df[["SYNTH_ID", "DX", "AGE", "PTGENDER", "ICV"] + [c for c in ERROR_FEATURES if c != "AGE"]].copy()
    imp_df = None

    for fam in ["Dummy", "LogisticRegression", "RandomForest", "HistGradientBoosting"]:
        info = sel["selected_models"][fam]
        num_cols = info["num_cols"]
        cat_cols = info["cat_cols"]
        input_cols = num_cols + cat_cols
        assert len(FORBIDDEN_COLS & set(input_cols)) == 0

        pre = build_preprocessor(num_cols, cat_cols)
        clf = build_estimator(fam, info["params"])
        pipe = Pipeline(steps=[("preprocessor", pre), ("classifier", clf)])
        pipe.fit(train_df[input_cols], y_train)

        y_pred = pipe.predict(test_df[input_cols])
        col_short = {"Dummy": "Dummy", "LogisticRegression": "LogReg", "RandomForest": "RF", "HistGradientBoosting": "HistGB"}[fam]
        preds_df[f"pred_{col_short}"] = y_pred

        rec = recall_score(y_test, y_pred, labels=CLASS_ORDER, average=None, zero_division=0)
        prec = precision_score(y_test, y_pred, labels=CLASS_ORDER, average=None, zero_division=0)
        f1_cls = f1_score(y_test, y_pred, labels=CLASS_ORDER, average=None, zero_division=0)

        metrics_rows.append(
            {
                "family": fam,
                "model_label": info["model_label"],
                "feature_set": info["feature_set"],
                "val_macro_f1": info["val_macro_f1"],
                "test_macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "val_balanced_acc": info["val_balanced_accuracy"],
                "test_balanced_acc": round(float(balanced_accuracy_score(y_test, y_pred)), 4),
                "val_accuracy": info["val_accuracy"],
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "test_recall_CN": round(float(rec[0]), 4),
                "test_recall_MCI": round(float(rec[1]), 4),
                "test_recall_AD": round(float(rec[2]), 4),
                "test_precision_CN": round(float(prec[0]), 4),
                "test_precision_MCI": round(float(prec[1]), 4),
                "test_precision_AD": round(float(prec[2]), 4),
                "test_f1_CN": round(float(f1_cls[0]), 4),
                "test_f1_MCI": round(float(f1_cls[1]), 4),
                "test_f1_AD": round(float(f1_cls[2]), 4),
            }
        )

        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        cm_dict[fam] = cm
        model_titles[fam] = f"{info['model_label']}\nMacro-F1={metrics_rows[-1]['test_macro_f1']:.3f} | BalAcc={metrics_rows[-1]['test_balanced_acc']:.3f}"
        for i, true_cls in enumerate(CLASS_ORDER):
            cm_rows.append(
                {
                    "family": fam,
                    "model_label": info["model_label"],
                    "true_DX": true_cls,
                    "pred_CN": int(cm[i, 0]),
                    "pred_MCI": int(cm[i, 1]),
                    "pred_AD": int(cm[i, 2]),
                    "row_total": int(cm[i].sum()),
                }
            )

        # Extract feature importance / coefficients trained strictly on train
        if fam == "RandomForest":
            feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
            clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feat_names]
            rf_df = pd.DataFrame({"feature": clean_names, "rf_importance": pipe.named_steps["classifier"].feature_importances_})
            imp_df = rf_df if imp_df is None else imp_df.merge(rf_df, on="feature", how="outer")
        if fam == "LogisticRegression":
            lr_clf = pipe.named_steps["classifier"]
            feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
            clean_names = [fn.replace("num__", "").replace("cat__", "") for fn in feat_names]
            coef_df = pd.DataFrame(lr_clf.coef_.T, columns=[f"logreg_coef_{c}" for c in lr_clf.classes_])
            coef_df.insert(0, "feature", clean_names)
            imp_df = coef_df if imp_df is None else imp_df.merge(coef_df, on="feature", how="outer")

    metrics_df = pd.DataFrame(metrics_rows)
    cm_df = pd.DataFrame(cm_rows)

    metrics_df.to_csv(OUT_DIR / "day05_test_metrics.csv", index=False)
    cm_df.to_csv(OUT_DIR / "day05_test_confusion_matrices.csv", index=False)
    preds_df.to_csv(OUT_DIR / "day05_test_predictions.csv", index=False)
    imp_df.sort_values("rf_importance", ascending=False).to_csv(OUT_DIR / "day05_feature_importance_train.csv", index=False)

    # Error breakdown for primary model RF(d=6, bal)
    cm_rf = cm_dict["RandomForest"]
    breakdown_rows = []
    for i, t_cls in enumerate(CLASS_ORDER):
        denom = int(cm_rf[i].sum())
        for j, p_cls in enumerate(CLASS_ORDER):
            k = int(cm_rf[i, j])
            breakdown_rows.append(
                {
                    "true_DX": t_cls,
                    "pred_DX": p_cls,
                    "is_correct": t_cls == p_cls,
                    "count": k,
                    "class_total": denom,
                    "row_pct": round(100.0 * k / denom, 2),
                }
            )
    breakdown_df = pd.DataFrame(breakdown_rows)
    breakdown_df.to_csv(OUT_DIR / "day05_error_breakdown_rf.csv", index=False)

    # Hypothesis test 1: Inside true MCI (test, n=194), compare MCI->CN and MCI->AD vs MCI->MCI
    mci_df = preds_df[preds_df["DX"] == "MCI"].copy()
    mci_rows = []
    for col in ERROR_FEATURES:
        g_cn = mci_df.loc[mci_df["pred_RF"] == "CN", col]
        g_mci = mci_df.loc[mci_df["pred_RF"] == "MCI", col]
        g_ad = mci_df.loc[mci_df["pred_RF"] == "AD", col]

        p_cn_vs_mci = float(stats.mannwhitneyu(g_cn, g_mci, alternative="two-sided").pvalue) if len(g_cn) >= 5 and len(g_mci) >= 5 else np.nan
        p_ad_vs_mci = float(stats.mannwhitneyu(g_ad, g_mci, alternative="two-sided").pvalue) if len(g_ad) >= 5 and len(g_mci) >= 5 else np.nan

        mci_rows.append(
            {
                "feature": col,
                "n_MCI_to_CN": len(g_cn),
                "median_MCI_to_CN": float(g_cn.median()),
                "iqr_MCI_to_CN": float(g_cn.quantile(0.75) - g_cn.quantile(0.25)),
                "n_MCI_correct": len(g_mci),
                "median_MCI_correct": float(g_mci.median()),
                "iqr_MCI_correct": float(g_mci.quantile(0.75) - g_mci.quantile(0.25)),
                "n_MCI_to_AD": len(g_ad),
                "median_MCI_to_AD": float(g_ad.median()),
                "iqr_MCI_to_AD": float(g_ad.quantile(0.75) - g_ad.quantile(0.25)),
                "p_MCI_to_CN_vs_correct": round(p_cn_vs_mci, 5) if not np.isnan(p_cn_vs_mci) else np.nan,
                "p_MCI_to_AD_vs_correct": round(p_ad_vs_mci, 5) if not np.isnan(p_ad_vs_mci) else np.nan,
            }
        )
    mci_hyp_df = pd.DataFrame(mci_rows)
    mci_hyp_df.to_csv(OUT_DIR / "day05_error_hypothesis_mci.csv", index=False)

    # Hypothesis test 2: Inside true AD (test, n=69), compare AD correct vs AD misclassified (MCI/CN)
    ad_df = preds_df[preds_df["DX"] == "AD"].copy()
    ad_rows = []
    for col in ERROR_FEATURES:
        g_ok = ad_df.loc[ad_df["pred_RF"] == "AD", col]
        g_err = ad_df.loc[ad_df["pred_RF"] != "AD", col]
        p_val = float(stats.mannwhitneyu(g_ok, g_err, alternative="two-sided").pvalue) if len(g_ok) >= 5 and len(g_err) >= 5 else np.nan
        ad_rows.append(
            {
                "feature": col,
                "n_AD_correct": len(g_ok),
                "median_AD_correct": float(g_ok.median()),
                "iqr_AD_correct": float(g_ok.quantile(0.75) - g_ok.quantile(0.25)),
                "n_AD_misclassified": len(g_err),
                "median_AD_misclassified": float(g_err.median()),
                "iqr_AD_misclassified": float(g_err.quantile(0.75) - g_err.quantile(0.25)),
                "mannwhitney_p": round(p_val, 5) if not np.isnan(p_val) else np.nan,
            }
        )
    ad_hyp_df = pd.DataFrame(ad_rows)
    ad_hyp_df.to_csv(OUT_DIR / "day05_error_hypothesis_ad.csv", index=False)

    plot_fig08_confusion_matrices(cm_dict, model_titles)
    plot_fig09_mci_errors(mci_df)
    plot_fig10_ad_and_importance(ad_df, imp_df)

    print("=== FINAL LOCKED TEST RESULTS (n=435) ===")
    cols_show = ["model_label", "val_macro_f1", "test_macro_f1", "val_balanced_acc", "test_balanced_acc", "test_accuracy", "test_recall_CN", "test_recall_MCI", "test_recall_AD"]
    print(metrics_df[cols_show].to_string(index=False))
    print("\n=== CONFUSION MATRICES (TEST) ===")
    print(cm_df.to_string(index=False))
    print("\n=== ERROR HYPOTHESIS: TRUE MCI (RF d=6, bal) ===")
    print(mci_hyp_df.round(5).to_string(index=False))
    print("\n=== ERROR HYPOTHESIS: TRUE AD (RF d=6, bal) ===")
    print(ad_hyp_df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
