"""Day 4: Leak-free modeling pipeline and validation-based model selection on 01_mri_summary_dx.csv.

IMPORTANT: This script evaluates ONLY on the validation split (n=435).
The locked test split (n=435) is intentionally NOT touched here; it is reserved for Day 5.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, recall_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "entrance_test" / "01_mri_summary_dx.csv"
SPLITS_PATH = PROJECT_DIR / "outputs" / "splits_synth_id.csv"
OUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

RANDOM_STATE = 42
CLASS_ORDER = ["CN", "MCI", "AD"]
CAT_COLS = ["PTGENDER"]
FORBIDDEN_COLS = {"SYNTH_ID", "DX", "DX_AD_CN", "MMSE", "SYNTH_COHORT", "split"}

FEATURE_SETS = {
    "demo+ratios": [
        "AGE",
        "PTEDUCAT",
        "Ventricles_ICV_ratio",
        "Hippocampus_ICV_ratio",
        "WholeBrain_ICV_ratio",
        "Entorhinal_ICV_ratio",
        "Fusiform_ICV_ratio",
        "MidTemp_ICV_ratio",
    ],
    "demo+ratios+ICV": [
        "AGE",
        "PTEDUCAT",
        "ICV",
        "Ventricles_ICV_ratio",
        "Hippocampus_ICV_ratio",
        "WholeBrain_ICV_ratio",
        "Entorhinal_ICV_ratio",
        "Fusiform_ICV_ratio",
        "MidTemp_ICV_ratio",
    ],
}


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build leak-free ColumnTransformer: StandardScaler for numeric, OneHotEncoder for PTGENDER."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop",
    )


def get_candidate_models() -> list[dict]:
    """Define baseline and candidate classifiers across linear and tree-based families."""
    candidates = [
        {
            "family": "Dummy",
            "label": "Dummy(most_frequent)",
            "params_str": "strategy='most_frequent'",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "params": {"strategy": "most_frequent"},
        }
    ]

    for cw in [None, "balanced"]:
        cw_lbl = "bal" if cw == "balanced" else "none"
        for alpha in [0.1, 1.0, 10.0]:
            candidates.append(
                {
                    "family": "LogisticRegression",
                    "label": f"LogReg(a={alpha}, {cw_lbl})",
                    "params_str": f"alpha={alpha}, class_weight={cw}, max_iter=1000",
                    "estimator": LogisticRegression(
                        alpha=alpha,
                        class_weight=cw,
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                    "params": {"alpha": alpha, "class_weight": cw, "max_iter": 1000, "random_state": RANDOM_STATE},
                }
            )

    for cw in [None, "balanced"]:
        cw_lbl = "bal" if cw == "balanced" else "none"
        for depth in [4, 6, 10, None]:
            d_lbl = "None" if depth is None else str(depth)
            candidates.append(
                {
                    "family": "RandomForest",
                    "label": f"RF(d={d_lbl}, {cw_lbl})",
                    "params_str": f"n_estimators=300, max_depth={depth}, min_samples_leaf=5, class_weight={cw}",
                    "estimator": RandomForestClassifier(
                        n_estimators=300,
                        max_depth=depth,
                        min_samples_leaf=5,
                        class_weight=cw,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                    "params": {
                        "n_estimators": 300,
                        "max_depth": depth,
                        "min_samples_leaf": 5,
                        "class_weight": cw,
                        "random_state": RANDOM_STATE,
                    },
                }
            )

    for cw in [None, "balanced"]:
        cw_lbl = "bal" if cw == "balanced" else "none"
        for depth in [3, 5]:
            candidates.append(
                {
                    "family": "HistGradientBoosting",
                    "label": f"HistGB(d={depth}, {cw_lbl})",
                    "params_str": f"max_depth={depth}, learning_rate=0.05, max_iter=200, class_weight={cw}",
                    "estimator": HistGradientBoostingClassifier(
                        max_depth=depth,
                        learning_rate=0.05,
                        max_iter=200,
                        class_weight=cw,
                        random_state=RANDOM_STATE,
                    ),
                    "params": {
                        "max_depth": depth,
                        "learning_rate": 0.05,
                        "max_iter": 200,
                        "class_weight": cw,
                        "random_state": RANDOM_STATE,
                    },
                }
            )
    return candidates


def plot_fig07_val_comparison(best_df: pd.DataFrame, n_val: int) -> None:
    """Plot Macro-F1, Balanced Accuracy, and AD Recall for key configurations on validation."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    metrics = [
        ("macro_f1", "Macro-F1", "#264653"),
        ("balanced_accuracy", "Balanced Accuracy", "#2a9d8f"),
        ("recall_AD", "Recall lớp AD", "#e76f51"),
    ]
    x = np.arange(len(best_df))
    width = 0.25

    for i, (col, label, color) in enumerate(metrics):
        vals = best_df[col].to_numpy()
        bars = ax.bar(x + (i - 1) * width, vals, width=width, label=label, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                rotation=0,
            )

    ax.set_title(
        f"So sánh mô hình đại diện trên tập Validation (n = {n_val}, bảng 01)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Điểm số (0 – 1)")
    ax.set_ylim(0, 0.80)
    ax.set_xticks(x)
    ax.set_xticklabels(best_df["plot_label"].tolist(), rotation=18, ha="right", fontsize=9)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_val_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df01 = pd.read_csv(DATA_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    df = df01.merge(splits[["SYNTH_ID", "split"]], on="SYNTH_ID", how="inner")
    assert len(df) == len(df01)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    assert len(train_df) == 1305 and len(val_df) == 435

    y_train = train_df["DX"]
    y_val = val_df["DX"]

    rows = []
    for fset_name, num_cols in FEATURE_SETS.items():
        input_cols = num_cols + CAT_COLS
        # Strict leakage guard
        leaked = FORBIDDEN_COLS & set(input_cols)
        assert len(leaked) == 0, f"Forbidden columns in input: {leaked}"

        X_train = train_df[input_cols]
        X_val = val_df[input_cols]

        for cand in get_candidate_models():
            pre = build_preprocessor(num_cols, CAT_COLS)
            pipe = Pipeline(steps=[("preprocessor", pre), ("classifier", cand["estimator"])])
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_val)

            rec_arr = recall_score(y_val, y_pred, labels=CLASS_ORDER, average=None, zero_division=0)
            rows.append(
                {
                    "feature_set": fset_name,
                    "n_raw_features": len(input_cols),
                    "family": cand["family"],
                    "model_label": cand["label"],
                    "preprocessing": "StandardScaler(num) + OneHotEncoder(PTGENDER)",
                    "params_str": cand["params_str"],
                    "params_json": json.dumps(cand["params"]),
                    "macro_f1": round(float(f1_score(y_val, y_pred, average="macro", zero_division=0)), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y_val, y_pred)), 4),
                    "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
                    "recall_CN": round(float(rec_arr[0]), 4),
                    "recall_MCI": round(float(rec_arr[1]), 4),
                    "recall_AD": round(float(rec_arr[2]), 4),
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "day04_val_model_comparison.csv", index=False)

    # Pick feature set with best average of best-per-family Macro-F1 (excluding Dummy)
    non_dummy = res_df[res_df["family"] != "Dummy"]
    fset_scores = (
        non_dummy.groupby(["feature_set", "family"])["macro_f1"]
        .max()
        .groupby("feature_set")
        .mean()
        .sort_values(ascending=False)
    )
    selected_feature_set = str(fset_scores.index[0])

    # Select best model per family within the selected feature set (tie-break: balanced_accuracy)
    sub_sel = res_df[res_df["feature_set"] == selected_feature_set].copy()
    selected_models = {}
    for fam in ["Dummy", "LogisticRegression", "RandomForest", "HistGradientBoosting"]:
        fam_df = sub_sel[sub_sel["family"] == fam].sort_values(
            by=["macro_f1", "balanced_accuracy"], ascending=False
        )
        best = fam_df.iloc[0]
        selected_models[fam] = {
            "model_label": best["model_label"],
            "feature_set": selected_feature_set,
            "num_cols": FEATURE_SETS[selected_feature_set],
            "cat_cols": CAT_COLS,
            "params": json.loads(best["params_json"]),
            "val_macro_f1": float(best["macro_f1"]),
            "val_balanced_accuracy": float(best["balanced_accuracy"]),
            "val_accuracy": float(best["accuracy"]),
            "val_recall_CN": float(best["recall_CN"]),
            "val_recall_MCI": float(best["recall_MCI"]),
            "val_recall_AD": float(best["recall_AD"]),
        }

    payload = {
        "random_state": RANDOM_STATE,
        "selected_feature_set": selected_feature_set,
        "feature_set_avg_best_macro_f1": {k: round(float(v), 4) for k, v in fset_scores.items()},
        "selected_models": selected_models,
        "note": "Selected strictly on validation split (n=435). Locked test split (n=435) untouched.",
    }
    with open(OUT_DIR / "day04_selected_models.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Plot representative comparison: Dummy + default LogReg(none) + best balanced per family
    plot_rows = []
    for fam_lbl, display_lbl in [
        ("Dummy(most_frequent)", "Dummy\n(most_freq)"),
        ("LogReg(a=1.0, none)", "LogReg\n(mặc định)"),
        ("RF(d=None, none)", "RF\n(mặc định)"),
    ]:
        row = sub_sel[sub_sel["model_label"] == fam_lbl].iloc[0].to_dict()
        row["plot_label"] = display_lbl
        plot_rows.append(row)

    for fam, prefix in [
        ("LogisticRegression", "LogReg tốt nhất"),
        ("RandomForest", "RF tốt nhất"),
        ("HistGradientBoosting", "HistGB tốt nhất"),
    ]:
        lbl = selected_models[fam]["model_label"]
        row = sub_sel[sub_sel["model_label"] == lbl].iloc[0].to_dict()
        row["plot_label"] = f"{prefix}\n{lbl.split('(', 1)[1].rstrip(')')}"
        if row["model_label"] not in {r["model_label"] for r in plot_rows}:
            plot_rows.append(row)

    plot_fig07_val_comparison(pd.DataFrame(plot_rows), len(val_df))

    print("=== FEATURE SET SCORE (mean of best Macro-F1 across 3 ML families) ===")
    print(fset_scores.round(4).to_string())
    print(f"\nSelected feature set: {selected_feature_set}")
    print("\n=== BEST PER FAMILY ON SELECTED FEATURE SET (VAL n=435) ===")
    for fam, info in selected_models.items():
        print(
            f"{fam:22s} | {info['model_label']:22s} | macroF1={info['val_macro_f1']:.4f} | "
            f"balAcc={info['val_balanced_accuracy']:.4f} | acc={info['val_accuracy']:.4f} | "
            f"rec=(CN:{info['val_recall_CN']:.3f}, MCI:{info['val_recall_MCI']:.3f}, AD:{info['val_recall_AD']:.3f})"
        )


if __name__ == "__main__":
    main()
