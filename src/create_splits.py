"""Create and lock stratified 60/20/20 train/val/test splits by SYNTH_ID."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "entrance_test" / "01_mri_summary_dx.csv"
OUT_DIR = PROJECT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CLASS_ORDER = ["CN", "MCI", "AD"]


def create_stratified_splits(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Split 2,175 unique SYNTH_IDs into 60% train, 20% val, 20% test stratified by DX."""
    assert df["SYNTH_ID"].nunique() == len(df), "SYNTH_ID must be unique in 01_mri_summary_dx.csv"

    dev_df, test_df = train_test_split(
        df[["SYNTH_ID", "DX"]],
        test_size=0.20,
        stratify=df["DX"],
        random_state=random_state,
    )
    train_df, val_df = train_test_split(
        dev_df,
        test_size=0.25,  # 0.25 * 0.80 = 0.20 of full dataset
        stratify=dev_df["DX"],
        random_state=random_state,
    )

    train_ids = set(train_df["SYNTH_ID"])
    val_ids = set(val_df["SYNTH_ID"])
    test_ids = set(test_df["SYNTH_ID"])
    all_ids = set(df["SYNTH_ID"])

    assert len(train_ids & val_ids) == 0, "Train and val overlap!"
    assert len(train_ids & test_ids) == 0, "Train and test overlap!"
    assert len(val_ids & test_ids) == 0, "Val and test overlap!"
    assert (train_ids | val_ids | test_ids) == all_ids, "Splits do not cover all SYNTH_IDs!"
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(df), "Row count mismatch!"

    split_map = {}
    for sid in train_ids:
        split_map[sid] = "train"
    for sid in val_ids:
        split_map[sid] = "val"
    for sid in test_ids:
        split_map[sid] = "test"

    out = df[["SYNTH_ID", "DX"]].copy()
    out["split"] = out["SYNTH_ID"].map(split_map)
    return out


def summarize_splits(split_df: pd.DataFrame) -> pd.DataFrame:
    """Build class distribution summary across full, dev, train, val, and test."""
    parts = [
        ("full", split_df),
        ("dev (train+val)", split_df[split_df["split"].isin(["train", "val"])]),
        ("train", split_df[split_df["split"] == "train"]),
        ("val", split_df[split_df["split"] == "val"]),
        ("test", split_df[split_df["split"] == "test"]),
    ]
    rows = []
    total_n = len(split_df)
    for name, part in parts:
        n = len(part)
        vc = part["DX"].value_counts()
        row = {
            "partition": name,
            "n_total": n,
            "pct_of_full": round(100.0 * n / total_n, 2),
        }
        for cls in CLASS_ORDER:
            c = int(vc.get(cls, 0))
            row[f"n_{cls}"] = c
            row[f"pct_{cls}"] = round(100.0 * c / n, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    split_df = create_stratified_splits(df, random_state=RANDOM_STATE)
    summary_df = summarize_splits(split_df)

    split_df.to_csv(OUT_DIR / "splits_synth_id.csv", index=False)
    summary_df.to_csv(OUT_DIR / "split_summary.csv", index=False)

    print(f"Locked splits with random_state={RANDOM_STATE} -> outputs/splits_synth_id.csv")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
