import json
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd

TARGET_COLUMN = "Nutrition Density"
OUTPUT_DIR = Path("outputs")


def find_dataset_csvs(root: Path) -> list[Path]:
    group_csvs = sorted(root.rglob("FOOD-DATA-GROUP*.csv"))
    if group_csvs:
        return group_csvs
    csv_files = [
        path
        for path in sorted(root.rglob("*.csv"))
        if "description" not in path.name.lower()
    ]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {root}")
    return csv_files


def load_dataset() -> pd.DataFrame:
    dataset_path = kagglehub.dataset_download("utsavdey1410/food-nutrition-dataset")
    csv_paths = find_dataset_csvs(Path(dataset_path))
    frames = [pd.read_csv(path) for path in csv_paths]
    return pd.concat(frames, ignore_index=True)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]
    if "food" in df.columns and "Food" not in df.columns:
        df = df.rename(columns={"food": "Food"})

    unnamed_cols = [col for col in df.columns if col.lower().startswith("unnamed")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    if TARGET_COLUMN not in df.columns:
        raise KeyError(
            f"Target column '{TARGET_COLUMN}' not found in dataset columns: {df.columns.tolist()}"
        )

    numeric_cols = [col for col in df.columns if col != "Food"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=[TARGET_COLUMN])
    for col in numeric_cols:
        if df[col].isna().all():
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(df[col].median())

    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = clean_dataframe(load_dataset())
    numeric_cols = [col for col in df.columns if col != "Food"]

    summary = {
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "numeric_columns": numeric_cols,
        "missing_values": df.isna().sum().to_dict(),
    }

    stats = df[numeric_cols].describe().T
    stats.to_csv(OUTPUT_DIR / "summary_stats.csv")

    corr = df[numeric_cols].corr(numeric_only=True)
    corr.to_csv(OUTPUT_DIR / "correlations.csv")

    top_corr = (
        corr[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN])
        .sort_values(ascending=False)
        .head(10)
    )
    top_corr.to_csv(OUTPUT_DIR / "top_correlations.csv", header=["correlation"])

    (OUTPUT_DIR / "analysis_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Analysis outputs saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
