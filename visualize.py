from pathlib import Path

import kagglehub
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

TARGET_COLUMN = "Nutrition Density"
OUTPUT_DIR = Path("outputs")
FIG_DIR = OUTPUT_DIR / "figures"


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


def plot_target_distribution(df: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    sns.histplot(df[TARGET_COLUMN], kde=True, bins=30, color="#2A6F97")
    plt.title("Nutrition Density Distribution")
    plt.xlabel(TARGET_COLUMN)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "nutrition_density_distribution.png", dpi=150)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame):
    numeric_cols = [col for col in df.columns if col != "Food"]
    corr = df[numeric_cols].corr(numeric_only=True)
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.2)
    plt.title("Nutrient Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def plot_top_correlations(df: pd.DataFrame):
    numeric_cols = [col for col in df.columns if col != "Food"]
    corr = df[numeric_cols].corr(numeric_only=True)
    top_corr = (
        corr[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN])
        .sort_values(ascending=False)
        .head(10)
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(x=top_corr.values, y=top_corr.index, color="#2A6F97")
    plt.title("Top Correlated Nutrients vs Nutrition Density")
    plt.xlabel("Correlation")
    plt.ylabel("Nutrient")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "top_correlations.png", dpi=150)
    plt.close()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = clean_dataframe(load_dataset())
    plot_target_distribution(df)
    plot_correlation_heatmap(df)
    plot_top_correlations(df)
    plot_cluster_pca()

    print(f"Figures saved to {FIG_DIR.resolve()}")


def plot_cluster_pca():
    pca_path = OUTPUT_DIR / "cluster_pca.csv"
    if not pca_path.exists():
        return
    pca_df = pd.read_csv(pca_path)
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=pca_df,
        x="pc1",
        y="pc2",
        hue="cluster",
        palette="tab10",
        s=20,
        linewidth=0,
    )
    plt.title("Food Clusters (PCA Projection)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "cluster_pca.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
