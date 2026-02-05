from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TARGET_COLUMN = "Nutrition Density"
OUTPUT_DIR = Path("outputs")
MACRO_COLUMNS = ["Caloric Value", "Fat", "Carbohydrates", "Protein", "Sugars"]
K_SWEEP = range(3, 9)
LATENT_DIM = 8
EPOCHS = 80
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
USDA_GROUPS = {
    "leafy_greens": ["spinach", "kale", "lettuce", "romaine", "arugula", "collard"],
    "red_orange_vegetables": [
        "carrot",
        "tomato",
        "red pepper",
        "pepper",
        "pumpkin",
        "sweet potato",
    ],
    "legumes": ["bean", "lentil", "chickpea", "pea", "soy", "edamame"],
    "starchy_vegetables": ["potato", "corn", "yam", "cassava", "plantain"],
    "cruciferous": ["broccoli", "cauliflower", "cabbage", "brussels", "bok choy"],
    "fruits": ["apple", "banana", "orange", "berry", "grape", "melon", "pear", "peach"],
    "nuts_seeds": ["almond", "peanut", "walnut", "cashew", "pistachio", "seed"],
    "dairy": ["milk", "cheese", "yogurt", "butter"],
    "grains": ["rice", "wheat", "bread", "oat", "pasta", "barley", "quinoa"],
    "meat_poultry_seafood": ["beef", "pork", "chicken", "turkey", "fish", "salmon"],
}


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


def summarize_clusters(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    numeric_cols = [col for col in df.columns if col != "Food"]
    summary = (
        df[numeric_cols]
        .assign(cluster=labels)
        .groupby("cluster")
        .mean()
        .reset_index()
    )
    return summary


def nutrient_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in ("Food", TARGET_COLUMN)]


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def train_autoencoder(features: np.ndarray) -> Autoencoder:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(features.shape[1], LATENT_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(features).float())
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch % 20 == 0 or epoch == 1:
            avg_loss = float(np.mean(losses)) if losses else float("nan")
            print(f"Epoch {epoch:03d} | AE Loss: {avg_loss:.6f}")

    return model


def encode_features(model: Autoencoder, features: np.ndarray) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        embeddings = model.encoder(torch.from_numpy(features).float().to(device))
    return embeddings.cpu().numpy()


def select_k(features: np.ndarray) -> tuple[int, pd.DataFrame]:
    sweep_rows = []
    best_k = None
    best_score = -1.0
    for k in K_SWEEP:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(features)
        score = silhouette_score(features, labels)
        sweep_rows.append({"k": k, "silhouette": score})
        if score > best_score:
            best_score = score
            best_k = k
    sweep_df = pd.DataFrame(sweep_rows).sort_values("k")
    return int(best_k), sweep_df


def macro_profile(summary: pd.DataFrame) -> pd.DataFrame:
    cols = [col for col in MACRO_COLUMNS if col in summary.columns]
    return summary[["cluster", TARGET_COLUMN] + cols].sort_values(TARGET_COLUMN)


def compare_macro_patterns(kmeans_summary: pd.DataFrame, agg_summary: pd.DataFrame) -> float:
    k_macro = macro_profile(kmeans_summary)
    a_macro = macro_profile(agg_summary)
    cols = [col for col in MACRO_COLUMNS if col in k_macro.columns and col in a_macro.columns]
    if not cols:
        return float("nan")
    k_vec = k_macro[cols].to_numpy().ravel()
    a_vec = a_macro[cols].to_numpy().ravel()
    if len(k_vec) != len(a_vec):
        return float("nan")
    return float(np.corrcoef(k_vec, a_vec)[0, 1])


def assign_usda_group(food_name: str) -> str:
    name = food_name.lower()
    for group, keywords in USDA_GROUPS.items():
        for keyword in keywords:
            if keyword in name:
                return group
    return "other"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = clean_dataframe(load_dataset())
    numeric_cols = nutrient_columns(df)

    scaler = StandardScaler()
    features = scaler.fit_transform(df[numeric_cols])

    autoencoder = train_autoencoder(features)
    embeddings = encode_features(autoencoder, features)
    pd.DataFrame(embeddings).to_csv(OUTPUT_DIR / "latent_embeddings.csv", index=False)

    best_k, sweep_df = select_k(embeddings)
    sweep_df.to_csv(OUTPUT_DIR / "k_sweep.csv", index=False)

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    output = df[["Food"]].copy()
    output["cluster"] = labels
    output["usda_group"] = df["Food"].apply(assign_usda_group)
    output.to_csv(OUTPUT_DIR / "cluster_assignments.csv", index=False)

    usda_compare = (
        output.groupby(["cluster", "usda_group"])
        .size()
        .reset_index(name="count")
        .sort_values(["cluster", "count"], ascending=[True, False])
    )
    usda_compare.to_csv(OUTPUT_DIR / "cluster_usda_comparison.csv", index=False)

    summary = summarize_clusters(df, labels)
    summary.to_csv(OUTPUT_DIR / "cluster_summary.csv", index=False)

    agg = AgglomerativeClustering(n_clusters=best_k)
    agg_labels = agg.fit_predict(embeddings)
    agg_output = df[["Food"]].copy()
    agg_output["cluster"] = agg_labels
    agg_output.to_csv(OUTPUT_DIR / "agglomerative_assignments.csv", index=False)

    agg_summary = summarize_clusters(df, agg_labels)
    agg_summary.to_csv(OUTPUT_DIR / "agglomerative_summary.csv", index=False)

    pca = PCA(n_components=2, random_state=42)
    pca_features = pca.fit_transform(embeddings)
    pca_df = pd.DataFrame(
        {
            "pc1": pca_features[:, 0],
            "pc2": pca_features[:, 1],
            "cluster": labels,
        }
    )
    pca_df.to_csv(OUTPUT_DIR / "cluster_pca.csv", index=False)

    best_k_row = sweep_df.loc[sweep_df["k"] == best_k, "silhouette"].iloc[0]
    top_k = sweep_df.sort_values("silhouette", ascending=False).head(3)
    macro_corr = compare_macro_patterns(summary, agg_summary)
    notes = [
        f"best_k={best_k} silhouette={best_k_row:.4f}",
        "top_k_by_silhouette=" + ", ".join(
            f"k={row.k} ({row.silhouette:.4f})" for row in top_k.itertuples(index=False)
        ),
        f"macro_pattern_corr_kmeans_vs_agglomerative={macro_corr:.4f}",
        "note=Both KMeans and Agglomerative produce similar macro-patterns when the correlation is high.",
        "interpretation=Use Nutrition Density in cluster_summary.csv for interpreting clusters.",
    ]
    (OUTPUT_DIR / "cluster_notes.txt").write_text("\\n".join(notes))

    print(f"Cluster outputs saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
