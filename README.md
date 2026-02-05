# Food Nutrition Deep Learning Clustering Pipeline

## 1. Introduction

Personal nutrition is complicated to understand. Many commonly used metrics attempt to group foods together, such as the USDA MyPlate program [1]. However, this can complicate decisions by requiring sub-groups, such as vegetable types [2], that obscure actual nutrient requirements. Machine learning can help by disregarding traditional food categories and grouping foods using only macro- and micronutrients from the Food Nutrition Dataset on Kaggle [3].

## 2. Problem Statement

To have proper nutrition, a person must consume both micro- and macronutrients in the correct amounts. Many foods are unclear in their nutritional role. For example, nuts are often labeled as protein sources, but this is only true for certain legumes. The large number of nutrients (vitamins, minerals, fiber, fats, proteins, and carbohydrates) makes it difficult to place foods into consistent categories. Existing classifications rely on preexisting notions of grouping. This project aims to use an impartial deep learning approach to cluster foods based on nutrient values alone, helping to reveal groups with similar nutritional characteristics.

## 3. Challenges

- High dimensionality: The dataset includes over 30 nutrient metrics, which makes clustering more difficult.
- Mixed nutrient relevance: Some nutrients may be weakly informative and could add noise.
- Interpretability: Clusters must be explainable in terms of nutritional patterns.

To mitigate these challenges, we use an unsupervised neural network (autoencoder) to learn compact latent embeddings and then cluster in latent space. We also run a k sweep and silhouette analysis to choose a reasonable number of clusters.

## 4. Related Works

Armand and colleagues provide a systematic analysis of how AI and ML are used in nutrition science [4]. Most research focuses on smart and personalized nutrition, dietary assessment, food recognition and tracking, predictive modeling for disease, and disease diagnosis and monitoring. This project focuses on nutritional pattern discovery and clustering, which is less emphasized in existing work. This section will be expanded in a later literature review.

## 5. Data Description

- Source: Food Nutrition Dataset on Kaggle [3].
- Format: CSV files grouped across multiple files (FOOD-DATA-GROUP1.csv through FOOD-DATA-GROUP5.csv).
- Size: Approximately 2,300 to 2,500 rows depending on dataset version.
- Features: Macro- and micronutrient values such as calories, fats, carbs, proteins, vitamins, and minerals.
- Target/derived column: Nutrition Density is used for interpretation, not as a clustering input.

Data is downloaded via `kagglehub.dataset_download`, concatenated, cleaned, and standardized before modeling.

## 6. Deep Learning Methodology

Problem type: Unsupervised learning (autoencoder + clustering).

Steps:
1. Download the dataset and load the group CSV files.
2. Clean numeric columns and handle missing values.
3. Standardize nutrient features.
4. Train an autoencoder to learn latent embeddings.
5. Run KMeans in latent space to produce clusters.
6. Run Agglomerative Clustering as a robustness check.
7. Use silhouette score to select a reasonable k.

Tools: Python, pandas, scikit-learn, PyTorch, matplotlib, seaborn, kagglehub.

## 7. Expected Results

- Clear clusters that align with nutritional patterns (high protein, high sugar, high fiber, etc.).
- Reasonable silhouette scores indicating separable groups.
- Cluster summaries that use Nutrition Density to interpret each group.

## 8. References to Data Sources

[1] USDA MyPlate: https://www.myplate.gov/
[2] USDA Vegetable Subgroups: https://www.myplate.gov/eat-healthy/vegetables
[3] Kaggle Food Nutrition Dataset: https://www.kaggle.com/datasets/utsavdey1410/food-nutrition-dataset
[4] Armand et al., "Artificial Intelligence in Nutritional Science" (systematic analysis).

## 9. Justification for Using Existing Code

This project uses well-tested open-source libraries for data loading, preprocessing, modeling, and visualization. Reusing these components reduces risk, improves reproducibility, and allows the project to focus on dataset-specific logic and analysis rather than reimplementing standard algorithms.

## Pipeline Overview

- Download dataset with `kagglehub.dataset_download`.
- Load the CSV and clean numeric columns.
- Normalize features with `StandardScaler`.
- Train an autoencoder to learn latent embeddings.
- Run KMeans clustering in latent space (nutrient features only).
- Choose k using a silhouette sweep and report the best range.
- Validate robustness with Agglomerative Clustering in latent space.
- Generate analysis summaries and visualizations.

## Setup

### Install uv

Choose one method:

- `brew install uv`
- `pipx install uv`

### Create environment and install dependencies

```bash
uv python install 3.11
uv venv --python 3.11
source .venv/bin/activate
uv add kagglehub pandas "numpy<2" scikit-learn matplotlib seaborn torch
```

### PyTorch note (macOS Intel)

If `uv add torch` fails on macOS x86_64, install a CPU-only wheel with pip:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

This project pins `torch==2.0.1` and requires Python 3.11 on Intel Macs.

You can also sync directly from `pyproject.toml`:

```bash
uv sync
```

### Kaggle authentication

`kagglehub` may require Kaggle API credentials. If needed, set them via environment variables:

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_key"
```

### Dataset download snippet

```python
import kagglehub

# Download latest version
path = kagglehub.dataset_download("utsavdey1410/food-nutrition-dataset")

print("Path to dataset files:", path)
```

## Run clustering (nutritional pattern analysis)

```bash
python clustering.py
```

This writes clustering outputs to `outputs/`:

- `outputs/cluster_assignments.csv`
- `outputs/cluster_summary.csv`
- `outputs/cluster_pca.csv`
- `outputs/latent_embeddings.csv`
- `outputs/k_sweep.csv`
- `outputs/cluster_notes.txt`
- `outputs/agglomerative_assignments.csv`
- `outputs/agglomerative_summary.csv`
- `outputs/cluster_usda_comparison.csv`

## Run analysis outputs

```bash
python analysis.py
```

This writes summary files to `outputs/`:

- `outputs/analysis_summary.json`
- `outputs/summary_stats.csv`
- `outputs/correlations.csv`
- `outputs/top_correlations.csv`

## Generate visualizations

```bash
python visualize.py
```

This writes figures to `outputs/figures/`:

- `outputs/figures/nutrition_density_distribution.png`
- `outputs/figures/correlation_heatmap.png`
- `outputs/figures/top_correlations.png`
- `outputs/figures/cluster_pca.png` (generated if `cluster_pca.csv` exists)

## Notes

- The pipeline concatenates `FOOD-DATA-GROUP*.csv` files and skips description CSVs.
- If the dataset CSV name changes, the pipeline searches for non-description `.csv` files under the downloaded directory.
- `cluster_usda_comparison.csv` uses keyword rules to approximate USDA-style groups for comparison.
