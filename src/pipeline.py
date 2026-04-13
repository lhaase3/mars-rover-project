"""Baseline Mars rover terrain analysis pipeline.

This script is intentionally lightweight so you can run it immediately,
then replace synthetic data with real extracted terrain features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.graph import compare_route_strategies
from src.navigation.mission import annotate_mission_columns, mission_to_dict, select_science_mission
from src.terrain import TerrainGridConfig, feature_columns, generate_mars_like_terrain_grid


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
INPUT_CSV = PROCESSED_DIR / "terrain_features.csv"
OUTPUT_CSV = PROCESSED_DIR / "terrain_clustered.csv"


@dataclass
class Config:
    random_state: int = 42
    n_rows: int = 100
    n_cols: int = 100
    n_clusters: int = 4
    gmm_components: int = 4


def load_or_generate_data(cfg: Config) -> pd.DataFrame:
    if INPUT_CSV.exists():
        return pd.read_csv(INPUT_CSV)

    terrain_cfg = TerrainGridConfig(
        n_rows=cfg.n_rows,
        n_cols=cfg.n_cols,
        random_state=cfg.random_state,
    )
    return generate_mars_like_terrain_grid(terrain_cfg)


def run_pca(df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = feature_columns()
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    pca = PCA(n_components=2, random_state=42)
    pcs = pca.fit_transform(X)
    out = df.copy()
    out["pc1"] = pcs[:, 0]
    out["pc2"] = pcs[:, 1]

    explained = pca.explained_variance_ratio_
    print("PCA explained variance ratio:", explained)
    return out


def run_clustering(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    feature_cols = feature_columns()
    X = StandardScaler().fit_transform(df[feature_cols])

    kmeans = KMeans(n_clusters=cfg.n_clusters, random_state=cfg.random_state, n_init=20)
    gmm = GaussianMixture(n_components=cfg.gmm_components, random_state=cfg.random_state)

    out = df.copy()
    out["cluster_kmeans"] = kmeans.fit_predict(X)
    out["cluster_gmm"] = gmm.fit_predict(X)

    for model_name, labels in [
        ("kmeans", out["cluster_kmeans"]),
        ("gmm", out["cluster_gmm"]),
    ]:
        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        print(f"{model_name} silhouette={sil:.3f}, davies_bouldin={db:.3f}")

    return out


def main() -> None:
    cfg = Config()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_or_generate_data(cfg)
    df = run_pca(df)
    df = run_clustering(df, cfg)

    mission = select_science_mission(df, random_state=cfg.random_state, min_start_goal_distance=45.0)
    df = annotate_mission_columns(df, mission)
    route_comparison = compare_route_strategies(
        df,
        mission.start_index,
        mission.goal_index,
        cluster_col="cluster_kmeans",
    )

    print("Mission:", mission_to_dict(mission))
    print("Route comparison:", route_comparison)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved clustered terrain table to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
