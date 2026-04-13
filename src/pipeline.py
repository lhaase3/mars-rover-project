"""Baseline Mars rover terrain analysis pipeline.

This script is intentionally lightweight so you can run it immediately,
then replace synthetic data with real extracted terrain features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
INPUT_CSV = PROCESSED_DIR / "terrain_features.csv"
OUTPUT_CSV = PROCESSED_DIR / "terrain_clustered.csv"


@dataclass
class Config:
    random_state: int = 42
    n_samples: int = 600
    n_clusters: int = 4
    gmm_components: int = 4


def load_or_generate_data(cfg: Config) -> pd.DataFrame:
    if INPUT_CSV.exists():
        return pd.read_csv(INPUT_CSV)

    rng = np.random.default_rng(cfg.random_state)
    df = pd.DataFrame(
        {
            "elevation": rng.normal(0.0, 1.2, cfg.n_samples),
            "slope": np.abs(rng.normal(8.0, 4.0, cfg.n_samples)),
            "roughness": np.abs(rng.normal(0.55, 0.25, cfg.n_samples)),
            "texture_contrast": np.abs(rng.normal(0.65, 0.30, cfg.n_samples)),
            "x": rng.integers(0, 30, cfg.n_samples),
            "y": rng.integers(0, 30, cfg.n_samples),
        }
    )

    # A simple proxy for traversal cost you can later replace with domain logic.
    df["traversal_cost"] = (
        0.45 * df["slope"]
        + 0.35 * df["roughness"] * 10
        + 0.20 * df["texture_contrast"] * 10
    )
    return df


def run_pca(df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = ["elevation", "slope", "roughness", "texture_contrast"]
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
    feature_cols = ["elevation", "slope", "roughness", "texture_contrast"]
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


def build_navigation_graph(df: pd.DataFrame) -> nx.Graph:
    # Build a sparse graph where each terrain point connects to nearby points.
    graph = nx.Graph()
    points = df[["x", "y", "traversal_cost"]].reset_index(drop=True)

    for i, row in points.iterrows():
        graph.add_node(i, x=float(row.x), y=float(row.y), cost=float(row.traversal_cost))

    coords = points[["x", "y"]].to_numpy()
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist <= 2.0:
                edge_weight = float(dist + 0.1 * (points.iloc[i].traversal_cost + points.iloc[j].traversal_cost))
                graph.add_edge(i, j, weight=edge_weight)

    return graph


def demo_path(graph: nx.Graph) -> None:
    if graph.number_of_nodes() < 2 or graph.number_of_edges() == 0:
        print("Graph too sparse for path demo.")
        return

    start = 0
    end = graph.number_of_nodes() - 1
    if nx.has_path(graph, start, end):
        path = nx.shortest_path(graph, source=start, target=end, weight="weight")
        cost = nx.shortest_path_length(graph, source=start, target=end, weight="weight")
        print(f"Demo path length={len(path)} nodes, weighted_cost={cost:.2f}")
    else:
        print("No path found between demo start/end nodes.")


def main() -> None:
    cfg = Config()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_or_generate_data(cfg)
    df = run_pca(df)
    df = run_clustering(df, cfg)

    graph = build_navigation_graph(df)
    demo_path(graph)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved clustered terrain table to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
