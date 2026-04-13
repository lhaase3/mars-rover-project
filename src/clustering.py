"""PCA and clustering helpers for terrain analysis."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.terrain import feature_columns


FEATURES = feature_columns()


def add_pca_components(df: pd.DataFrame, n_components: int = 2) -> tuple[pd.DataFrame, list[float]]:
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])

    pca = PCA(n_components=n_components, random_state=42)
    pcs = pca.fit_transform(X)

    out = df.copy()
    for idx in range(n_components):
        out[f"pc{idx + 1}"] = pcs[:, idx]
    return out, pca.explained_variance_ratio_.tolist()


def cluster_terrain(df: pd.DataFrame, n_clusters: int = 4, random_state: int = 42) -> tuple[pd.DataFrame, dict[str, float]]:
    X = StandardScaler().fit_transform(df[FEATURES])

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    gmm = GaussianMixture(n_components=n_clusters, random_state=random_state)

    out = df.copy()
    out["cluster_kmeans"] = kmeans.fit_predict(X)
    out["cluster_gmm"] = gmm.fit_predict(X)

    metrics = {
        "kmeans_silhouette": float(silhouette_score(X, out["cluster_kmeans"])),
        "kmeans_davies_bouldin": float(davies_bouldin_score(X, out["cluster_kmeans"])),
        "gmm_silhouette": float(silhouette_score(X, out["cluster_gmm"])),
        "gmm_davies_bouldin": float(davies_bouldin_score(X, out["cluster_gmm"])),
    }
    return out, metrics
