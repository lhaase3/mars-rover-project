"""Graph construction and route search for rover navigation."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def build_navigation_graph(df: pd.DataFrame, max_neighbor_distance: float = 2.0) -> nx.Graph:
    graph = nx.Graph()
    points = df.reset_index(drop=True).copy()
    coord_to_index = {
        (int(row.x), int(row.y)): index for index, row in points.iterrows()
    }

    neighbor_offsets = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ]

    for i, row in points.iterrows():
        graph.add_node(i, **row.to_dict())

    for i, row in points.iterrows():
        x = int(row.x)
        y = int(row.y)
        for dx, dy in neighbor_offsets:
            nx_pos = x + dx
            ny_pos = y + dy
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > max_neighbor_distance:
                continue

            neighbor_index = coord_to_index.get((nx_pos, ny_pos))
            if neighbor_index is None or neighbor_index <= i:
                continue

            neighbor_cost = float(points.iloc[neighbor_index].traversal_cost)
            base_weight = float(dist + 0.1 * (float(row.traversal_cost) + neighbor_cost))
            graph.add_edge(i, neighbor_index, base_weight=base_weight, weight=base_weight)
    return graph


def safest_path(
    graph: nx.Graph,
    start: int,
    end: int,
    weight: str = "weight",
) -> tuple[list[int], float] | tuple[None, None]:
    if not nx.has_path(graph, start, end):
        return None, None
    path = nx.shortest_path(graph, source=start, target=end, weight=weight)
    cost = float(nx.shortest_path_length(graph, source=start, target=end, weight=weight))
    return path, cost


def derive_cluster_penalties(df: pd.DataFrame, cluster_col: str) -> dict[int, float]:
    summary = (
        df.groupby(cluster_col)[["traversal_cost", "slope", "roughness"]]
        .mean()
        .sort_index()
    )
    combined_risk = (
        summary["traversal_cost"]
        + 1.2 * summary["slope"]
        + 20.0 * summary["roughness"]
    )
    min_risk = float(combined_risk.min())
    max_risk = float(combined_risk.max())
    if max_risk - min_risk < 1e-12:
        normalized = pd.Series(1.0, index=combined_risk.index)
    else:
        normalized = 1.0 + (combined_risk - min_risk) / (max_risk - min_risk)
    return {int(cluster_id): float(penalty) for cluster_id, penalty in normalized.items()}


def add_cluster_aware_weights(
    graph: nx.Graph,
    df: pd.DataFrame,
    cluster_col: str = "cluster_kmeans",
) -> dict[int, float]:
    points = df.reset_index(drop=True)
    penalties = derive_cluster_penalties(points, cluster_col)

    for u, v, data in graph.edges(data=True):
        cluster_u = int(points.loc[u, cluster_col])
        cluster_v = int(points.loc[v, cluster_col])
        penalty = 0.5 * (penalties[cluster_u] + penalties[cluster_v])
        data["cluster_weight"] = float(data["base_weight"] * penalty)

    return penalties


def summarize_path(df: pd.DataFrame, path: list[int] | None, cost: float | None) -> dict[str, float | int | None]:
    if path is None or cost is None:
        return {
            "path_nodes": None,
            "path_cost": None,
            "mean_traversal_cost": None,
            "mean_science_score": None,
        }

    path_df = df.reset_index(drop=True).loc[path]
    return {
        "path_nodes": int(len(path)),
        "path_cost": float(cost),
        "mean_traversal_cost": float(path_df["traversal_cost"].mean()),
        "mean_science_score": float(path_df.get("science_score", pd.Series(np.zeros(len(path_df)))).mean()),
    }


def compare_route_strategies(
    df: pd.DataFrame,
    start: int,
    end: int,
    cluster_col: str = "cluster_kmeans",
) -> dict[str, dict[str, float | int | None]]:
    graph = build_navigation_graph(df)
    cluster_penalties = add_cluster_aware_weights(graph, df, cluster_col=cluster_col)

    base_path, base_cost = safest_path(graph, start, end, weight="base_weight")
    cluster_path, cluster_cost = safest_path(graph, start, end, weight="cluster_weight")

    base_summary = summarize_path(df, base_path, base_cost)
    cluster_summary = summarize_path(df, cluster_path, cluster_cost)
    return {
        "baseline": base_summary,
        "cluster_aware": cluster_summary,
        "cluster_penalties": cluster_penalties,
    }
