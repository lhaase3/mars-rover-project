"""Graph construction and route search for rover navigation."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def build_navigation_graph(df: pd.DataFrame, max_neighbor_distance: float = 2.0) -> nx.Graph:
    graph = nx.Graph()
    points = df[["x", "y", "traversal_cost"]].reset_index(drop=True)

    for i, row in points.iterrows():
        graph.add_node(i, x=float(row.x), y=float(row.y), cost=float(row.traversal_cost))

    coords = points[["x", "y"]].to_numpy()
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist <= max_neighbor_distance:
                weight = float(dist + 0.1 * (points.iloc[i].traversal_cost + points.iloc[j].traversal_cost))
                graph.add_edge(i, j, weight=weight)
    return graph


def safest_path(graph: nx.Graph, start: int, end: int) -> tuple[list[int], float] | tuple[None, None]:
    if not nx.has_path(graph, start, end):
        return None, None
    path = nx.shortest_path(graph, source=start, target=end, weight="weight")
    cost = float(nx.shortest_path_length(graph, source=start, target=end, weight="weight"))
    return path, cost
