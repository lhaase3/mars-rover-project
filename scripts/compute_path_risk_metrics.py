from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.clustering import cluster_terrain
from src.graph import add_cluster_aware_weights, build_navigation_graph, safest_path
from src.navigation.mission import select_science_mission


def percentile_rank(values: pd.Series, x: float) -> float:
    # Percentile rank in [0, 100], where lower is safer for traversal_cost.
    return float((values <= x).mean() * 100.0)


def per_step_failure_proxy(costs: np.ndarray, q50: float, q95: float) -> np.ndarray:
    """Return a bounded per-step failure proxy probability.

    This is not a physical failure model. It is a monotonic risk proxy that
    rises nonlinearly for high traversal costs.
    """
    denom = max(q95 - q50, 1e-9)
    normalized = np.clip((costs - q50) / denom, 0.0, 1.0)
    # 0.1% to 3.0% per-step proxy range; convex to penalize high-risk cells.
    return 0.001 + 0.029 * (normalized ** 2)


def summarize_path_risk(
    df: pd.DataFrame,
    path_nodes: list[int],
    path_cost: float,
    danger_q: float,
    severe_q: float,
    q50: float,
    q95: float,
) -> dict[str, float]:
    path_df = df.reset_index(drop=True).loc[path_nodes]
    costs = path_df["traversal_cost"].to_numpy(dtype=float)

    p_fail = per_step_failure_proxy(costs, q50=q50, q95=q95)
    mission_failure_proxy = 1.0 - float(np.prod(1.0 - p_fail))
    per_step_failure_mean = float(p_fail.mean())

    return {
        "path_nodes": float(len(path_nodes)),
        "path_cost_total": float(path_cost),
        "mean_traversal_cost": float(costs.mean()),
        "p90_traversal_cost": float(np.quantile(costs, 0.90)),
        "max_traversal_cost": float(costs.max()),
        "danger_cell_pct": float((costs >= danger_q).mean() * 100.0),
        "severe_cell_pct": float((costs >= severe_q).mean() * 100.0),
        "per_step_failure_proxy_pct": float(per_step_failure_mean * 100.0),
        "mission_failure_proxy_pct": float(mission_failure_proxy * 100.0),
        "mean_cost_percentile": float(percentile_rank(df["traversal_cost"], float(costs.mean()))),
    }


def path_cost_under_weight(graph, path_nodes: list[int], weight_key: str) -> float:
    total = 0.0
    for i in range(len(path_nodes) - 1):
        u = path_nodes[i]
        v = path_nodes[i + 1]
        total += float(graph[u][v][weight_key])
    return float(total)


def straight_line_path_nodes(df: pd.DataFrame, x0: int, y0: int, x1: int, y1: int) -> list[int]:
    """Generate a direct-shot rasterized path from start to goal and map to node indices."""
    points = df.reset_index(drop=True)
    coord_to_index = {
        (int(row.x), int(row.y)): int(i) for i, row in points.iterrows()
    }

    n_steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.rint(np.linspace(x0, x1, n_steps)).astype(int)
    ys = np.rint(np.linspace(y0, y1, n_steps)).astype(int)

    nodes: list[int] = []
    last = None
    for x, y in zip(xs, ys):
        idx = coord_to_index.get((int(x), int(y)))
        if idx is None:
            continue
        if last != idx:
            nodes.append(idx)
            last = idx

    if not nodes:
        raise RuntimeError("Could not rasterize a direct-shot path on the grid.")
    return nodes


def build_danger_snippet(
    full_df: pd.DataFrame,
    path_df: pd.DataFrame,
    label: str,
    danger_q: float,
) -> str:
    slope_q85 = float(full_df["slope"].quantile(0.85))
    rough_q85 = float(full_df["roughness"].quantile(0.85))
    dust_q85 = float(full_df["dust_index"].quantile(0.85))

    slope_exposure = float((path_df["slope"] >= slope_q85).mean() * 100.0)
    rough_exposure = float((path_df["roughness"] >= rough_q85).mean() * 100.0)
    dust_exposure = float((path_df["dust_index"] >= dust_q85).mean() * 100.0)
    danger_exposure = float((path_df["traversal_cost"] >= danger_q).mean() * 100.0)

    return (
        f"{label} path encounters steep slopes in {slope_exposure:.1f}% of steps, "
        f"dust-heavy terrain in {dust_exposure:.1f}% of steps, and rough/rocky terrain in "
        f"{rough_exposure:.1f}% of steps; overall hazardous-cell exposure is {danger_exposure:.1f}%."
    )


def main() -> None:
    data_csv = ROOT / "data" / "processed" / "terrain_features.csv"
    if not data_csv.exists():
        raise FileNotFoundError(f"Missing dataset: {data_csv}")

    df = pd.read_csv(data_csv)
    clustered, _ = cluster_terrain(df, n_clusters=4, random_state=42)

    mission = select_science_mission(
        clustered,
        random_state=42,
        min_start_goal_distance=45.0,
    )

    graph = build_navigation_graph(clustered)
    add_cluster_aware_weights(graph, clustered, cluster_col="cluster_kmeans")

    baseline_nodes, baseline_cost = safest_path(
        graph,
        mission.start_index,
        mission.goal_index,
        weight="base_weight",
    )
    cluster_nodes, cluster_cost = safest_path(
        graph,
        mission.start_index,
        mission.goal_index,
        weight="cluster_weight",
    )

    if baseline_nodes is None or baseline_cost is None:
        raise RuntimeError("Could not compute baseline path.")
    if cluster_nodes is None or cluster_cost is None:
        raise RuntimeError("Could not compute cluster-aware path.")

    traversal = clustered["traversal_cost"]
    danger_q = float(traversal.quantile(0.85))
    severe_q = float(traversal.quantile(0.95))
    q50 = float(traversal.quantile(0.50))
    q95 = float(traversal.quantile(0.95))

    baseline_metrics = summarize_path_risk(
        clustered,
        baseline_nodes,
        baseline_cost,
        danger_q=danger_q,
        severe_q=severe_q,
        q50=q50,
        q95=q95,
    )
    cluster_metrics = summarize_path_risk(
        clustered,
        cluster_nodes,
        cluster_cost,
        danger_q=danger_q,
        severe_q=severe_q,
        q50=q50,
        q95=q95,
    )

    # Naive reference: direct-shot rasterized line from start to goal.
    naive_nodes = straight_line_path_nodes(
        clustered,
        mission.start_x,
        mission.start_y,
        mission.goal_x,
        mission.goal_y,
    )
    # Evaluate direct-shot line under baseline objective to quantify practical cost.
    naive_under_base = path_cost_under_weight(graph, naive_nodes, "base_weight")
    naive_metrics = summarize_path_risk(
        clustered,
        naive_nodes,
        naive_under_base,
        danger_q=danger_q,
        severe_q=severe_q,
        q50=q50,
        q95=q95,
    )

    points = clustered.reset_index(drop=True)
    baseline_path_df = points.loc[baseline_nodes].copy()
    cluster_path_df = points.loc[cluster_nodes].copy()

    baseline_danger_snippet = build_danger_snippet(
        clustered,
        baseline_path_df,
        label="Baseline",
        danger_q=danger_q,
    )
    cluster_danger_snippet = build_danger_snippet(
        clustered,
        cluster_path_df,
        label="Cluster-aware",
        danger_q=danger_q,
    )

    # Cross-evaluate both routes under both objectives.
    baseline_under_base = path_cost_under_weight(graph, baseline_nodes, "base_weight")
    cluster_under_base = path_cost_under_weight(graph, cluster_nodes, "base_weight")
    baseline_under_cluster = path_cost_under_weight(graph, baseline_nodes, "cluster_weight")
    cluster_under_cluster = path_cost_under_weight(graph, cluster_nodes, "cluster_weight")

    baseline_metrics["cost_under_base_weight"] = baseline_under_base
    cluster_metrics["cost_under_base_weight"] = cluster_under_base
    baseline_metrics["cost_under_cluster_weight"] = baseline_under_cluster
    cluster_metrics["cost_under_cluster_weight"] = cluster_under_cluster

    naive_metrics["cost_under_base_weight"] = naive_under_base
    naive_metrics["cost_under_cluster_weight"] = path_cost_under_weight(graph, naive_nodes, "cluster_weight")

    # Save route-family comparison for report figures/tables.
    route_family_df = pd.DataFrame(
        [
            {"route": "naive_direct", **naive_metrics},
            {"route": "baseline", **baseline_metrics},
            {"route": "cluster_aware", **cluster_metrics},
        ]
    )

    rows = []
    for key in baseline_metrics.keys():
        b = baseline_metrics[key]
        c = cluster_metrics[key]
        if abs(b) < 1e-9:
            delta_pct = np.nan
        else:
            delta_pct = (c - b) / b * 100.0
        rows.append(
            {
                "metric": key,
                "baseline": b,
                "cluster_aware": c,
                "delta_cluster_vs_baseline_pct": float(delta_pct) if np.isfinite(delta_pct) else np.nan,
            }
        )

    out_dir = ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    detailed_df = pd.DataFrame(rows)
    detailed_csv = out_dir / "path_risk_comparison.csv"
    detailed_df.to_csv(detailed_csv, index=False)

    route_family_csv = out_dir / "path_risk_route_family.csv"
    route_family_df.to_csv(route_family_csv, index=False)

    summary = {
        "danger_threshold_q85": danger_q,
        "severe_threshold_q95": severe_q,
        "baseline_per_step_failure_proxy_pct": baseline_metrics["per_step_failure_proxy_pct"],
        "cluster_per_step_failure_proxy_pct": cluster_metrics["per_step_failure_proxy_pct"],
        "relative_per_step_failure_proxy_reduction_pct": (
            (baseline_metrics["per_step_failure_proxy_pct"] - cluster_metrics["per_step_failure_proxy_pct"])
            / max(baseline_metrics["per_step_failure_proxy_pct"], 1e-9)
            * 100.0
        ),
        "baseline_mission_failure_proxy_pct": baseline_metrics["mission_failure_proxy_pct"],
        "cluster_mission_failure_proxy_pct": cluster_metrics["mission_failure_proxy_pct"],
        "relative_failure_proxy_reduction_pct": (
            (baseline_metrics["mission_failure_proxy_pct"] - cluster_metrics["mission_failure_proxy_pct"])
            / max(baseline_metrics["mission_failure_proxy_pct"], 1e-9)
            * 100.0
        ),
        "baseline_danger_cell_pct": baseline_metrics["danger_cell_pct"],
        "cluster_danger_cell_pct": cluster_metrics["danger_cell_pct"],
        "relative_danger_cell_reduction_pct": (
            (baseline_metrics["danger_cell_pct"] - cluster_metrics["danger_cell_pct"])
            / max(baseline_metrics["danger_cell_pct"], 1e-9)
            * 100.0
        ),
        "baseline_cost_under_cluster_weight": baseline_under_cluster,
        "cluster_cost_under_cluster_weight": cluster_under_cluster,
        "risk_adjusted_cost_improvement_pct": (
            (baseline_under_cluster - cluster_under_cluster)
            / max(baseline_under_cluster, 1e-9)
            * 100.0
        ),
        "naive_direct_danger_cell_pct": naive_metrics["danger_cell_pct"],
        "naive_direct_mean_traversal_cost": naive_metrics["mean_traversal_cost"],
        "naive_to_cluster_danger_reduction_pct": (
            (naive_metrics["danger_cell_pct"] - cluster_metrics["danger_cell_pct"])
            / max(naive_metrics["danger_cell_pct"], 1e-9)
            * 100.0
        ),
        "naive_to_cluster_mean_traversal_reduction_pct": (
            (naive_metrics["mean_traversal_cost"] - cluster_metrics["mean_traversal_cost"])
            / max(naive_metrics["mean_traversal_cost"], 1e-9)
            * 100.0
        ),
        "baseline_danger_snippet": baseline_danger_snippet,
        "cluster_danger_snippet": cluster_danger_snippet,
        "danger_comparison_snippet": (
            f"Cluster-aware routing reduces hazardous-cell exposure from "
            f"{baseline_metrics['danger_cell_pct']:.1f}% to {cluster_metrics['danger_cell_pct']:.1f}% "
            f"while improving risk-adjusted path cost by "
            f"{((baseline_under_cluster - cluster_under_cluster) / max(baseline_under_cluster, 1e-9) * 100.0):.2f}%."
        ),
        "naive_comparison_snippet": (
            f"Compared to a direct-shot route, cluster-aware routing reduces hazardous-cell exposure "
            f"from {naive_metrics['danger_cell_pct']:.1f}% to {cluster_metrics['danger_cell_pct']:.1f}% and lowers "
            f"mean traversal cost from {naive_metrics['mean_traversal_cost']:.2f} to "
            f"{cluster_metrics['mean_traversal_cost']:.2f}."
        ),
    }

    summary_df = pd.DataFrame([summary])
    summary_csv = out_dir / "path_risk_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("Saved detailed metrics:", detailed_csv)
    print("Saved summary metrics:", summary_csv)
    print("Saved route-family metrics:", route_family_csv)
    print("\nKey safety comparison:")
    print(
        f"  Danger-cell exposure: {baseline_metrics['danger_cell_pct']:.1f}% -> "
        f"{cluster_metrics['danger_cell_pct']:.1f}%"
    )
    print(
        f"  Per-step failure proxy: {baseline_metrics['per_step_failure_proxy_pct']:.3f}% -> "
        f"{cluster_metrics['per_step_failure_proxy_pct']:.3f}%"
    )
    print(
        f"  Mission-failure proxy: {baseline_metrics['mission_failure_proxy_pct']:.2f}% -> "
        f"{cluster_metrics['mission_failure_proxy_pct']:.2f}%"
    )
    print(
        f"  Risk-adjusted path cost (cluster weight): {baseline_under_cluster:.2f} -> "
        f"{cluster_under_cluster:.2f}"
    )
    print(
        f"  Naive direct-shot hazard exposure: {naive_metrics['danger_cell_pct']:.1f}% -> "
        f"{cluster_metrics['danger_cell_pct']:.1f}% (cluster-aware)"
    )
    print("\nNarrative snippets:")
    print("  ", baseline_danger_snippet)
    print("  ", cluster_danger_snippet)


if __name__ == "__main__":
    main()
