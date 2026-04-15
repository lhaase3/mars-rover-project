from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.clustering import cluster_terrain
from src.graph import add_cluster_aware_weights, build_navigation_graph, safest_path
from src.navigation.mission import select_science_mission


def main() -> None:
    root = ROOT
    data_csv = root / "data" / "processed" / "terrain_features.csv"
    out_dir = root / "results" / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)

    if data_csv.exists():
        df = pd.read_csv(data_csv)
    else:
        raise FileNotFoundError(f"Expected dataset at {data_csv}")

    # Build grayscale heightmap: black = low elevation, white = high elevation.
    n_rows = int(df["y"].max()) + 1
    n_cols = int(df["x"].max()) + 1
    elev = df.pivot(index="y", columns="x", values="elevation").values
    elev_norm = (elev - elev.min()) / max(elev.max() - elev.min(), 1e-12)

    heightmap_path = out_dir / "terrain_heightmap_grayscale.png"
    plt.imsave(heightmap_path, elev_norm, cmap="gray", vmin=0.0, vmax=1.0)

    # Recreate navigation state and export ordered cluster-aware path (x, y, z).
    clustered, _ = cluster_terrain(df, n_clusters=4, random_state=42)
    mission = select_science_mission(
        clustered,
        random_state=42,
        min_start_goal_distance=45.0,
    )

    graph = build_navigation_graph(clustered)
    add_cluster_aware_weights(graph, clustered, cluster_col="cluster_kmeans")

    baseline_nodes, _ = safest_path(
        graph,
        mission.start_index,
        mission.goal_index,
        weight="base_weight",
    )

    path_nodes, _ = safest_path(
        graph,
        mission.start_index,
        mission.goal_index,
        weight="cluster_weight",
    )
    if path_nodes is None:
        raise RuntimeError("No route found for cluster-aware path.")

    if baseline_nodes is None:
        raise RuntimeError("No route found for baseline path.")

    points = clustered.reset_index(drop=True).loc[path_nodes, ["x", "y", "elevation"]].copy()
    points = points.rename(columns={"elevation": "z"})
    points["x"] = points["x"].astype(int)
    points["y"] = points["y"].astype(int)

    baseline_xy = (
        clustered.reset_index(drop=True)
        .loc[baseline_nodes, ["x", "y"]]
        .astype(int)
        .reset_index(drop=True)
    )
    cluster_xy = points[["x", "y"]].reset_index(drop=True)

    # Guardrail: ensure exported file is not accidentally the baseline route.
    if cluster_xy.equals(baseline_xy):
        raise RuntimeError("Cluster-aware path unexpectedly matches baseline path; export aborted.")

    path_csv = out_dir / "rover_path_cluster_aware_xyz.csv"
    points.to_csv(path_csv, index=False)

    # Backward-compatible filename used by earlier notebook/report references.
    legacy_path_csv = out_dir / "rover_path_xyz.csv"
    points.to_csv(legacy_path_csv, index=False)

    print(f"Saved heightmap: {heightmap_path}")
    print(f"Saved rover path CSV (cluster-aware): {path_csv}")
    print(f"Saved rover path CSV (legacy alias): {legacy_path_csv}")
    print(f"Path rows: {len(points)}")
    print("Columns:", list(points.columns))


if __name__ == "__main__":
    main()
