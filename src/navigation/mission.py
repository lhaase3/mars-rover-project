"""Mission planning helpers for rover navigation experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class MissionPlan:
    start_index: int
    goal_index: int
    start_x: int
    start_y: int
    goal_x: int
    goal_y: int
    goal_region_size: int
    target_label: str


def _distance_to_goal(df: pd.DataFrame, goal_x: int, goal_y: int) -> pd.Series:
    return np.sqrt((df["x"] - goal_x) ** 2 + (df["y"] - goal_y) ** 2)


def select_science_mission(
    df: pd.DataFrame,
    random_state: int = 42,
    min_start_goal_distance: float = 40.0,
) -> MissionPlan:
    """Select a realistic start site and a science target inside the primary crater."""
    working = df.reset_index(drop=True).copy()
    rng = np.random.default_rng(random_state)

    goal_candidates = working[working["is_goal_region"]].copy()
    if goal_candidates.empty:
        goal_candidates = working.nlargest(100, "science_score").copy()

    goal_candidates["goal_priority"] = (
        0.75 * goal_candidates["science_score"]
        - 0.25 * (goal_candidates["traversal_cost"] / goal_candidates["traversal_cost"].max())
    )
    goal_row = goal_candidates.sort_values("goal_priority", ascending=False).iloc[0]
    goal_index = int(goal_row.name)
    goal_x = int(goal_row.x)
    goal_y = int(goal_row.y)

    start_candidates = working[
        (working["traversal_cost"] <= working["traversal_cost"].quantile(0.35))
        & (working["slope"] <= working["slope"].quantile(0.45))
        & (~working["is_goal_region"])
    ].copy()
    start_candidates["distance_to_goal"] = _distance_to_goal(start_candidates, goal_x, goal_y)
    far_candidates = start_candidates[start_candidates["distance_to_goal"] >= min_start_goal_distance].copy()
    if far_candidates.empty:
        far_candidates = start_candidates.nlargest(300, "distance_to_goal").copy()

    sampled_start = far_candidates.sample(n=1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
    start_index = int(sampled_start.name)

    return MissionPlan(
        start_index=start_index,
        goal_index=goal_index,
        start_x=int(sampled_start.x),
        start_y=int(sampled_start.y),
        goal_x=goal_x,
        goal_y=goal_y,
        goal_region_size=int(working["is_goal_region"].sum()),
        target_label="Primary crater biosignature sampling region",
    )


def annotate_mission_columns(df: pd.DataFrame, mission: MissionPlan) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    out["is_start"] = False
    out["is_goal"] = False
    out.loc[mission.start_index, "is_start"] = True
    out.loc[mission.goal_index, "is_goal"] = True
    return out


def mission_to_dict(mission: MissionPlan) -> dict[str, int | float | str]:
    return asdict(mission)
