"""Terrain feature utilities for Mars rover analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_terrain(n_samples: int = 600, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic terrain table for early experimentation."""
    rng = np.random.default_rng(random_state)
    df = pd.DataFrame(
        {
            "elevation": rng.normal(0.0, 1.2, n_samples),
            "slope": np.abs(rng.normal(8.0, 4.0, n_samples)),
            "roughness": np.abs(rng.normal(0.55, 0.25, n_samples)),
            "texture_contrast": np.abs(rng.normal(0.65, 0.30, n_samples)),
            "x": rng.integers(0, 30, n_samples),
            "y": rng.integers(0, 30, n_samples),
        }
    )
    df["traversal_cost"] = (
        0.45 * df["slope"]
        + 0.35 * df["roughness"] * 10
        + 0.20 * df["texture_contrast"] * 10
    )
    return df


def feature_columns() -> list[str]:
    return ["elevation", "slope", "roughness", "texture_contrast"]
