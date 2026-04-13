"""Terrain feature utilities for Mars rover analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


@dataclass
class TerrainGridConfig:
    """Configuration for generating a Mars-like terrain grid.

    A 100x100 grid (10,000 cells) gives enough spatial diversity for stable
    PCA/clustering experiments while still remaining practical on a laptop.
    """

    n_rows: int = 100
    n_cols: int = 100
    random_state: int = 42
    crater_count: int = 40


@dataclass
class CraterMetadata:
    primary_center_x: float
    primary_center_y: float
    primary_radius: float


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr_min = float(arr.min())
    arr_max = float(arr.max())
    denom = max(arr_max - arr_min, 1e-12)
    return (arr - arr_min) / denom


def _fractal_noise(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    # Blend multiple smooth noise scales to mimic broad terrain plus local detail.
    large = gaussian_filter(rng.normal(0, 1, size=shape), sigma=8.0)
    medium = gaussian_filter(rng.normal(0, 1, size=shape), sigma=3.0)
    fine = gaussian_filter(rng.normal(0, 1, size=shape), sigma=1.2)
    return 0.60 * large + 0.30 * medium + 0.10 * fine


def _add_craters(
    elevation: np.ndarray,
    rng: np.random.Generator,
    crater_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, CraterMetadata]:
    rows, cols = elevation.shape
    yy, xx = np.indices((rows, cols))
    out = elevation.copy()
    crater_basin = np.zeros_like(elevation, dtype=float)
    crater_rim = np.zeros_like(elevation, dtype=float)
    primary_basin = np.zeros_like(elevation, dtype=float)
    primary_score = -1.0
    primary_meta = CraterMetadata(0.0, 0.0, 1.0)

    for _ in range(crater_count):
        cx = rng.uniform(0, cols - 1)
        cy = rng.uniform(0, rows - 1)
        radius = rng.uniform(2.5, min(rows, cols) / 8)
        depth = rng.uniform(0.15, 0.45)

        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        bowl = np.exp(-((r / radius) ** 2))
        rim = np.exp(-((r / (radius * 1.3)) ** 2)) - bowl
        out -= depth * bowl
        out += 0.20 * depth * rim

        crater_basin += depth * bowl
        crater_rim += depth * np.maximum(rim, 0)

        crater_score = radius * depth
        if crater_score > primary_score:
            primary_score = crater_score
            primary_basin = bowl.copy()
            primary_meta = CraterMetadata(
                primary_center_x=float(cx),
                primary_center_y=float(cy),
                primary_radius=float(radius),
            )

    return out, crater_basin, crater_rim, primary_basin, primary_meta


def generate_mars_like_terrain_grid(cfg: TerrainGridConfig | None = None) -> pd.DataFrame:
    """Generate a Mars-like terrain grid ready for PCA and clustering."""
    cfg = cfg or TerrainGridConfig()
    rng = np.random.default_rng(cfg.random_state)

    shape = (cfg.n_rows, cfg.n_cols)
    elevation_field = _fractal_noise(shape, rng)
    elevation_field, crater_basin, crater_rim, primary_basin, primary_meta = _add_craters(
        elevation_field,
        rng,
        crater_count=cfg.crater_count,
    )

    # Add long-wavelength ridge/trough structure to emulate regional topography.
    yy, xx = np.indices(shape)
    ridge = 0.20 * np.sin(xx / 9.5) + 0.15 * np.cos(yy / 11.0)
    elevation_field = elevation_field + ridge

    elevation_norm = _normalize(elevation_field)
    elevation = -3500 + 7000 * elevation_norm

    gy, gx = np.gradient(elevation)
    grad_mag = np.sqrt(gx**2 + gy**2)

    # Adaptive scaling: keeps slope distribution meaningful across map sizes/seeds.
    # Using a robust percentile avoids extreme-gradient domination.
    grad_scale = np.quantile(grad_mag, 0.95)
    grad_scale = max(float(grad_scale), 1e-6)

    # 2.5x widens the usable slope range so values do not collapse at 35 degrees.
    slope_rad = np.arctan(grad_mag / (2.5 * grad_scale))
    slope = np.degrees(slope_rad)
    slope = np.clip(slope, 0, 35)

    local_mean = gaussian_filter(elevation, sigma=1.4)
    local_sq_mean = gaussian_filter(elevation**2, sigma=1.4)
    local_var = np.maximum(local_sq_mean - local_mean**2, 0)
    roughness = _normalize(np.sqrt(local_var))

    texture_contrast = np.clip(0.65 * roughness + 0.35 * _normalize(np.abs(gaussian_filter(gx, 1.2))), 0, 1)
    dust_index = np.clip(1.0 - _normalize(0.8 * slope + 0.2 * roughness) + rng.normal(0, 0.04, size=shape), 0, 1)
    thermal_inertia = np.clip(140 + 420 * (0.70 * roughness + 0.30 * (1.0 - dust_index)), 120, 600)
    crater_basin = _normalize(crater_basin)
    crater_rim = _normalize(crater_rim)
    primary_basin = _normalize(primary_basin)

    # Higher science interest inside the main crater basin, with preference for
    # relatively stable sampling terrain over extremely steep slopes.
    science_score = np.clip(
        0.70 * primary_basin
        + 0.15 * dust_index
        + 0.15 * (1.0 - _normalize(slope)),
        0,
        1,
    )
    is_goal_region = (primary_basin >= 0.55) & (science_score >= np.quantile(science_score, 0.80))

    # Traversal risk proxy: higher slope/roughness/texture increase cost, dust is mild penalty.
    traversal_cost = (
        0.45 * _normalize(slope)
        + 0.30 * roughness
        + 0.20 * texture_contrast
        + 0.05 * dust_index
    ) * 100

    yy_flat, xx_flat = np.indices(shape)
    df = pd.DataFrame(
        {
            "x": xx_flat.ravel(),
            "y": yy_flat.ravel(),
            "elevation": elevation.ravel(),
            "slope": slope.ravel(),
            "roughness": roughness.ravel(),
            "texture_contrast": texture_contrast.ravel(),
            "dust_index": dust_index.ravel(),
            "thermal_inertia": thermal_inertia.ravel(),
            "crater_basin": crater_basin.ravel(),
            "crater_rim": crater_rim.ravel(),
            "science_score": science_score.ravel(),
            "is_goal_region": is_goal_region.ravel(),
            "traversal_cost": traversal_cost.ravel(),
        }
    )

    df["primary_crater_center_x"] = primary_meta.primary_center_x
    df["primary_crater_center_y"] = primary_meta.primary_center_y
    df["primary_crater_radius"] = primary_meta.primary_radius
    return df


def generate_synthetic_terrain(n_samples: int = 600, random_state: int = 42) -> pd.DataFrame:
    """Backward-compatible wrapper that now samples from a 2D terrain grid."""
    side = max(int(np.sqrt(n_samples)), 20)
    cfg = TerrainGridConfig(n_rows=side, n_cols=side, random_state=random_state)
    return generate_mars_like_terrain_grid(cfg).sample(n=n_samples, random_state=random_state).reset_index(drop=True)


def feature_columns() -> list[str]:
    return [
        "elevation",
        "slope",
        "roughness",
        "texture_contrast",
        "dust_index",
        "thermal_inertia",
    ]


def save_terrain_dataset(df: pd.DataFrame, output_csv: str | Path) -> Path:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Mars-like terrain grid dataset.")
    parser.add_argument("--rows", type=int, default=100, help="Number of grid rows.")
    parser.add_argument("--cols", type=int, default=100, help="Number of grid columns.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/terrain_features.csv",
        help="Output CSV path.",
    )
    args = parser.parse_args()

    cfg = TerrainGridConfig(n_rows=args.rows, n_cols=args.cols, random_state=args.seed)
    df = generate_mars_like_terrain_grid(cfg)
    output_path = save_terrain_dataset(df, args.output)

    print(f"Generated terrain dataset with shape={df.shape}")
    print(f"Saved to: {output_path}")
    print("Feature columns:", feature_columns())


if __name__ == "__main__":
    main()
