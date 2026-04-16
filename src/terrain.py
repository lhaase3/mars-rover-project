"""Terrain feature utilities for Mars rover analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label, laplace, zoom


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


def _resample_grid(arr: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    if arr.shape == out_shape:
        return arr
    y_scale = out_shape[0] / arr.shape[0]
    x_scale = out_shape[1] / arr.shape[1]
    return zoom(arr, zoom=(y_scale, x_scale), order=1)


def _load_dem_raster(dem_tif: str | Path, out_shape: tuple[int, int] | None = None) -> np.ndarray:
    dem_path = Path(dem_tif)
    if not dem_path.exists():
        raise FileNotFoundError(f"DEM not found: {dem_path}")

    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "Reading GeoTIFF DEMs requires rasterio. Install with: pip install rasterio"
        ) from exc

    with rasterio.open(dem_path) as src:
        if out_shape is None:
            dem = src.read(1, masked=True).astype(np.float64)
        else:
            dem = src.read(
                1,
                out_shape=out_shape,
                masked=True,
                resampling=rasterio.enums.Resampling.bilinear,
            ).astype(np.float64)

    dem_arr = np.ma.filled(dem, np.nan)
    if not np.isfinite(dem_arr).any():
        raise RuntimeError("DEM contains no valid numeric elevation values.")

    fill_value = float(np.nanmedian(dem_arr))
    dem_arr = np.where(np.isfinite(dem_arr), dem_arr, fill_value)
    return dem_arr


def _extract_primary_basin(crater_basin: np.ndarray) -> tuple[np.ndarray, CraterMetadata]:
    threshold = float(np.quantile(crater_basin, 0.95))
    mask = crater_basin >= threshold
    if not mask.any():
        threshold = float(np.quantile(crater_basin, 0.90))
        mask = crater_basin >= threshold

    labels, n_labels = label(mask)
    if n_labels == 0:
        # Fallback to center-weighted basin estimate.
        yy, xx = np.indices(crater_basin.shape)
        cy = float(np.average(yy, weights=crater_basin + 1e-9))
        cx = float(np.average(xx, weights=crater_basin + 1e-9))
        radius = float(max(min(crater_basin.shape) * 0.06, 1.0))
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        primary = np.exp(-((r / max(radius, 1e-6)) ** 2))
        return _normalize(primary), CraterMetadata(cx, cy, radius)

    best_id = 1
    best_size = int((labels == 1).sum())
    for idx in range(2, n_labels + 1):
        size = int((labels == idx).sum())
        if size > best_size:
            best_id = idx
            best_size = size

    region = labels == best_id
    yy, xx = np.where(region)
    cy = float(yy.mean())
    cx = float(xx.mean())
    radius = float(np.sqrt(region.sum() / np.pi))

    primary = np.zeros_like(crater_basin)
    primary[region] = crater_basin[region]
    return _normalize(primary), CraterMetadata(cx, cy, max(radius, 1.0))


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


def generate_terrain_from_dem_tif(
    dem_tif: str | Path,
    n_rows: int = 100,
    n_cols: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load a real Mars DEM GeoTIFF and derive terrain features for routing."""
    rng = np.random.default_rng(random_state)

    elevation = _load_dem_raster(dem_tif, out_shape=(n_rows, n_cols)).astype(np.float64)

    gy, gx = np.gradient(elevation)
    grad_mag = np.sqrt(gx**2 + gy**2)

    grad_scale = np.quantile(grad_mag, 0.95)
    grad_scale = max(float(grad_scale), 1e-6)
    slope_rad = np.arctan(grad_mag / (2.5 * grad_scale))
    slope = np.degrees(slope_rad)
    slope = np.clip(slope, 0, 35)

    local_mean = gaussian_filter(elevation, sigma=1.4)
    local_sq_mean = gaussian_filter(elevation**2, sigma=1.4)
    local_var = np.maximum(local_sq_mean - local_mean**2, 0)
    roughness = _normalize(np.sqrt(local_var))

    # Use elevation derivatives as a texture proxy when reflectance is unavailable.
    texture_contrast = np.clip(0.65 * roughness + 0.35 * _normalize(np.abs(gaussian_filter(gx, 1.2))), 0, 1)
    dust_index = np.clip(1.0 - _normalize(0.8 * slope + 0.2 * roughness) + rng.normal(0, 0.04, size=elevation.shape), 0, 1)
    thermal_inertia = np.clip(140 + 420 * (0.70 * roughness + 0.30 * (1.0 - dust_index)), 120, 600)

    elev_norm = _normalize(elevation)
    basin_depth = _normalize(1.0 - elev_norm)
    concavity = np.maximum(-laplace(gaussian_filter(elevation, sigma=1.1)), 0)
    crater_basin = _normalize(0.70 * basin_depth + 0.30 * _normalize(concavity))
    crater_rim = _normalize(np.maximum(laplace(gaussian_filter(elevation, sigma=1.1)), 0))
    primary_basin, primary_meta = _extract_primary_basin(crater_basin)

    science_score = np.clip(
        0.70 * primary_basin
        + 0.15 * dust_index
        + 0.15 * (1.0 - _normalize(slope)),
        0,
        1,
    )
    is_goal_region = (primary_basin >= 0.55) & (science_score >= np.quantile(science_score, 0.80))

    traversal_cost = (
        0.45 * _normalize(slope)
        + 0.30 * roughness
        + 0.20 * texture_contrast
        + 0.05 * dust_index
    ) * 100

    yy_flat, xx_flat = np.indices(elevation.shape)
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
    parser.add_argument(
        "--dem-tif",
        type=str,
        default=None,
        help="Optional path to a real Mars DEM GeoTIFF (for example MOLA .tif).",
    )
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

    if args.dem_tif:
        df = generate_terrain_from_dem_tif(
            dem_tif=args.dem_tif,
            n_rows=args.rows,
            n_cols=args.cols,
            random_state=args.seed,
        )
        source_text = f"real DEM ({args.dem_tif})"
    else:
        cfg = TerrainGridConfig(n_rows=args.rows, n_cols=args.cols, random_state=args.seed)
        df = generate_mars_like_terrain_grid(cfg)
        source_text = "synthetic terrain model"

    output_path = save_terrain_dataset(df, args.output)

    print(f"Generated terrain dataset with shape={df.shape}")
    print(f"Source: {source_text}")
    print(f"Saved to: {output_path}")
    print("Feature columns:", feature_columns())


if __name__ == "__main__":
    main()
