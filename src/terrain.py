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
    n_rows: int = 300
    n_cols: int = 300
    random_state: int = 42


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

def generate_terrain_from_dem_tif(
    dem_tif: str | Path,
    n_rows: int = 300,
    n_cols: int = 300,
) -> pd.DataFrame:
    """Load a real Mars DEM GeoTIFF and derive terrain features for routing."""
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

    yy_flat, xx_flat = np.indices(elevation.shape)
    df = pd.DataFrame(
        {
            "x": xx_flat.ravel(),
            "y": yy_flat.ravel(),
            "elevation": elevation.ravel(),
            "slope": slope.ravel(),
            "roughness": roughness.ravel(),
            "texture_contrast": texture_contrast.ravel(),
        }
    )
    return df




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


