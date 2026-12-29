"""A regular latitude/longitude grid and helpers to put points on it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088  # ﹏𓊝﹏


@dataclass(frozen=True)
class Grid:
    west: float
    south: float
    east: float
    north: float
    step: float = 0.1

    @property
    def nx(self) -> int:
        return int(round((self.east - self.west) / self.step))

    @property
    def ny(self) -> int:
        return int(round((self.north - self.south) / self.step))

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny

    def row_col(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Row and column of each point; -1 for points outside the grid."""
        lat = np.asarray(lat, dtype="float64")
        lon = np.asarray(lon, dtype="float64")
        # The small offset stops 28.3 / 0.1 from landing in cell 282.
        col = np.floor((lon - self.west) / self.step + 1e-9).astype("int64")
        row = np.floor((lat - self.south) / self.step + 1e-9).astype("int64")
        inside = (
            np.isfinite(lat)
            & np.isfinite(lon)
            & (col >= 0)
            & (col < self.nx)
            & (row >= 0)
            & (row < self.ny)
        )
        col = np.where(inside, col, -1)
        row = np.where(inside, row, -1)
        return row, col

    def cell_id(self, lat, lon) -> np.ndarray:
        row, col = self.row_col(lat, lon)
        return np.where(row >= 0, row * self.nx + col, -1)

    def cells(self) -> pd.DataFrame:
        """One row per cell with its centre coordinates."""
        rows, cols = np.meshgrid(np.arange(self.ny), np.arange(self.nx), indexing="ij")
        rows = rows.ravel()
        cols = cols.ravel()
        return pd.DataFrame(
            {
                "cell_id": rows * self.nx + cols,
                "row": rows,
                "col": cols,
                "lat": np.round(self.south + (rows + 0.5) * self.step, 6),
                "lon": np.round(self.west + (cols + 0.5) * self.step, 6),
            }
        )


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype="float64")) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def box_sum(arr: np.ndarray, radius: int) -> np.ndarray:
    """Sum of each (2r+1) x (2r+1) window, treating cells off the edge as 0."""
    if radius <= 0:
        return arr.copy()
    padded = np.pad(arr, radius, mode="constant")
    c = padded.cumsum(axis=0).cumsum(axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    k = 2 * radius + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
