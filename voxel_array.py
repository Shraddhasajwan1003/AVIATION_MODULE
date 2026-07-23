# =============================================================================
# voxel_array.py — Final Voxel Array Utility
# =============================================================================
# PURPOSE
# -------
# Returns a 1:1 voxel array from any map's SQLite database.
# Every row = exactly one voxel. No duplicates, no missing voxels.
#
# COLUMN LAYOUT (same order as original voxel_database.npy + extras)
# -------------------------------------------------------------------
#  COL 0  vx            — voxel grid X index
#  COL 1  vy            — voxel grid Y index (altitude, increases upward)
#  COL 2  vz            — voxel grid Z index
#  COL 3  lat           — geographic latitude  (degrees)
#  COL 4  lon           — geographic longitude (degrees)
#  COL 5  elevation_m   — real-world altitude of voxel bottom (metres)
#  COL 6  semantic_code — ESA WorldCover land-use code (int)
#
# SEMANTIC CODES (ESA WorldCover 10m)
# ------------------------------------
#  10 = Tree cover          40 = Cropland
#  20 = Shrubland           50 = Built-up
#  30 = Grassland           60 = Bare / sparse vegetation
#  80 = Permanent water     70 = Snow and ice
#  90 = Herbaceous wetland  95 = Mangroves
#   0 = Unknown / unclassified
#
# USAGE
# -----
#   from voxel_array import VoxelArray
#   va = VoxelArray("my_map.db")          # load from data/ folder
#   arr = va.array                         # plain numpy (N, 7)
#   water = va.filter_semantic(80)         # only water voxels
#   va.export_npy("output.npy")            # save to .npy
#   va.summary()                           # print stats
# =============================================================================

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

import config


# ---------------------------------------------------------------------------
# Column index constants — use these names instead of magic numbers
# ---------------------------------------------------------------------------
COL_VX    = 0   # voxel X (grid)
COL_VY    = 1   # voxel Y (altitude)
COL_VZ    = 2   # voxel Z (grid)
COL_LAT   = 3   # latitude
COL_LON   = 4   # longitude
COL_ELEV  = 5   # elevation in metres (= BASE_ELEVATION_M + VY * VOXEL_PITCH_M)
COL_SEM   = 6   # semantic / land-use code

# Human-readable column names
COLUMN_NAMES = ["vx", "vy", "vz", "lat", "lon", "elevation_m", "semantic_code"]

# ESA WorldCover semantic code labels
SEMANTIC_LABELS = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water body",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
    0:  "Unknown / unclassified",
}


class VoxelArray:
    """
    Loads all voxel data from a map's SQLite database and exposes it as a
    numpy float64 array of shape (N, 7) — exactly one row per voxel.

    Parameters
    ----------
    db_name : str
        Filename of the .db file inside the data/ directory.
        Example: "kargil.db"  or  "voxel_database.db"
    """

    def __init__(self, db_name: str = "voxel_database.db"):
        self.db_name = db_name
        self.db_path = config.DATA_DIR / db_name

        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}\n"
                f"Available databases: {self._list_available()}"
            )

        self._array: np.ndarray | None = None   # lazy-loaded
        self._threats: list | None = None
        self._metadata: dict | None = None

    # ------------------------------------------------------------------
    # Primary data: voxel array
    # ------------------------------------------------------------------

    @property
    def array(self) -> np.ndarray:
        """
        The main voxel array — shape (N, 7), dtype float64.
        Row order matches the order voxels were inserted (terrain scan order).

        Columns: vx, vy, vz, lat, lon, elevation_m, semantic_code
        Access like: arr[:, COL_LAT]  or  arr[:, 3]
        """
        if self._array is None:
            self._array = self._load_array()
        return self._array

    def _load_array(self) -> np.ndarray:
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(
                """
                SELECT vx, vy, vz, lat, lon, elevation_voxel, semantic_code
                FROM   terrain
                ORDER  BY vx, vz, vy
                """
            ).fetchall()
        finally:
            conn.close()

        if not rows:
            raise ValueError(f"Database '{self.db_name}' has no terrain voxels. "
                             "Did you build the map first?")

        return np.array(rows, dtype=np.float64)

    # ------------------------------------------------------------------
    # Convenience: column accessors
    # ------------------------------------------------------------------

    @property
    def vx(self) -> np.ndarray:
        """Grid X indices of all voxels."""
        return self.array[:, COL_VX].astype(int)

    @property
    def vy(self) -> np.ndarray:
        """Grid Y (altitude) indices of all voxels."""
        return self.array[:, COL_VY].astype(int)

    @property
    def vz(self) -> np.ndarray:
        """Grid Z indices of all voxels."""
        return self.array[:, COL_VZ].astype(int)

    @property
    def lat(self) -> np.ndarray:
        """Geographic latitudes of all voxels."""
        return self.array[:, COL_LAT]

    @property
    def lon(self) -> np.ndarray:
        """Geographic longitudes of all voxels."""
        return self.array[:, COL_LON]

    @property
    def elevation_m(self) -> np.ndarray:
        """Real-world elevation (metres) of each voxel's bottom face."""
        return self.array[:, COL_ELEV]

    @property
    def semantic_code(self) -> np.ndarray:
        """ESA WorldCover land-use code for each voxel (int)."""
        return self.array[:, COL_SEM].astype(int)

    @property
    def n_voxels(self) -> int:
        """Total number of voxels."""
        return len(self.array)

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def filter_semantic(self, code: int) -> np.ndarray:
        """
        Return only voxels with the given semantic code.

        Example: water = va.filter_semantic(80)
        """
        mask = self.semantic_code == code
        return self.array[mask]

    def filter_elevation_range(self, min_m: float, max_m: float) -> np.ndarray:
        """
        Return voxels within an elevation band (metres).

        Example: high = va.filter_elevation_range(5000, 8000)
        """
        elev = self.elevation_m
        mask = (elev >= min_m) & (elev <= max_m)
        return self.array[mask]

    def filter_bbox(self, lat_min: float, lat_max: float,
                    lon_min: float, lon_max: float) -> np.ndarray:
        """
        Return voxels inside a geographic bounding box.
        """
        lat = self.lat
        lon = self.lon
        mask = (lat >= lat_min) & (lat <= lat_max) & \
               (lon >= lon_min) & (lon <= lon_max)
        return self.array[mask]

    def surface_only(self) -> np.ndarray:
        """
        Return only the topmost (surface) voxel for every (vx, vz) column.
        This is a 2-D terrain surface view — one point per ground position.
        """
        arr = self.array
        vx  = arr[:, COL_VX].astype(int)
        vy  = arr[:, COL_VY].astype(int)
        vz  = arr[:, COL_VZ].astype(int)

        # For each (vx, vz) column, find the row with the maximum vy
        col_key = vx * 100000 + vz          # unique key per column
        unique_keys, inv_idx = np.unique(col_key, return_inverse=True)
        max_vy_per_col = np.full(len(unique_keys), -1, dtype=int)
        np.maximum.at(max_vy_per_col, inv_idx, vy)
        surface_mask = vy == max_vy_per_col[inv_idx]
        return arr[surface_mask]

    # ------------------------------------------------------------------
    # Supplementary data: threats and metadata
    # ------------------------------------------------------------------

    @property
    def threats(self) -> list[dict]:
        """List of all threats stored in this map's DB."""
        if self._threats is None:
            self._threats = self._load_threats()
        return self._threats

    def _load_threats(self) -> list[dict]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM threats ORDER BY created_at").fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    @property
    def metadata(self) -> dict:
        """All key-value metadata stored for this map."""
        if self._metadata is None:
            self._metadata = self._load_metadata()
        return self._metadata

    def _load_metadata(self) -> dict:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT key, value FROM metadata").fetchall()
        finally:
            conn.close()
        return {r["key"]: r["value"] for r in rows}

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export_npy(self, out_path: str):
        """
        Save the voxel array to a .npy file.
        Shape: (N, 7) — same column layout as described at the top.
        """
        np.save(out_path, self.array)
        print(f"Saved {self.n_voxels:,} voxels → {out_path}")

    def export_csv(self, out_path: str):
        """Save the voxel array as a CSV with column headers."""
        import csv
        header = COLUMN_NAMES
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(self.array.tolist())
        print(f"Saved {self.n_voxels:,} voxels -> {out_path}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self):
        """Print a human-readable summary of the voxel array."""
        arr = self.array
        sem = self.semantic_code
        unique_sems, sem_counts = np.unique(sem, return_counts=True)

        print("=" * 58)
        print(f"  Map database : {self.db_name}")
        print("=" * 58)
        print(f"  Total voxels : {self.n_voxels:,}")
        print(f"  Grid X range : {int(arr[:, COL_VX].min())} -> {int(arr[:, COL_VX].max())}")
        print(f"  Grid Y range : {int(arr[:, COL_VY].min())} -> {int(arr[:, COL_VY].max())}")
        print(f"  Grid Z range : {int(arr[:, COL_VZ].min())} -> {int(arr[:, COL_VZ].max())}")
        print(f"  Lat  range   : {arr[:, COL_LAT].min():.5f} -> {arr[:, COL_LAT].max():.5f}")
        print(f"  Lon  range   : {arr[:, COL_LON].min():.5f} -> {arr[:, COL_LON].max():.5f}")
        print(f"  Elev range   : {arr[:, COL_ELEV].min():.1f} m -> {arr[:, COL_ELEV].max():.1f} m")
        print()
        print("  Land-use distribution:")
        for code, count in zip(unique_sems, sem_counts):
            label = SEMANTIC_LABELS.get(int(code), f"Code {int(code)}")
            bar   = "#" * min(30, int(30 * count / self.n_voxels))
            pct   = 100.0 * count / self.n_voxels
            print(f"    [{int(code):3d}] {label:<28} {count:>7,}  {pct:5.1f}%  {bar}")

        if self.threats:
            print(f"\n  Threats stored : {len(self.threats)}")
            for t in self.threats:
                print(f"    - {t['name']} ({t['type_code']}) "
                      f"r={t['radius_km']} km  ceil={t['alt_ceil_m']} m")
        else:
            print("\n  Threats stored : 0")

        if self.metadata:
            print("\n  Metadata:")
            for k, v in self.metadata.items():
                print(f"    {k} = {v}")
        print("=" * 58)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _list_available() -> list[str]:
        try:
            return [p.name for p in config.DATA_DIR.glob("*.db")]
        except Exception:
            return []

    @staticmethod
    def list_maps() -> list[str]:
        """Return names of all .db map files in the data/ directory."""
        return VoxelArray._list_available()

    def __repr__(self) -> str:
        return (f"VoxelArray(db='{self.db_name}', "
                f"voxels={self.n_voxels:,}, "
                f"shape={self.array.shape})")


# =============================================================================
# Standalone quick-access function
# =============================================================================

def get_voxel_array(db_name: str = "voxel_database.db") -> np.ndarray:
    """
    One-liner: returns the raw numpy array for a given map.

    Shape  : (N, 7)  — one row per voxel
    Columns: vx, vy, vz, lat, lon, elevation_m, semantic_code

    Example
    -------
    >>> from voxel_array import get_voxel_array, COL_LAT, COL_ELEV
    >>> arr = get_voxel_array("kargil.db")
    >>> print(arr.shape)        # (89204, 7)
    >>> print(arr[:5, COL_LAT]) # first 5 latitudes
    """
    return VoxelArray(db_name).array


# =============================================================================
# CLI: python voxel_array.py [db_name]
# =============================================================================

if __name__ == "__main__":
    import sys

    db_name = sys.argv[1] if len(sys.argv) > 1 else "voxel_database.db"

    print(f"\nLoading '{db_name}' ...")
    va = VoxelArray(db_name)
    va.summary()

    print(f"\nArray shape  : {va.array.shape}")
    print(f"Array dtype  : {va.array.dtype}")
    print(f"\nFirst 3 rows (vx, vy, vz, lat, lon, elev_m, sem_code):")
    for row in va.array[:3]:
        print(f"  {row}")

    surf = va.surface_only()
    print(f"\nSurface voxels (top of each column): {len(surf):,}")
    print(f"\nAvailable maps: {VoxelArray.list_maps()}")
