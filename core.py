# =============================================================================
# core.py — Aviation Mission Planner : Backend Engine
# =============================================================================
# Contains:
#   DatabaseManager  — SQLite create/read/write
#   TerrainProcessor — Load Ankur's NPY + LULC TIF → build database
#   AStarEngine      — 3D A* pathfinder (26-DOF, 4 cost layers)
#   ThreatManager    — Place/remove threats as voxel spheres
#   PathSmoother     — B-Spline smoothing of raw A* paths
# =============================================================================
# Code references:
#   [A] Ank7r/Ank7r/build_voxel_database.py       — voxel loading pipeline
#   [B] Ank7r/Ank7r/visualize_voxels(A).py         — coordinate transforms
#   [C] Ank7r/Ank7r/aviation 1.ipynb               — A* base logic
#   [D] user-shared code (Sections 1-6)            — extended A* + profiles
# =============================================================================

import os
import sqlite3
import itertools
import heapq
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.interpolate import splprep, splev

import config


# =============================================================================
# DATABASE MANAGER
# =============================================================================

class DatabaseManager:
    """
    SQLite wrapper for terrain voxels, threats, and scenarios.
    Single .db file replaces multiple .npy and .json files.
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS terrain (
        id            INTEGER PRIMARY KEY,
        vx            INTEGER NOT NULL,
        vy            INTEGER NOT NULL,
        vz            INTEGER NOT NULL,
        lat           REAL    NOT NULL,
        lon           REAL    NOT NULL,
        elevation_voxel INTEGER NOT NULL,
        semantic_code INTEGER DEFAULT 0
    );

    CREATE INDEX IF NOT EXISTS idx_terrain_xyz  ON terrain (vx, vy, vz);
    CREATE INDEX IF NOT EXISTS idx_terrain_col  ON terrain (vx, vz);

    CREATE TABLE IF NOT EXISTS column_info (
        vx            INTEGER NOT NULL,
        vz            INTEGER NOT NULL,
        lat           REAL    NOT NULL,
        lon           REAL    NOT NULL,
        top_vy        INTEGER NOT NULL,
        semantic_code INTEGER DEFAULT 0,
        PRIMARY KEY (vx, vz)
    );

    CREATE TABLE IF NOT EXISTS threats (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        name          TEXT    NOT NULL,
        type_code     TEXT    NOT NULL,
        lat           REAL    NOT NULL,
        lon           REAL    NOT NULL,
        radius_km     REAL    NOT NULL,
        alt_ceil_m    REAL    NOT NULL,
        threat_level  INTEGER DEFAULT 1,
        cost_add      REAL    DEFAULT 150.0,
        color         TEXT    DEFAULT '#ff8800',
        created_at    TEXT    DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS metadata (
        key           TEXT    PRIMARY KEY,
        value         TEXT    NOT NULL
    );
    """

    def __init__(self, db_name="voxel_database.db"):
        self.db_name = db_name
        self.db_path = config.DATA_DIR / self.db_name
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def switch_database(self, db_name: str):
        self.db_name = db_name
        self.db_path = config.DATA_DIR / self.db_name
        self._init_db()

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript(self.SCHEMA)

    def clear_database(self):
        """Wipe all old terrain before building a new map."""
        with self._conn() as conn:
            conn.execute("DELETE FROM column_info")
            conn.execute("DELETE FROM terrain")
            conn.execute("DELETE FROM threats")

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    # --- Write Operations ---

    def insert_terrain_batch(self, rows: list):
        """
        Bulk-insert terrain voxels.
        rows: list of (vx, vy, vz, lat, lon, elevation_voxel, semantic_code)
        """
        sql = """
            INSERT OR REPLACE INTO terrain
                (vx, vy, vz, lat, lon, elevation_voxel, semantic_code)
            VALUES (?,?,?,?,?,?,?)
        """
        with self._conn() as conn:
            conn.executemany(sql, rows)

    def insert_column_info_batch(self, rows: list):
        """
        rows: list of (vx, vz, lat, lon, top_vy, semantic_code)
        """
        sql = """
            INSERT OR REPLACE INTO column_info
                (vx, vz, lat, lon, top_vy, semantic_code)
            VALUES (?,?,?,?,?,?)
        """
        with self._conn() as conn:
            conn.executemany(sql, rows)

    def add_threat(self, name, type_code, lat, lon, radius_km,
                   alt_ceil_m, threat_level=1, cost_add=None, color=None):
        cfg = config.THREAT_TYPES.get(type_code, config.THREAT_TYPES["custom"])
        cost_add  = cost_add or cfg["cost_add"]
        color     = color    or cfg["color"]
        sql = """
            INSERT INTO threats
                (name, type_code, lat, lon, radius_km, alt_ceil_m,
                 threat_level, cost_add, color)
            VALUES (?,?,?,?,?,?,?,?,?)
        """
        with self._conn() as conn:
            cur = conn.execute(sql, (name, type_code, lat, lon, radius_km,
                                     alt_ceil_m, threat_level, cost_add, color))
            return cur.lastrowid

    def remove_threat(self, threat_id: int):
        with self._conn() as conn:
            conn.execute("DELETE FROM threats WHERE id=?", (threat_id,))

    def clear_all_threats(self):
        with self._conn() as conn:
            conn.execute("DELETE FROM threats")

    def set_metadata(self, key: str, value):
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?,?)",
                (key, str(value))
            )

    # --- Read Operations ---

    def load_terrain_array(self):
        """
        Load terrain as numpy array: columns [vx, vy, vz, lat, lon, elev_vx, sem_code]
        Reference: Ank7r/Ank7r/build_voxel_database.py — voxel_database.npy structure
        """
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT vx,vy,vz,lat,lon,elevation_voxel,semantic_code FROM terrain"
            ).fetchall()
        if not rows:
            return None
        return np.array(rows, dtype=float)

    def load_column_info(self):
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT vx,vz,lat,lon,top_vy,semantic_code FROM column_info"
            ).fetchall()
        return [dict(r) for r in rows]

    def load_threats(self):
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM threats ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    def get_metadata(self, key: str, default=None):
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key=?", (key,)
            ).fetchone()
        return row["value"] if row else default

    def is_built(self) -> bool:
        return self.get_metadata("built") == "true"

    def get_stats(self) -> dict:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM terrain").fetchone()[0]
            sem   = conn.execute(
                "SELECT semantic_code, COUNT(*) AS cnt FROM terrain GROUP BY semantic_code"
            ).fetchall()
            grid  = conn.execute(
                "SELECT MAX(vx),MAX(vy),MAX(vz) FROM terrain"
            ).fetchone()
        return {
            "total_voxels": total,
            "semantic_dist": {row[0]: row[1] for row in sem},
            "grid_max": (grid[0], grid[1], grid[2]),
        }


# =============================================================================
# TERRAIN PROCESSOR
# =============================================================================

class TerrainProcessor:
    """
    Builds the SQLite terrain database from:
      1. Ankur's voxel_database.npy  (primary terrain source)
      2. LULC .tif file              (semantic layer)
      3. OBJ files via trimesh       (alternative to NPY)

    River / forest spanning: samples LULC at 5 points per voxel footprint
    (center + 4 corners), assigns semantic code by majority vote.
    Water (code 80) uses presence logic — if ANY sample is water, marks it.
    """

    def __init__(self, db_manager: DatabaseManager, progress_cb=None):
        self.db  = db_manager
        self._cb = progress_cb or (lambda msg, pct: None)

    def _progress(self, msg: str, pct: int):
        self._cb(msg, pct)

    # ------------------------------------------------------------------
    # PUBLIC: build from Ankur's NPY
    # ------------------------------------------------------------------

    def build_from_npy(self, npy_path: str, lulc_path: str = None):
        """
        Primary pipeline:
        Load Ankur's voxel_database.npy → enrich with LULC → write SQLite.

        Reference [A]: Ank7r/Ank7r/build_voxel_database.py
        voxel_database.npy columns: vx, vy, vz, lat, lon
        """
        self._progress("Clearing previous terrain database...", 2)
        self.db.clear_database()

        self._progress("Loading voxel database...", 5)
        db_arr = np.load(npy_path)

        vx_arr = db_arr[:, 0].astype(int)
        vy_arr = db_arr[:, 1].astype(int)
        vz_arr = db_arr[:, 2].astype(int)
        lat_arr = db_arr[:, 3]
        lon_arr = db_arr[:, 4]

        n = len(db_arr)
        self._progress(f"Loaded {n:,} voxels. Preparing semantic layer...", 15)

        # Sample LULC for each unique (vx, vz) column
        # Reference [B]: Ank7r/Ank7r/visualize_voxels(A).py — lat/lon per voxel
        semantic_map = {}  # (vx, vz) → semantic_code
        if lulc_path and Path(lulc_path).exists():
            semantic_map = self._sample_lulc_for_columns(
                vx_arr, vz_arr, lat_arr, lon_arr
            , lulc_path)
        else:
            self._progress("No LULC file — using elevation-based simulation...", 20)
            semantic_map = self._simulate_semantics_from_vy(vx_arr, vy_arr, vz_arr)

        self._progress("Inserting terrain voxels into database...", 40)

        # Build terrain rows
        terrain_rows = []
        for i in range(n):
            vx, vy, vz = int(vx_arr[i]), int(vy_arr[i]), int(vz_arr[i])
            sem = semantic_map.get((vx, vz), 0)
            terrain_rows.append((vx, vy, vz, lat_arr[i], lon_arr[i], vy, sem))

        self.db.insert_terrain_batch(terrain_rows)
        self._progress("Building column index...", 70)

        # Build column_info — one row per (vx, vz)
        col_dict = {}  # (vx,vz) → {lat, lon, top_vy}
        for i in range(n):
            vx, vy, vz = int(vx_arr[i]), int(vy_arr[i]), int(vz_arr[i])
            key = (vx, vz)
            if key not in col_dict or vy > col_dict[key]["top_vy"]:
                col_dict[key] = {
                    "lat":    lat_arr[i],
                    "lon":    lon_arr[i],
                    "top_vy": vy,
                    "sem":    semantic_map.get(key, 0),
                }

        col_rows = [
            (vx, vz, v["lat"], v["lon"], v["top_vy"], v["sem"])
            for (vx, vz), v in col_dict.items()
        ]
        self.db.insert_column_info_batch(col_rows)

        self._progress("Saving metadata...", 90)
        self.db.set_metadata("built",       "true")
        self.db.set_metadata("source_npy",  npy_path)
        self.db.set_metadata("lulc_path",   lulc_path or "")
        self.db.set_metadata("total_voxels", str(n))
        self.db.set_metadata("geo_bounds",
            f"{GEO_SOUTH},{GEO_NORTH},{GEO_WEST},{GEO_EAST}")

        self._progress("Done.", 100)

    # ------------------------------------------------------------------
    # LULC SAMPLING
    # ------------------------------------------------------------------

    def _sample_lulc_for_columns(self, vx_arr, vz_arr, lat_arr, lon_arr, lulc_path):
        """
        Sample ESA WorldCover LULC at each unique (vx, vz) column.

        Multi-voxel coverage strategy:
          - Sample 5 points per voxel footprint (center + 4 corners)
          - Water (80) and Forest (10) use presence logic
          - All others use majority vote
        This ensures rivers that are narrower than one voxel are still detected
        and attributed to ALL voxels they touch.

        Reference: ESA WorldCover pixel values are real integers in the .tif
        """
        try:
            import rasterio
        except ImportError:
            self._progress("rasterio not installed — using elevation simulation", 20)
            return {}

        # Voxel footprint size in degrees (approximate at Kargil latitude)
        # Pitch = 150m, 1° lat ≈ 111km → 150m ≈ 0.00135°
        half_deg_lat = 0.00135 / 2
        half_deg_lon = 0.00175 / 2  # longitude degree is slightly smaller at 34°N

        # Find unique columns and their representative lat/lon
        unique_cols = {}
        for i in range(len(vx_arr)):
            key = (int(vx_arr[i]), int(vz_arr[i]))
            if key not in unique_cols:
                unique_cols[key] = (lat_arr[i], lon_arr[i])

        self._progress(f"Sampling LULC for {len(unique_cols):,} voxel columns...", 25)

        semantic_map = {}
        with rasterio.open(lulc_path) as src:
            lulc_bounds = src.bounds
            keys  = list(unique_cols.keys())
            total = len(keys)

            batch_coords = []
            batch_keys   = []

            for (vx, vz), (lat, lon) in unique_cols.items():
                # 5 sample points: center + 4 corners
                pts = [
                    (lon,                  lat               ),  # center
                    (lon - half_deg_lon,   lat - half_deg_lat),  # SW corner
                    (lon + half_deg_lon,   lat - half_deg_lat),  # SE corner
                    (lon - half_deg_lon,   lat + half_deg_lat),  # NW corner
                    (lon + half_deg_lon,   lat + half_deg_lat),  # NE corner
                ]
                # Clip to LULC bounds
                pts = [
                    (max(lulc_bounds.left,   min(lulc_bounds.right, px)),
                     max(lulc_bounds.bottom, min(lulc_bounds.top,   py)))
                    for px, py in pts
                ]
                batch_coords.extend(pts)
                batch_keys.extend([(vx, vz)] * 5)

            # Sample all at once — fast vectorised rasterio call
            samples = list(src.sample(batch_coords))

        self._progress("Processing LULC samples...", 35)

        # Group by column key
        col_samples = {}
        for i, key in enumerate(batch_keys):
            val = samples[i][0]
            if np.isnan(val) or not np.isfinite(val):
                continue
            col_samples.setdefault(key, []).append(int(val))

        for key, codes in col_samples.items():
            valid = [c for c in codes if c in config.SEMANTIC_CODES]
            if not valid:
                semantic_map[key] = 0
                continue

            # Presence logic for water and forest
            if 80 in valid:
                semantic_map[key] = 80   # water anywhere in footprint → water voxel
            elif 10 in valid:
                semantic_map[key] = 10   # forest presence → forest voxel
            else:
                # Majority vote for everything else
                from collections import Counter
                semantic_map[key] = Counter(valid).most_common(1)[0][0]

        return semantic_map

    def _simulate_semantics_from_vy(self, vx_arr, vy_arr, vz_arr):
        """
        Fallback: assign semantic code from voxel elevation (VY).
        Used when no LULC .tif is available.
        """
        semantic_map = {}
        max_vy = int(vy_arr.max()) if len(vy_arr) else 30
        for i in range(len(vx_arr)):
            key = (int(vx_arr[i]), int(vz_arr[i]))
            if key in semantic_map:
                continue
            vy = int(vy_arr[i])
            ratio = vy / max(max_vy, 1)
            if ratio > 0.80:
                sem = 70   # Snow and Ice
            elif ratio > 0.55:
                sem = 60   # Bare Rock
            elif ratio > 0.30:
                sem = 20   # Shrubland
            else:
                sem = 30   # Grassland
            semantic_map[key] = sem
        return semantic_map

    # ------------------------------------------------------------------
    # OBJ pipeline (alternative to NPY)
    # ------------------------------------------------------------------

    def build_from_obj(self, obj_path: str, voxel_size: int = 150,
                       lulc_path: str = None,
                       geo_bounds: tuple = None):
        """
        Build terrain from OBJ mesh file using Trimesh.
        Reference [A]: Ank7r/Ank7r/build_voxel_database.py — full pipeline

        geo_bounds: (west, east, south, north) in decimal degrees
        """
        try:
            import trimesh
        except ImportError:
            raise ImportError("trimesh required for OBJ loading. pip install trimesh")

        west, east, south, north = geo_bounds or (
            config.GEO_WEST, config.GEO_EAST, config.GEO_SOUTH, config.GEO_NORTH
        )

        self._progress("Loading OBJ mesh...", 5)
        mesh = trimesh.load(obj_path)

        self._progress(f"Voxelizing at pitch={voxel_size}m...", 15)
        voxel_grid = mesh.voxelized(pitch=voxel_size)
        occupancy  = voxel_grid.matrix
        filled     = np.argwhere(occupancy)

        grid_x, grid_y, grid_z = occupancy.shape

        # Coordinate transform — Reference [A]: build_voxel_database.py lines 54-65
        database = []
        for voxel in filled:
            vx, vy, vz = voxel
            u = vx / (grid_x - 1)
            v = vz / (grid_z - 1)
            lon = west  + u * (east  - west)
            lat = south + v * (north - south)
            database.append([vx, vy, vz, lat, lon])

        npy_tmp = str(config.DATA_DIR / "_tmp_obj.npy")
        np.save(npy_tmp, np.array(database))
        self.build_from_npy(npy_tmp, lulc_path)
        os.remove(npy_tmp)

    def build_from_tif(self, tif_path: str, voxel_size: int = 150, lulc_path: str = None):
        """
        Build terrain database directly from a standard 1-band DEM .tif.
        """
        try:
            import rasterio
            from rasterio.enums import Resampling
        except ImportError:
            raise ImportError("rasterio required for TIF loading. pip install rasterio")

        self._progress("Loading DEM TIF...", 5)
        with rasterio.open(tif_path) as src:
            west, bottom, east, top = src.bounds

            # Approx conversion to meters to determine grid size
            mid_lat = (bottom + top) / 2
            deg_to_m_lat = 111320
            deg_to_m_lon = 40075000 * np.cos(np.radians(mid_lat)) / 360

            width_m = (east - west) * deg_to_m_lon
            height_m = (top - bottom) * deg_to_m_lat

            grid_x = max(1, int(width_m / voxel_size))
            grid_z = max(1, int(height_m / voxel_size))

            self._progress(f"Resampling DEM to {grid_x}x{grid_z} grid...", 15)
            # Resample DEM to our voxel resolution and cast to float to allow NaN assignment
            resampled_data = src.read(
                1,
                out_shape=(grid_z, grid_x),
                resampling=Resampling.average
            ).astype(np.float32)

            # Replace nodata and NaN with minimum elevation to avoid massive spikes/errors
            if src.nodata is not None:
                resampled_data[resampled_data == src.nodata] = np.nan
            
            valid_min = np.nanmin(resampled_data)
            if np.isnan(valid_min):
                valid_min = 0.0
            resampled_data = np.nan_to_num(resampled_data, nan=valid_min)

        self._progress("Converting to voxel database...", 30)
        database = []
        for z in range(grid_z):
            # Invert row index because image top (row 0) is North, but our vz=0 is South
            row = grid_z - 1 - z
            for x in range(grid_x):
                elev_m = resampled_data[row, x]
                
                # Ultimate fallback against NaNs and infs surviving the array operations
                if np.isnan(elev_m) or not np.isfinite(elev_m):
                    elev_m = config.BASE_ELEVATION_M
                    
                vy = int(max(0, (elev_m - config.BASE_ELEVATION_M) / config.VOXEL_PITCH_M))
                
                u = x / (grid_x - 1) if grid_x > 1 else 0
                v = z / (grid_z - 1) if grid_z > 1 else 0
                
                lon = west + u * (east - west)
                lat = bottom + v * (top - bottom)
                
                database.append([x, vy, z, lat, lon])

        npy_tmp = str(config.DATA_DIR / "_tmp_tif.npy")
        np.save(npy_tmp, np.array(database))
        self.build_from_npy(npy_tmp, lulc_path)
        os.remove(npy_tmp)


# =============================================================================
# GRID BUILDER  (in-memory numpy grids for A*)
# =============================================================================

GEO_WEST  = config.GEO_WEST
GEO_EAST  = config.GEO_EAST
GEO_SOUTH = config.GEO_SOUTH
GEO_NORTH = config.GEO_NORTH


def build_grids(terrain_array: np.ndarray, threats: list, aircraft_key: str):
    """
    Build in-memory numpy grids from database arrays.
    Returns: binary_grid, inflated_grid, cost_map, grid_shape, offsets
    FULLY VECTORIZED — no Python loops over voxels.
    """
    vx = terrain_array[:, 0].astype(int)
    vy = terrain_array[:, 1].astype(int)
    vz = terrain_array[:, 2].astype(int)

    min_x, min_y, min_z = vx.min(), vy.min(), vz.min()
    x_idx = vx - min_x
    y_idx = vy - min_y
    z_idx = vz - min_z

    # +60 Y-layers = ~9000m extra airspace above highest peak
    grid_shape = (x_idx.max() + 1, y_idx.max() + 1 + 60, z_idx.max() + 1)
    gx, gy, gz = grid_shape

    # ── Surface voxels ──────────────────────────────────────────────────────
    binary_grid = np.zeros(grid_shape, dtype=bool)
    binary_grid[x_idx, y_idx, z_idx] = True

    # ── Underground fill (vectorized) ───────────────────────────────────────
    # Build a 2-D surface height map: for each (x,z) column, what is the
    # highest occupied Y?  Then broadcast-compare against a Y-range array to
    # set every cell below the surface to True in one numpy operation.
    height_map = np.zeros((gx, gz), dtype=int)          # shape (gx, gz)
    np.maximum.at(height_map, (x_idx, z_idx), y_idx)    # vectorized column max
    y_range = np.arange(gy)                              # shape (gy,)
    # underground[xi, yi, zi] = True  iff  yi < height_map[xi, zi]
    underground = y_range[np.newaxis, :, np.newaxis] < height_map[:, np.newaxis, :]
    binary_grid |= underground

    # ── Inflate obstacles ───────────────────────────────────────────────────
    r = config.INFLATION_RADIUS
    sx, sy, sz = np.ogrid[-r:r+1, -r:r+1, -r:r+1]
    struct = sx**2 + sy**2 + sz**2 <= r**2
    inflated_grid = binary_dilation(binary_grid, structure=struct)

    # ── Distance-based cost map ─────────────────────────────────────────────
    distances = distance_transform_edt(~inflated_grid)
    cost_map  = np.where(inflated_grid, np.inf, 1.0 + 5.0 / (distances + 0.1))

    # ── Semantic costs (vectorized) ─────────────────────────────────────────
    sem_arr   = terrain_array[:, 6].astype(int)
    cost_mults = np.vectorize(config.semantic_cost)(sem_arr)   # one call per unique code
    valid_mask = ~inflated_grid[x_idx, y_idx, z_idx]           # free-space voxels only
    np.multiply.at(
        cost_map,
        (x_idx[valid_mask], y_idx[valid_mask], z_idx[valid_mask]),
        cost_mults[valid_mask]
    )

    # ── Threat volumes ──────────────────────────────────────────────────────
    aircraft = config.AIRCRAFT.get(aircraft_key, list(config.AIRCRAFT.values())[0])
    _apply_threat_volumes(inflated_grid, cost_map, threats, grid_shape,
                          (min_x, min_y, min_z), aircraft)

    # Any newly-blocked threat voxels → cost = inf
    cost_map[inflated_grid] = np.inf

    # ── Aircraft altitude envelope (vectorized) ─────────────────────────────
    min_vy = aircraft.get("min_vy", 0)
    max_vy = aircraft.get("max_vy", gy - 1)
    if min_vy > 0:
        cost_map[:, :min_vy, :] = np.inf
    if max_vy < gy - 1:
        cost_map[:, max_vy + 1:, :] = np.inf

    return binary_grid, inflated_grid, cost_map, grid_shape, (min_x, min_y, min_z)


def _apply_threat_volumes(inflated_grid, cost_map, threats, grid_shape, offsets, aircraft):
    """
    Mark threat cylinders as HARD BLOCKS in inflated_grid.
    Altitudes from 0 to alt_ceil within horizontal radius are blocked.
    FULLY VECTORIZED — uses numpy broadcasting, no Python loops over cells.
    """
    if not threats:
        return
    min_x, min_y, min_z = offsets
    gx, gy, gz = grid_shape

    for t in threats:
        lat, lon   = t["lat"], t["lon"]
        radius_km  = t["radius_km"]
        alt_ceil   = t["alt_ceil_m"]
        cost_add   = t["cost_add"]

        u  = (lon - GEO_WEST)  / (GEO_EAST  - GEO_WEST)
        v  = (lat - GEO_SOUTH) / (GEO_NORTH  - GEO_SOUTH)
        cvx = int(u * (gx - 1 + min_x)) - min_x
        cvz = int(v * (gz - 1 + min_z)) - min_z

        radius_vx = radius_km * 1000 / config.VOXEL_PITCH_M
        alt_vy    = int((alt_ceil - config.BASE_ELEVATION_M) / config.VOXEL_PITCH_M)
        alt_vy    = max(0, min(alt_vy, gy - 1))

        r = int(radius_vx) + 2   # +2 for cost-gradient fringe

        # ── Build 2-D horizontal coordinate grids ────────────────────────────
        xi_lo = max(0, cvx - r);  xi_hi = min(gx, cvx + r + 1)
        zi_lo = max(0, cvz - r);  zi_hi = min(gz, cvz + r + 1)
        if xi_lo >= xi_hi or zi_lo >= zi_hi:
            continue

        xi_range = np.arange(xi_lo, xi_hi)
        zi_range = np.arange(zi_lo, zi_hi)
        XI, ZI   = np.meshgrid(xi_range, zi_range, indexing='ij')   # (nx, nz)
        horiz    = np.sqrt((XI - cvx)**2 + (ZI - cvz)**2)           # (nx, nz)

        inside  = horiz <= radius_vx
        fringe  = (horiz > radius_vx) & (horiz <= radius_vx + 2)

        yi_range = np.arange(0, min(alt_vy + 1, gy))                # (ny,)

        # ── Hard-block inside cylinder (vectorized) ───────────────────────────
        if inside.any():
            xi_in  = XI[inside]
            zi_in  = ZI[inside]
            xi_rep = np.repeat(xi_in, len(yi_range))
            zi_rep = np.repeat(zi_in, len(yi_range))
            yi_rep = np.tile(yi_range, len(xi_in))
            inflated_grid[xi_rep, yi_rep, zi_rep] = True

        # ── Cost gradient on fringe (vectorized) ─────────────────────────────
        if fringe.any():
            xi_fr  = XI[fringe]
            zi_fr  = ZI[fringe]
            prox   = radius_vx / (horiz[fringe] + 0.01)
            xi_rep = np.repeat(xi_fr,  len(yi_range))
            zi_rep = np.repeat(zi_fr,  len(yi_range))
            pr_rep = np.repeat(prox,   len(yi_range))
            yi_rep = np.tile(yi_range, len(xi_fr))
            np.add.at(cost_map, (xi_rep, yi_rep, zi_rep), cost_add * pr_rep)


# =============================================================================
# A* ENGINE
# =============================================================================

class Node:
    """
    A* node with position, parent, and f/g/h scores.
    Reference [D]: user-shared code Section 1 — Node class
    """
    __slots__ = ("position", "parent", "g", "h", "f")

    def __init__(self, position, parent=None):
        self.position = position
        self.parent   = parent
        self.g = 0.0
        self.h = 0.0
        self.f = 0.0

    def __lt__(self, other):
        return self.f < other.f


def _heuristic(pos1, pos2, weight=10.0):
    # Scale Euclidean distance by minimum expected step cost to make A* greedy/fast
    return weight * np.linalg.norm(np.array(pos1) - np.array(pos2))


def astar_26dof(inflated_grid, cost_map, start, end, safety_weight=10.0):
    """
    26-DOF 3D A* pathfinder.
    Reference [D]: user-shared code Section 2 — astar_core()
    Reference [C]: Ank7r/Ank7r/aviation 1.ipynb — a_star_3d()

    Differences from Ankur's original:
    - Uses Node class with __lt__ for cleaner heap (from user-shared code)
    - safety_weight passed per mission profile
    - cost_map already includes semantic + threat layers (from build_grids)
    """
    start_node = Node(start)
    end_node   = Node(end)

    open_list  = []
    # Use numpy bool array for closed set — O(1) lookup, much faster than Python set
    closed_arr = np.zeros(inflated_grid.shape, dtype=bool)

    # Pre-compute 26 directions and their Euclidean norms (avoid recomputing per step)
    directions = [d for d in itertools.product([-1, 0, 1], repeat=3) if d != (0, 0, 0)]
    dir_norms  = [np.linalg.norm(d) for d in directions]

    heapq.heappush(open_list, start_node)
    shape = inflated_grid.shape

    while open_list:
        current = heapq.heappop(open_list)
        cx, cy, cz = current.position

        if closed_arr[cx, cy, cz]:
            continue
        closed_arr[cx, cy, cz] = True

        if current.position == end_node.position:
            path = []
            node = current
            while node:
                path.append(node.position)
                node = node.parent
            return path[::-1]

        for d, geo_dist in zip(directions, dir_norms):
            nx = cx + d[0]
            ny = cy + d[1]
            nz = cz + d[2]

            if not (0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]):
                continue

            nb = (nx, ny, nz)

            if closed_arr[nx, ny, nz]:
                continue

            if inflated_grid[nx, ny, nz] and nb != end_node.position:
                continue

            terrain_cost = cost_map[nx, ny, nz]
            if terrain_cost >= np.inf:
                continue

            step_cost = geo_dist + (safety_weight * terrain_cost)

            nb_node   = Node(nb, current)
            nb_node.g = current.g + step_cost
            nb_node.h = _heuristic(nb, end_node.position, safety_weight)
            nb_node.f = nb_node.g + nb_node.h

            heapq.heappush(open_list, nb_node)

    return None  # no path found


class AStarEngine:
    """
    Wraps grid building + pathfinding for all mission profiles.
    """

    def __init__(self, terrain_array: np.ndarray, threats: list):
        self.terrain_array = terrain_array
        self.threats       = threats
        self._grids        = {}   # cache per aircraft_key

    def _get_grids(self, aircraft_key: str):
        if aircraft_key not in self._grids:
            self._grids[aircraft_key] = build_grids(
                self.terrain_array, self.threats, aircraft_key
            )
        return self._grids[aircraft_key]

    def find_paths(self, start_latlon: tuple, end_latlon: tuple,
                   aircraft_key: str) -> dict:
        """
        Run A* for all 3 mission profiles with profile-specific altitudes.
        Tactical  = nap-of-earth (low, terrain-following clearance)
        Balanced  = cruise altitude (mid)
        Safest    = above all peaks (high)
        Post-validates every waypoint against terrain clearance.
        """
        binary_grid, inflated_grid, cost_map, grid_shape, offsets = \
            self._get_grids(aircraft_key)

        min_x, min_y, min_z = offsets
        gx, gy, gz = grid_shape
        clearance = config.INFLATION_RADIUS + 2  # min voxels above terrain surface

        def latlon_to_vxz(lat, lon):
            u  = (lon - config.GEO_WEST)  / (config.GEO_EAST  - config.GEO_WEST)
            v  = (lat - config.GEO_SOUTH) / (config.GEO_NORTH - config.GEO_SOUTH)
            vx = int(u * (gx - 1 + min_x)) - min_x
            vz = int(v * (gz - 1 + min_z)) - min_z
            return max(0, min(vx, gx - 1)), max(0, min(vz, gz - 1))

        def get_surface_vy(vx, vz):
            """Highest occupied voxel in this (vx,vz) column = terrain surface."""
            for y in range(gy - 1, -1, -1):
                if binary_grid[vx, y, vz]:
                    return y
            return 0

        def safe_vy(vx, vz, preferred_vy):
            """Ensure preferred_vy is at least `clearance` above local terrain."""
            surface = get_surface_vy(vx, vz)
            return max(preferred_vy, surface + clearance)

        def post_validate(path_nodes):
            """
            Walk every waypoint; if it is too close to terrain, push it up.
            This is the definitive guarantee that path never touches terrain.
            """
            validated = []
            for (px, py, pz) in path_nodes:
                py = safe_vy(px, pz, py)
                py = min(py, gy - 1)
                validated.append((px, py, pz))
            return validated

        sx, sz = latlon_to_vxz(*start_latlon)
        ex, ez = latlon_to_vxz(*end_latlon)

        aircraft = config.AIRCRAFT.get(aircraft_key, {})
        nav_alt_m   = aircraft.get("nav_alt_m", 300)
        nav_vy      = max(1, int(nav_alt_m / config.VOXEL_PITCH_M))

        # Find the absolute highest terrain peak in the entire grid
        max_peak_vy = 0
        for y in range(gy - 1, -1, -1):
            if np.any(binary_grid[:, y, :]):
                max_peak_vy = y
                break

        # Per-profile altitude strategy:
        # Tactical  → just above local terrain surface (nap-of-earth)
        # Balanced  → aircraft cruise altitude above terrain peaks
        # Safest    → well above all peaks (strategic high altitude)
        profile_altitudes = {
            "Tactical": clearance,                           # VY = clearance above local ground
            "Balanced": max_peak_vy + nav_vy + clearance,   # cruise above highest peak
            "Safest":   max_peak_vy + nav_vy * 3 + clearance, # high-altitude standoff
        }

        results = {}
        for profile, cfg in config.MISSION_PROFILES.items():
            base_vy = min(profile_altitudes.get(profile, nav_vy + clearance), gy - 1)

            # For Tactical, start/end hug the local terrain at each endpoint
            if profile == "Tactical":
                s_vy = safe_vy(sx, sz, base_vy)
                e_vy = safe_vy(ex, ez, base_vy)
            else:
                s_vy = safe_vy(sx, sz, base_vy)
                e_vy = safe_vy(ex, ez, base_vy)

            start = (sx, min(s_vy, gy - 1), sz)
            end   = (ex, min(e_vy, gy - 1), ez)

            raw = astar_26dof(
                inflated_grid, cost_map, start, end,
                safety_weight=cfg["safety_weight"]
            )
            if raw is None:
                # Fallback: straight line at safe altitude
                steps = 40
                xs = np.linspace(start[0], end[0], steps).astype(int)
                ys = np.linspace(start[1], end[1], steps).astype(int)
                zs = np.linspace(start[2], end[2], steps).astype(int)
                raw = [(int(xs[i]), int(ys[i]), int(zs[i])) for i in range(steps)]

            # CRITICAL: post-validate every waypoint against terrain clearance
            raw = post_validate(raw)

            smoothed = smooth_path(raw)

            # Convert back to world coords (add offsets)
            path_arr = np.array(smoothed, dtype=float)
            path_arr[:, 0] += min_x
            path_arr[:, 1] += min_y
            path_arr[:, 2] += min_z

            total_len = float(np.sum(
                np.linalg.norm(np.diff(path_arr, axis=0), axis=1)
            ))
            results[profile] = {
                "path":      path_arr,
                "length_vx": total_len,
                "length_m":  total_len * config.VOXEL_PITCH_M,
            }

        return results


# =============================================================================
# PATH SMOOTHER
# =============================================================================

def smooth_path(path, num_points: int = 120):
    """
    B-Spline smoothing of raw A* waypoints.
    Reference [D]: user-shared code Section 3 — smooth_path() with splprep/splev
    """
    if path is None or len(path) < 4:
        return path
    x = np.array([p[0] for p in path], dtype=float)
    y = np.array([p[1] for p in path], dtype=float)
    z = np.array([p[2] for p in path], dtype=float)
    try:
        tck, _ = splprep([x, y, z], s=2.0, k=3)
        u_new  = np.linspace(0, 1, num_points)
        x_n, y_n, z_n = splev(u_new, tck)
        return list(zip(x_n, y_n, z_n))
    except Exception:
        return path


# =============================================================================
# THREAT MANAGER
# =============================================================================

class ThreatManager:
    """
    Adds, removes, and lists threats in the database.
    Threats are stored in SQLite and applied during grid building.
    """

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    def add(self, name: str, type_code: str, lat: float, lon: float,
            radius_km: float, alt_ceil_m: float,
            threat_level: int = 1) -> int:
        tid = self.db.add_threat(
            name, type_code, lat, lon, radius_km, alt_ceil_m, threat_level
        )
        return tid

    def remove(self, threat_id: int):
        self.db.remove_threat(threat_id)

    def clear_all(self):
        self.db.clear_all_threats()

    def list_threats(self) -> list:
        return self.db.load_threats()
