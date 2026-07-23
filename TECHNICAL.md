# Technical Reference — Aviation Mission Planner

## Architecture

```
app.py          PyQt5 UI shell (imports config, core, viz)
  │
  ├── config.py     Constants only (no imports from other modules)
  ├── core.py       Backend engine
  │     ├── DatabaseManager    SQLite operations
  │     ├── TerrainProcessor   NPY + LULC → database
  │     ├── AStarEngine        Pathfinding wrapper
  │     ├── ThreatManager      Add/remove threats
  │     └── smooth_path()      B-Spline smoother
  └── viz.py        PyVista scene builder
        ├── TerrainScene       Screen 2 viewer
        ├── MissionScene       Screen 3 paths + threats
        └── ObstacleScene      Screen 4 painter
```

---

## Database Schema (SQLite)

```sql
terrain (id, vx, vy, vz, lat, lon, elevation_voxel, semantic_code)
column_info (vx, vz, lat, lon, top_vy, semantic_code)   -- one row per column
threats (id, name, type_code, lat, lon, radius_km, alt_ceil_m, threat_level, cost_add, color)
scenarios (id, name, start_lat, start_lon, end_lat, end_lon, aircraft_type, mission_profile)
metadata (key, value)
```

**Why SQLite over NPY:**
- Threats can be added/removed without reloading the whole file
- Scenarios persist between sessions in the same file
- Column queries possible (SELECT WHERE vx=? AND vz=?)
- One `.db` file replaces multiple `.npy` + `.json` files

---

## Voxel Coordinate System

Ankur's build_voxel_database.py assigns:
- `VX`: east-west axis (maps to Longitude)
- `VY`: elevation axis (maps to altitude layer, 0 = lowest terrain, 30 = highest)
- `VZ`: north-south axis (maps to Latitude)

PyVista display axis swap (same as Ankur's visualize_voxels(A).py):
```
Display X = VX  (east-west)
Display Y = VZ  (north-south)
Display Z = VY  (elevation — plotted as vertical)
```

Approximate elevation in metres (Kargil terrain):
```
elevation_m ≈ BASE_ELEVATION_M + (VY × VOXEL_PITCH_M)
            = 3000 + (VY × 150)
```

Geographic bounds (from build_voxel_database.py):
```
Latitude:  34.305143° → 34.671358°   (VZ: 0 → 130)
Longitude: 75.496046° → 76.115281°   (VX: 0 → 229)
```

---

## A\* Cost Formula

```
step_cost = geo_distance
          + safety_weight  × cost_map[voxel]   # terrain proximity
          + (semantic cost already baked into cost_map)
          + (threat cost already baked into cost_map)

cost_map[voxel] = 1.0 + 5.0 / (distance_to_obstacle + 0.1)
                × semantic_mult
                + threat_cost_add  (if inside any threat sphere)
```

Altitude hard-block: if `VY` is outside aircraft `[min_vy, max_vy]`, cost = infinity.

Mission profiles control `safety_weight`:
| Profile | safety_weight | threat_weight |
|---------|-------------|--------------|
| Tactical | 1.5 | 0.3 |
| Balanced | 10.0 | 5.0 |
| Safest | 50.0 | 25.0 |

---

## LULC Semantic Sampling

For each unique `(VX, VZ)` column:
1. Compute geographic centre: `lon = GEO_WEST + (vx/max_vx) × (GEO_EAST - GEO_WEST)`
2. Sample 5 points within the voxel footprint (centre + 4 corners, ±0.000675° each)
3. Assignment logic:
   - Water (80) present → mark column as water (presence logic)
   - Forest (10) present → mark column as forest (presence logic)
   - All others → majority vote of 5 samples

This ensures narrow rivers (50m wide) within a 150m voxel are still detected
and all voxels in that column are marked as water. Rivers spanning multiple columns
get marked correctly because each column checks its own footprint independently.

---

## Threat Sphere Placement

Threats are stored in SQLite. At pathfinding time:
1. Threat's `lat, lon` → converted to `(VX, VZ)` via geo inverse transform
2. `radius_km` → converted to voxel units: `radius_vx = radius_km × 1000 / 150`
3. Every voxel `(xi, yi, zi)` where `dx²+dy²+dz² ≤ radius_vx²` gets `+cost_add`
4. Altitude ceiling: only voxels with `VY ≤ alt_ceil_vy` are affected

Obstacles from terrain (OBJ/NPY) are placed above the highest occupied voxel
in each `(VX, VZ)` column. This is tracked via `column_info.top_vy`.

---

## Code References

| Module | Function/Class | Reference |
|--------|---------------|-----------|
| `core.py` | `TerrainProcessor.build_from_npy()` | Ank7r/Ank7r/build_voxel_database.py |
| `core.py` | `astar_26dof()` | Ank7r/Ank7r/aviation 1.ipynb + user-shared Sections 1-2 |
| `core.py` | `build_grids()` cost formula | user-shared code Section 4 |
| `core.py` | `smooth_path()` | user-shared code Section 3 (splprep/splev) |
| `viz.py` | `TerrainScene` floor/background | Ank7r/Ank7r/visualize_voxels(A).py lines 237-291 |
| `viz.py` | `TerrainScene._on_pick()` | Ank7r/Ank7r/visualize_voxels(A).py lines 428-493 |
| `viz.py` | `_add_custom_axes()` | Ank7r/Ank7r/visualize_voxels(A).py lines 332-375 |
| `viz.py` | `_build_point_cloud()` axis swap | Ank7r/Ank7r/visualize_voxels(A).py lines 72-81 |

---

## Known Limitations

1. **DEM coverage gap**: `output_SRTMGL1.tif` top bound is 34.286°N; Kargil terrain
   starts at 34.305°N. Elevation uses VY layer estimate until a matching DEM is downloaded.

2. **HALE UAV**: With `min_vy=40` and the grid only 31 layers tall (`VY` max=30),
   HALE paths will always be in "free airspace" above the grid. A\* will find a
   straight path. This is correct behaviour for 18,000m altitude aircraft.

3. **Fighter speed**: The Su-30MKI at 370m/s is far too fast for voxel-level
   terrain-following. The A\* path is a pre-planned route only, not real-time.

4. **Rasterio required for LULC**: If rasterio is not installed, semantics fall
   back to elevation-based simulation. Install with: `pip install rasterio`
