# Aviation Tactical Mission Planner

3D terrain-based aviation path planning system built for the Kargil region.
Uses real GIS data (DEM + ESA WorldCover LULC) and Ankur's voxelized terrain
to compute 3-profile A\* paths with threat/obstacle avoidance.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the application
python app.py
```

---

## How to Build the Terrain (First Run)

1. Launch `python app.py`
2. **Screen 1 — Data Setup:**
   - The `.npy` field defaults to Ankur's `voxel_database.npy` — leave it as is
   - The LULC `.tif` is auto-detected if `ESA_WorldCover_10m_2021_v200_N33E075_Map.tif`
     is in the same folder (it is)
   - Click **Build Terrain Database**
   - Wait ~30–90 seconds for LULC sampling and SQLite build
3. Click **Next →** to go to the 3D viewer

---

## Screen Flow

```
[1. Data Setup] → [2. Terrain View] → [3. Mission Plan] → [4. Obstacles]
    ← Back          ← Back              ← Back
```

| Screen | What you can do |
|--------|----------------|
| 1 — Data Setup | Load files, build SQLite database |
| 2 — Terrain View | Inspect voxels in 3D, switch elevation/LULC colour mode |
| 3 — Mission Plan | Select aircraft, run A\* for 3 profiles, see paths |
| 4 — Obstacles | Place radar/SAM/infantry threats, save scenario |

---

## Data Files Required

| File | Description | Where to get |
|------|-------------|-------------|
| `voxel_database.npy` | Ankur's pre-built terrain voxels | `D:\Ank7r\Ank7r\` |
| `ESA_WorldCover_10m_2021_v200_N33E075_Map.tif` | LULC semantics | Already in folder |
| `output_SRTMGL1.tif` | DEM elevation (not used yet — area mismatch) | In folder |

> The DEM does not cover our terrain area (top bound is 34.286°N, Kargil starts at 34.305°N).
> Elevation is approximated from VY voxel layer. Swap in a corrected DEM when available.

---

## Project Structure

```
Aviation_shraddha/
├── app.py           Main PyQt5 application (4 screens)
├── config.py        All constants (aircraft, semantics, threats, colours)
├── core.py          Backend (database, terrain processor, A*, threats)
├── viz.py           PyVista 3D scene builder
├── requirements.txt Python dependencies
├── README.md        This file
├── TECHNICAL.md     Architecture and algorithm details
└── data/
    └── mission_data.db   SQLite database (auto-created on first build)
```

---

## Aircraft Supported

| Aircraft | Min Alt | Max Alt | Nav Alt |
|----------|---------|---------|---------|
| Micro / Tactical UAV | 0.5 m | 200 m | 30 m |
| MALE UAV (Heron / Rustom-II) | 250 m | 15,240 m | 6,000 m |
| HALE UAV (Global Hawk) | 9,000 m | 18,288 m | 18,000 m |
| Attack Helicopter (Rudra) | 2 m | 6,500 m | 50 m |
| Fighter — Strike Mode (Su-30MKI) | 60 m | 17,300 m | 100 m |
| Cargo / Transport UAV | 0 m | 9,000 m | 3,000 m |

---

## Land Cover Codes (ESA WorldCover)

Real integer pixel values stored in the LULC `.tif` file:

| Code | Label | A\* Cost |
|------|-------|---------|
| 10 | Tree Cover / Forest | 2.0× |
| 20 | Shrubland | 1.3× |
| 30 | Grassland | 1.1× |
| 50 | Built-up / Urban | 2.5× |
| 60 | Bare Rock (Kargil dominant) | 1.0× |
| 70 | Snow and Ice | 1.5× |
| 80 | River / Water Body | 3.0× |
