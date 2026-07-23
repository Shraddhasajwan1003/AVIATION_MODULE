# =============================================================================
# config.py — Aviation Mission Planner : All Project Constants
# =============================================================================
# This file is read-only at runtime. Nothing here changes during execution.
# All other modules import from here. Do NOT import from core/viz/app here.
# =============================================================================

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------

PROJECT_ROOT  = Path(__file__).parent
DATA_DIR      = PROJECT_ROOT / "data"
DB_PATH       = DATA_DIR / "mission_data.db"

# Default terrain source — Ankur's pre-built voxel database
# Reference: Ank7r/Ank7r/build_voxel_database.py (Approach A)
ANKUR_NPY_DEFAULT = Path(r"D:\Ank7r\Ank7r\voxel_database.npy")

# Kargil geographic bounds (from Ankur's build scripts)
# Reference: Ank7r/Ank7r/build_voxel_database.py lines 16-20
GEO_WEST  = 75.4960468748405
GEO_EAST  = 76.11528125686067
GEO_SOUTH = 34.305143853572
GEO_NORTH = 34.67135855078812

# Voxel scale estimate for Kargil terrain
# Ankur used pitch=150m in build_voxel_database.py
# VY=0 → ~3000m MSL, each VY step ≈ 150m
VOXEL_PITCH_M     = 150      # metres per voxel edge (Ankur's pitch)
BASE_ELEVATION_M  = 3000     # approx MSL at VY=0 for Kargil peaks
INFLATION_RADIUS  = 4        # voxel units for obstacle safety margin (high padding)
                              # Reference: Ank7r/Ank7r/aviation 1.ipynb Section 3

# ---------------------------------------------------------------------------
# AIRCRAFT PROFILES
# Data sourced from: Boeing, GA-ASI, US AF fact sheets, HAL specs
# Altitude values in metres (AGL unless noted)
# ---------------------------------------------------------------------------

AIRCRAFT = {
    "Micro / Tactical UAV": {
        "description": "Black Hornet class — indoor/outdoor short-range ISR",
        "min_alt_m":   0.5,
        "max_alt_m":   200,
        "nav_alt_m":   30,
        "speed_ms":    15,
        "min_vy":      0,
        "max_vy":      1,       # stays near terrain surface
    },
    "MALE UAV (Heron / Rustom-II)": {
        "description": "Medium Altitude Long Endurance — long-range surveillance",
        "min_alt_m":   250,
        "max_alt_m":   15240,
        "nav_alt_m":   6000,
        "speed_ms":    100,
        "min_vy":      2,
        "max_vy":      80,
    },
    "HALE UAV (Global Hawk)": {
        "description": "High Altitude Long Endurance — strategic ISR above weather",
        "min_alt_m":   9000,
        "max_alt_m":   18288,
        "nav_alt_m":   18000,
        "speed_ms":    165,
        "min_vy":      40,
        "max_vy":      102,
    },
    "Attack Helicopter (Rudra / Apache)": {
        "description": "Nap-of-Earth capable — terrain-hugging attack platform",
        "min_alt_m":   2,
        "max_alt_m":   6500,
        "nav_alt_m":   50,
        "speed_ms":    50,
        "min_vy":      0,
        "max_vy":      23,
    },
    "Fighter — Strike Mode (Su-30MKI)": {
        "description": "Terrain-following low-level strike — pre-planned paths only",
        "min_alt_m":   60,
        "max_alt_m":   17300,
        "nav_alt_m":   100,
        "speed_ms":    370,
        "min_vy":      0,
        "max_vy":      95,
    },
    "Cargo / Transport UAV": {
        "description": "Fixed-wing VTOL cargo — medium altitude logistics",
        "min_alt_m":   0,
        "max_alt_m":   9000,
        "nav_alt_m":   3000,
        "speed_ms":    55,
        "min_vy":      0,
        "max_vy":      40,
    },
}

# ---------------------------------------------------------------------------
# ESA WORLDCOVER LULC SEMANTIC CODES
# Official ESA WorldCover 2021 classification — real pixel integer values
# These codes are ACTUALLY stored in the LULC .tif file as pixel values.
# Reference: https://esa-worldcover.org/en/data-access
# ---------------------------------------------------------------------------

SEMANTIC_CODES = {
    10:  {"label": "Tree Cover / Forest",   "color": "#2d6a2d", "cost_mult": 2.0,  "is_obstacle": False},
    20:  {"label": "Shrubland",             "color": "#8b6914", "cost_mult": 1.3,  "is_obstacle": False},
    30:  {"label": "Grassland",             "color": "#a8c040", "cost_mult": 1.1,  "is_obstacle": False},
    40:  {"label": "Cropland",              "color": "#f5e642", "cost_mult": 1.2,  "is_obstacle": False},
    50:  {"label": "Built-up / Urban",      "color": "#e05050", "cost_mult": 2.5,  "is_obstacle": False},
    60:  {"label": "Bare Rock / Sparse",    "color": "#b0a090", "cost_mult": 1.0,  "is_obstacle": False},
    70:  {"label": "Snow and Ice",          "color": "#ddeeff", "cost_mult": 1.5,  "is_obstacle": False},
    80:  {"label": "River / Water Body",    "color": "#4488ff", "cost_mult": 3.0,  "is_obstacle": True},
    90:  {"label": "Herbaceous Wetland",    "color": "#70a0b0", "cost_mult": 2.0,  "is_obstacle": False},
    100: {"label": "Moss / Lichen",         "color": "#90b090", "cost_mult": 1.2,  "is_obstacle": False},
    0:   {"label": "Unknown / No Data",     "color": "#555555", "cost_mult": 1.0,  "is_obstacle": False},
}

def semantic_label(code: int) -> str:
    return SEMANTIC_CODES.get(code, SEMANTIC_CODES[0])["label"]

def semantic_color(code: int) -> str:
    return SEMANTIC_CODES.get(code, SEMANTIC_CODES[0])["color"]

def semantic_cost(code: int) -> float:
    return SEMANTIC_CODES.get(code, SEMANTIC_CODES[0])["cost_mult"]

# ---------------------------------------------------------------------------
# THREAT / OBSTACLE TYPES
# ---------------------------------------------------------------------------

THREAT_TYPES = {
    "radar": {
        "label":              "Ground Radar",
        "default_radius_km":  3.0,
        "default_alt_ceil_m": 5000,
        "cost_add":           150.0,
        "color":              "#ff8800",
        "opacity":            0.30,
    },
    "sam": {
        "label":              "SAM System",
        "default_radius_km":  8.0,
        "default_alt_ceil_m": 20000,
        "cost_add":           300.0,
        "color":              "#ff2222",
        "opacity":            0.25,
    },
    "infantry": {
        "label":              "Infantry Unit",
        "default_radius_km":  0.5,
        "default_alt_ceil_m": 300,
        "cost_add":           50.0,
        "color":              "#ffdd00",
        "opacity":            0.40,
    },
    "artillery": {
        "label":              "Artillery",
        "default_radius_km":  5.0,
        "default_alt_ceil_m": 3000,
        "cost_add":           200.0,
        "color":              "#ff5500",
        "opacity":            0.28,
    },
    "ew": {
        "label":              "Electronic Warfare",
        "default_radius_km":  4.0,
        "default_alt_ceil_m": 15000,
        "cost_add":           120.0,
        "color":              "#aa44ff",
        "opacity":            0.25,
    },
    "custom": {
        "label":              "Custom Zone",
        "default_radius_km":  2.0,
        "default_alt_ceil_m": 5000,
        "cost_add":           100.0,
        "color":              "#888888",
        "opacity":            0.25,
    },
}

# ---------------------------------------------------------------------------
# MISSION PROFILES
# Reference: user-shared code Sections 1-6 (safety_weight parameter)
# Also from: Ank7r/Ank7r/aviation 1.ipynb — dual path solver
# ---------------------------------------------------------------------------

MISSION_PROFILES = {
    "Tactical": {
        "safety_weight":   1.5,
        "semantic_weight": 0.5,
        "threat_weight":   0.3,    # ignores most threats — speed priority
        "color":           "#FF3366",
        "description":     "Speed priority. Accepts terrain-adjacent and threat-adjacent routing.",
    },
    "Balanced": {
        "safety_weight":   10.0,
        "semantic_weight": 2.0,
        "threat_weight":   5.0,
        "color":           "#33CCFF",
        "description":     "Balanced between safety and efficiency.",
    },
    "Safest": {
        "safety_weight":   50.0,
        "semantic_weight": 8.0,
        "threat_weight":   25.0,   # aggressively avoids all threats
        "color":           "#33FF66",
        "description":     "Maximum avoidance. Longest path, lowest risk.",
    },
}

# ---------------------------------------------------------------------------
# UI COLORS (dark professional theme)
# ---------------------------------------------------------------------------

COLORS = {
    "bg_main":        "#1a1a2e",
    "bg_panel":       "#16213e",
    "bg_panel_alt":   "#0f3460",
    "text_primary":   "#e0e0e0",
    "text_secondary": "#a0a8b0",
    "accent":         "#4fc3f7",
    "accent_strong":  "#0288d1",
    "success":        "#66bb6a",
    "warning":        "#ffa726",
    "danger":         "#ef5350",
    "border":         "#2a3a5a",
    "scene_bg_bot":   "#0a0e1c",
    "scene_bg_top":   "#1a2332",
    "floor":          "#0a1420",
    "floor_edge":     "#1f3a5c",
    "corridor":       "#00c9e7",
    "axis_x":         "#ff6b6b",
    "axis_y":         "#51cf66",
    "axis_z":         "#4dabf7",
    "selection":      "#ff3366",
    "selection_glow": "#ff6b8f",
    "selection_stem": "#ff99b0",
}
