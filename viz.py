# =============================================================================
# viz.py — Aviation Mission Planner : PyVista Scene Builder
# =============================================================================
# Contains:
#   TerrainScene   — 3D voxel viewer (Screen 2). Style adapted from
#                    Ank7r/Ank7r/visualize_voxels(A).py
#   MissionScene   — Terrain + 3 A* paths + LULC colours (Screen 3)
#   ObstacleScene  — Terrain + threats as spheres (Screen 4)
# =============================================================================
# Code references:
#   [A] Ank7r/Ank7r/visualize_voxels(A).py — scene style, callbacks, colours
#   [B] Ank7r/Ank7r/visualize_voxels(B).py — simpler scene reference
#   [D] user-shared code Section 6           — Plotly scene setup / paths
# =============================================================================

import numpy as np
import pyvista as pv

import config

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def _semantic_rgba(code: int, alpha: float = 1.0):
    return _hex_to_rgb(config.semantic_color(code)) + (alpha,)


# ---------------------------------------------------------------------------
# Shared scene utilities
# ---------------------------------------------------------------------------

def _add_floor(pl, center, span, base_z):
    """
    Semi-transparent ground grid beneath the terrain.
    Reference [A]: visualize_voxels(A).py lines 261-280 — floor plane
    """
    floor = pv.Plane(
        center=(center[0], center[1], base_z),
        direction=(0, 0, 1),
        i_size=span[0] * 1.12,
        j_size=max(span[1] * 1.5, span[0] * 0.18, 20.0),
        i_resolution=24,
        j_resolution=8,
    )
    pl.add_mesh(
        floor,
        color=config.COLORS["floor"],
        opacity=0.50,
        show_edges=True,
        edge_color=config.COLORS["floor_edge"],
        line_width=1.0,
        lighting=False,
        pickable=False,
        name="floor",
    )


def _add_custom_axes(pl, max_bounds, span):
    """
    Coloured XYZ axis indicator in world space (top-right region).
    Reference [A]: visualize_voxels(A).py lines 332-375
    """
    origin    = np.array([
        max_bounds[0] - span[0] * 0.12,
        max_bounds[1] - span[1] * 0.12,
        max_bounds[2] + span[2] * 0.10,
    ])
    axis_size = max(span) * 0.10

    def _ax(start, end, col, cap_name):
        line = pv.Line(start, end)
        pl.add_mesh(line, color=col, line_width=4,
                    render_lines_as_tubes=True, lighting=False,
                    pickable=False, name=f"axis_{cap_name}_line")
        cap = pv.Sphere(radius=axis_size * 0.14, center=end)
        pl.add_mesh(cap, color=col, lighting=False,
                    pickable=False, name=f"axis_{cap_name}_cap")

    _ax(origin, origin + [axis_size, 0, 0], config.COLORS["axis_x"], "x")
    _ax(origin, origin + [0, axis_size, 0], config.COLORS["axis_y"], "y")
    _ax(origin, origin + [0, 0, axis_size], config.COLORS["axis_z"], "z")


def _build_point_cloud(terrain_array: np.ndarray):
    """
    Build PyVista PolyData from terrain array.
    voxel col order: vx, vy, vz, lat, lon, elev_vx, semantic_code

    Axis mapping (same as Ankur's A.py lines 76-81):
      X → vx (east-west / longitude)
      Y → vz (north-south / latitude)
      Z → vy (elevation / height)   ← VY becomes the Z axis for display
    Reference [A]: visualize_voxels(A).py lines 72-81
    """
    vx  = terrain_array[:, 0]
    vy  = terrain_array[:, 1]   # elevation layer
    vz  = terrain_array[:, 2]

    pts = np.column_stack((vx, vz, vy)).astype(float)  # (X=lon, Y=lat, Z=elev)
    cloud = pv.PolyData(pts)
    cloud["height"]        = vy
    cloud["semantic_code"] = terrain_array[:, 6].astype(int)
    return cloud, pts


# =============================================================================
# TERRAIN SCENE  (Screen 2 — Voxel Viewer)
# =============================================================================

class TerrainScene:
    """
    3D voxel terrain viewer embedded in a PyQt5 window via pyvistaqt.QtInteractor.
    Styled after Ank7r/Ank7r/visualize_voxels(A).py.

    Usage:
        scene = TerrainScene(qt_interactor, terrain_array)
        scene.build()
        # user clicks → scene.on_pick(point) fires info_callback
    """

    def __init__(self, plotter, terrain_array: np.ndarray, info_callback=None):
        """
        plotter       : pyvistaqt.QtInteractor instance
        terrain_array : numpy array from DatabaseManager.load_terrain_array()
        info_callback : callable(dict) — called with voxel info on click
        """
        self.pl      = plotter
        self.arr     = terrain_array
        self._info_cb = info_callback

        self.cloud, self.pts = _build_point_cloud(terrain_array)

        self._bounds  = self.pts.min(axis=0), self.pts.max(axis=0)
        self._center  = self.pts.mean(axis=0)
        self._span    = np.maximum(np.ptp(self.pts, axis=0), 1.0)
        self._base_z  = self._bounds[0][2] - max(4.0, self._span[2] * 0.08)

        self._sel_actor   = None
        self._stem_actor  = None
        self._glow_actor  = None
        self._sel_radius  = max(1.2, min(self._span[0], self._span[1]) * 0.016)

    def build(self):
        """Render the full scene. Call once after embedding the plotter."""
        pl = self.pl
        pl.clear()

        # Background gradient
        # Reference [A]: visualize_voxels(A).py lines 237-238
        pl.set_background(config.COLORS["scene_bg_bot"],
                          top=config.COLORS["scene_bg_top"])
        pl.enable_eye_dome_lighting()
        pl.enable_anti_aliasing("fxaa")

        # Floor
        _add_floor(pl, self._center, self._span, self._base_z)

        # Atmosphere glow layer (semi-transparent blue tint)
        # Reference [A]: visualize_voxels(A).py lines 282-291
        pl.add_mesh(
            self.cloud,
            color=config.COLORS["accent"],
            render_points_as_spheres=True,
            point_size=4,
            opacity=0.10,
            lighting=False,
            pickable=False,
            name="terrain_atm",
        )

        # Main terrain — coloured by elevation (gist_earth)
        # Reference [A]: visualize_voxels(A).py lines 293-306
        pl.add_mesh(
            self.cloud,
            scalars="height",
            cmap="gist_earth",
            clim=[float(self.arr[:, 1].min()), float(self.arr[:, 1].max())],
            render_points_as_spheres=True,
            point_size=9.0,
            ambient=0.40,
            diffuse=0.72,
            specular=0.20,
            specular_power=22,
            show_scalar_bar=False,
            name="terrain_main",
        )

        # Bounding box
        # Reference [A]: visualize_voxels(A).py lines 377-382
        pl.add_bounding_box(
            color=config.COLORS["accent_strong"],
            corner_factor=0.07,
            line_width=1.5,
            opacity=0.45,
        )

        # Axis indicators
        _add_custom_axes(pl, self._bounds[1], self._span)

        # Camera position (isometric, slightly elevated)
        # Reference [A]: visualize_voxels(A).py lines 513-521
        c, s = self._center, self._span
        pl.camera_position = [
            (c[0] - s[0] * 1.1, c[1] - max(s[1] * 6.0, 80.0), c[2] + s[2] * 1.0),
            (c[0], c[1], c[2] + s[2] * 0.15),
            (0, 0, 1),
        ]
        pl.camera.zoom(0.95)

        # Enable click-to-select
        # Reference [A]: visualize_voxels(A).py lines 500-506
        try:
            pl.disable_picking()
        except Exception:
            pass

        pl.enable_point_picking(
            callback=self._on_pick,
            show_message=False,
            use_picker=False,
            left_clicking=True,
        )

    def _on_pick(self, point, picker=None):
        """
        Click callback — highlights nearest voxel + fires info_callback.
        Reference [A]: visualize_voxels(A).py lines 428-493 — pick_callback()
        """
        if point is None:
            return

        distances = np.linalg.norm(self.pts - point, axis=1)
        idx       = int(np.argmin(distances))
        sel_pt    = self.pts[idx]

        vx  = int(self.arr[idx, 0])
        vy  = int(self.arr[idx, 1])
        vz  = int(self.arr[idx, 2])
        lat = float(self.arr[idx, 3])
        lon = float(self.arr[idx, 4])
        sem = int(self.arr[idx, 6])

        # Remove old highlight actors
        # Reference [A]: visualize_voxels(A).py lines 446-449
        for actor in (self._sel_actor, self._stem_actor, self._glow_actor):
            if actor is not None:
                try:
                    self.pl.remove_actor(actor, render=False)
                except Exception:
                    pass

        r = self._sel_radius

        # Glow sphere (outer, transparent)
        # Reference [A]: visualize_voxels(A).py lines 452-465
        self._glow_actor = self.pl.add_mesh(
            pv.Sphere(radius=r * 2.1, center=sel_pt),
            color=config.COLORS["selection_glow"],
            opacity=0.32,
            ambient=0.8,
            pickable=False,
            name="sel_glow",
        )

        # Vertical stem from floor to voxel
        # Reference [A]: visualize_voxels(A).py lines 466-476
        self._stem_actor = self.pl.add_mesh(
            pv.Line((sel_pt[0], sel_pt[1], self._base_z), sel_pt),
            color=config.COLORS["selection_stem"],
            line_width=3,
            render_lines_as_tubes=True,
            lighting=False,
            pickable=False,
            name="sel_stem",
        )

        # Solid selection sphere (core)
        # Reference [A]: visualize_voxels(A).py lines 477-487
        self._sel_actor = self.pl.add_mesh(
            pv.Sphere(radius=r, center=sel_pt),
            color=config.COLORS["selection"],
            ambient=0.6,
            diffuse=0.7,
            specular=0.8,
            specular_power=32,
            pickable=False,
            name="sel_core",
        )

        self.pl.render()

        if self._info_cb:
            self._info_cb({
                "idx": idx, "vx": vx, "vy": vy, "vz": vz,
                "lat": lat, "lon": lon,
                "semantic_code": sem,
                "semantic_label": config.semantic_label(sem),
                "elevation_est_m": config.BASE_ELEVATION_M + vy * config.VOXEL_PITCH_M,
            })

    def overlay_semantic_colours(self):
        """
        Re-colour terrain voxels by semantic code instead of elevation.
        Useful for LULC review mode.
        """
        sem_arr = self.arr[:, 6].astype(int)
        colors  = np.array(
            [_hex_to_rgb(config.semantic_color(c)) for c in sem_arr],
            dtype=float
        )
        self.cloud["sem_colors"] = colors
        self.pl.remove_actor("terrain_main")
        self.pl.add_mesh(
            self.cloud,
            scalars="sem_colors",
            rgb=True,
            render_points_as_spheres=True,
            point_size=9.0,
            show_scalar_bar=False,
            name="terrain_main",
        )
        self.pl.render()

    def overlay_elevation_colours(self):
        """Switch back to elevation (gist_earth) colouring."""
        self.pl.remove_actor("terrain_main")
        self.pl.add_mesh(
            self.cloud,
            scalars="height",
            cmap="gist_earth",
            clim=[float(self.arr[:, 1].min()), float(self.arr[:, 1].max())],
            render_points_as_spheres=True,
            point_size=9.0,
            show_scalar_bar=False,
            name="terrain_main",
        )
        self.pl.render()


# =============================================================================
# MISSION SCENE  (Screen 3 — Paths + Threats overview)
# =============================================================================

class MissionScene:
    """
    Shows terrain + 3 A* paths + start/end markers.
    Threat zones shown as coloured semi-transparent spheres.
    """

    def __init__(self, plotter, terrain_array: np.ndarray, info_callback=None):
        self.ts = TerrainScene(plotter, terrain_array, info_callback=info_callback)
        self.pl = plotter
        self.arr = terrain_array

    def build(self):
        self.ts.build()

    def draw_paths(self, path_results: dict,
                   start_vx: tuple, end_vx: tuple):
        """
        Overlay 3 mission-profile paths.
        Reference [D]: user-shared code Section 6 — per-profile Scatter3d
        """
        for profile, res in path_results.items():
            path = res["path"]
            col  = config.MISSION_PROFILES[profile]["color"]
            # Convert path voxel coords to display coords (same axis swap as cloud)
            # Display: X=vx, Y=vz, Z=vy
            disp = np.column_stack((path[:, 0], path[:, 2], path[:, 1]))
            spline = pv.Spline(disp, n_points=300)
            self.pl.add_mesh(
                spline,
                color=col,
                line_width=5,
                render_lines_as_tubes=True,
                pickable=False,
                name=f"path_{profile}",
            )

        # Start marker (plane emoji)
        # s_disp and e_disp are (vx, vz, vy) matching (X, Y, Z) display coords
        s_disp = np.array([[start_vx[0], start_vx[1], start_vx[2]]], dtype=float)
        e_disp = np.array([[end_vx[0],   end_vx[1],   end_vx[2]]],   dtype=float)

        self.pl.add_point_labels(
            s_disp, ["✈️ Start"],
            point_size=5, font_size=28,
            text_color="white", shape_color="#0066cc",
            shape="rounded_rect", always_visible=True,
            name="start_marker"
        )
        
        # Target marker (star emoji)
        self.pl.add_point_labels(
            e_disp, ["⭐ Target"],
            point_size=5, font_size=28,
            text_color="white", shape_color="#cc0000",
            shape="rounded_rect", always_visible=True,
            name="end_marker"
        )
        self.pl.render()

    def draw_threats(self, threats: list, geo_to_disp_fn):
        """
        Render each threat as a coloured transparent sphere.
        geo_to_disp_fn: callable(lat, lon) → (x_display, y_display, z_display)
        """
        for t in threats:
            cfg     = config.THREAT_TYPES.get(t["type_code"],
                                              config.THREAT_TYPES["custom"])
            color   = t.get("color") or cfg["color"]
            opacity = cfg["opacity"]
            radius_vx = t["radius_km"] * 1000 / config.VOXEL_PITCH_M

            cx, cy, cz = geo_to_disp_fn(t["lat"], t["lon"])
            sphere = pv.Sphere(radius=radius_vx,
                               center=(cx, cy, cz),
                               theta_resolution=20,
                               phi_resolution=20)
            self.pl.add_mesh(
                sphere,
                color=color,
                opacity=opacity,
                lighting=True,
                pickable=False,
                name=f"threat_{t['id']}",
            )

        self.pl.render()

    def draw_semantic_obstacles(self, column_info: list, geo_to_disp_fn):
        """
        Highlight columns whose semantic code is an obstacle (e.g. river=80).

        PERFORMANCE FIX: Batch all obstacle voxels of the same semantic type
        into a single PolyData instead of one add_mesh() call per column.
        Previously caused 3,031+ individual add_mesh() calls → UI freeze.
        Now: one add_mesh() per unique semantic type (max 2-3 types).
        """
        # Group obstacle column positions by semantic code
        pts_by_sem = {}   # sem_code → list of [cx, cy, cz]
        for col in column_info:
            sem = col["semantic_code"]
            if not config.SEMANTIC_CODES.get(sem, {}).get("is_obstacle", False):
                continue
            cx, cy, _ = geo_to_disp_fn(col["lat"], col["lon"])
            cz = float(col["top_vy"]) + 1.5
            pts_by_sem.setdefault(sem, []).append([cx, cy, cz])

        # One add_mesh per semantic type
        for sem, pts in pts_by_sem.items():
            pts_arr = np.array(pts, dtype=float)
            cloud   = pv.PolyData(pts_arr)
            self.pl.add_mesh(
                cloud,
                color=config.semantic_color(sem),
                render_points_as_spheres=True,
                point_size=8.0,
                opacity=0.75,
                lighting=False,
                pickable=False,
                name=f"sem_obstacles_{sem}",
            )

        if pts_by_sem:
            self.pl.render()


# =============================================================================
# OBSTACLE SCENE  (Screen 4 — Obstacle Painter)
# =============================================================================

class ObstacleScene:
    """
    Same as TerrainScene but focused on the obstacle placement workflow.
    Shows a preview sphere as the user hovers before placing.
    """

    def __init__(self, plotter, terrain_array: np.ndarray, info_callback=None):
        self.ts = TerrainScene(plotter, terrain_array, info_callback=info_callback)
        self.pl = plotter
        self._preview_actor = None

    def build(self):
        self.ts.build()

    def refresh_threats(self, threats: list, geo_to_disp_fn):
        """Re-draw all threat spheres (called after add/remove)."""
        # Remove old threat actors
        for t in threats:
            try:
                self.pl.remove_actor(f"threat_{t['id']}", render=False)
            except Exception:
                pass
                
        # Draw threats
        for t in threats:
            cfg     = config.THREAT_TYPES.get(t["type_code"], config.THREAT_TYPES["custom"])
            color   = t.get("color") or cfg["color"]
            opacity = cfg["opacity"]
            radius_vx = t["radius_km"] * 1000 / config.VOXEL_PITCH_M

            cx, cy, cz = geo_to_disp_fn(t["lat"], t["lon"])
            sphere = pv.Sphere(radius=radius_vx, center=(cx, cy, cz),
                               theta_resolution=20, phi_resolution=20)
            self.pl.add_mesh(
                sphere,
                color=color,
                opacity=opacity,
                lighting=True,
                pickable=False,
                name=f"threat_{t['id']}",
            )
            
        self.pl.render()

    def show_preview(self, cx, cy, cz, radius_vx: float, color: str):
        """Show a translucent preview sphere at a proposed threat location."""
        if self._preview_actor is not None:
            try:
                self.pl.remove_actor(self._preview_actor, render=False)
            except Exception:
                pass
        sphere = pv.Sphere(radius=radius_vx, center=(cx, cy, cz))
        self._preview_actor = self.pl.add_mesh(
            sphere,
            color=color,
            opacity=0.18,
            pickable=False,
            name="preview_threat",
        )
        self.pl.render()

    def clear_preview(self):
        if self._preview_actor is not None:
            try:
                self.pl.remove_actor(self._preview_actor)
            except Exception:
                pass
            self._preview_actor = None
