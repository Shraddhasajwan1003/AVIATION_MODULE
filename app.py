# =============================================================================
# app.py — Aviation Mission Planner : PyQt5 Desktop Application
# =============================================================================
# 4-screen wizard flow:
#   Screen 1  DataSetupScreen   — Load files, build SQLite database
#   Screen 2  TerrainViewScreen — Voxel terrain viewer (Ankur-style)
#   Screen 3  MissionScreen     — A* pathfinding + LULC obstacles + threats
#   Screen 4  ObstacleScreen    — Place custom threats / obstacles
#
# Run: python app.py
# =============================================================================

import sys
import os
import logging
import threading
import numpy as np
from pathlib import Path

# ── Silence VTK render-context warnings ─────────────────────────────────────
# "wglMakeCurrent failed" (code 6) are harmless: they occur when the OpenGL
# context is temporarily unavailable while a background thread runs A*.
# They do NOT indicate a bug or data loss — VTK recovers automatically.
logging.getLogger().addFilter(
    type("VTKFilter", (logging.Filter,), {
        "filter": staticmethod(lambda r: "wglMakeCurrent" not in r.getMessage()
                               and "vtkWin32" not in r.getMessage())
    })()
)

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QStackedWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QRadioButton,
    QButtonGroup, QGroupBox, QFileDialog, QProgressBar,
    QListWidget, QListWidgetItem, QSplitter, QFrame,
    QDoubleSpinBox, QSpinBox, QTextEdit, QScrollArea,
    QSizePolicy, QMessageBox, QSlider
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui  import QPalette, QColor, QFont

try:
    from pyvistaqt import QtInteractor
    PYVISTA_QT = True
except ImportError:
    PYVISTA_QT = False
    print("[WARN] pyvistaqt not installed — 3D views disabled. pip install pyvistaqt")

import config
import core
import viz


# =============================================================================
# STYLESHEET  (dark professional theme — not over-designed)
# =============================================================================

QSS = f"""
QMainWindow, QWidget {{
    background-color: {config.COLORS['bg_main']};
    color: {config.COLORS['text_primary']};
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 13px;
}}
QGroupBox {{
    border: 1px solid {config.COLORS['border']};
    border-radius: 4px;
    margin-top: 10px;
    padding: 8px;
    font-weight: bold;
    color: {config.COLORS['accent']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}}
QPushButton {{
    background-color: {config.COLORS['bg_panel_alt']};
    color: {config.COLORS['text_primary']};
    border: 1px solid {config.COLORS['border']};
    border-radius: 4px;
    padding: 6px 14px;
    min-height: 28px;
}}
QPushButton:hover {{
    background-color: {config.COLORS['accent_strong']};
    border-color: {config.COLORS['accent']};
}}
QPushButton:disabled {{
    color: #555;
    border-color: #333;
    background-color: #1a1a1a;
}}
QPushButton#btn_primary {{
    background-color: {config.COLORS['accent_strong']};
    font-weight: bold;
}}
QPushButton#btn_danger {{
    background-color: #7b0000;
}}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{
    background-color: {config.COLORS['bg_panel']};
    border: 1px solid {config.COLORS['border']};
    border-radius: 3px;
    padding: 4px 8px;
    color: {config.COLORS['text_primary']};
    min-height: 26px;
}}
QComboBox QAbstractItemView {{
    background-color: {config.COLORS['bg_panel']};
    selection-background-color: {config.COLORS['accent_strong']};
}}
QProgressBar {{
    border: 1px solid {config.COLORS['border']};
    border-radius: 3px;
    background-color: {config.COLORS['bg_panel']};
    text-align: center;
    color: white;
}}
QProgressBar::chunk {{
    background-color: {config.COLORS['accent_strong']};
    border-radius: 3px;
}}
QListWidget {{
    background-color: {config.COLORS['bg_panel']};
    border: 1px solid {config.COLORS['border']};
    border-radius: 3px;
}}
QListWidget::item:selected {{
    background-color: {config.COLORS['accent_strong']};
}}
QTextEdit {{
    background-color: {config.COLORS['bg_panel']};
    border: 1px solid {config.COLORS['border']};
    border-radius: 3px;
    font-family: "Courier New", monospace;
    font-size: 11px;
}}
QLabel#section_title {{
    color: {config.COLORS['accent']};
    font-size: 11px;
    font-weight: bold;
}}
QLabel#stat_value {{
    color: {config.COLORS['text_primary']};
    font-size: 12px;
}}
QFrame#separator {{
    background-color: {config.COLORS['border']};
    max-height: 1px;
    min-height: 1px;
}}
QRadioButton {{
    spacing: 8px;
}}
QRadioButton::indicator:checked {{
    background-color: {config.COLORS['accent']};
    border: 2px solid {config.COLORS['accent']};
    border-radius: 6px;
}}
"""

# =============================================================================
# WORKER THREAD (for database build — keeps UI responsive)
# =============================================================================

class BuildWorker(QThread):
    progress = pyqtSignal(str, int)
    finished = pyqtSignal(bool, str)

    def __init__(self, src_type, src_path, lulc_path, db_manager):
        super().__init__()
        self.src_type  = src_type
        self.src_path  = src_path
        self.lulc_path = lulc_path
        self.db        = db_manager

    def run(self):
        try:
            def cb(msg, pct):
                self.progress.emit(msg, pct)

            proc = core.TerrainProcessor(self.db, progress_cb=cb)
            
            if self.src_type == "NPY":
                proc.build_from_npy(self.src_path, self.lulc_path)
            elif self.src_type == "OBJ":
                proc.build_from_obj(self.src_path, 150, self.lulc_path)
            elif self.src_type == "TIF":
                proc.build_from_tif(self.src_path, 150, self.lulc_path)
            else:
                raise ValueError(f"Unknown source type: {self.src_type}")
                
            self.finished.emit(True, "Database built successfully.")
        except Exception as e:
            self.finished.emit(False, str(e))


class ColumnLoadWorker(QThread):
    """
    Loads column_info from SQLite in a background thread.
    Emits result so the UI thread can draw obstacles without freezing.
    Fixes: screen-switch freeze caused by 30,130-row DB query on main thread.
    """
    finished = pyqtSignal(list)

    def __init__(self, db_manager):
        super().__init__()
        self.db = db_manager

    def run(self):
        try:
            col_info = self.db.load_column_info()
            self.finished.emit(col_info)
        except Exception:
            self.finished.emit([])


# =============================================================================
# NAVIGATION BAR
# =============================================================================

class NavBar(QWidget):
    """Top navigation showing which screen is active."""

    STEPS = ["1. Data Setup", "2. Terrain View", "3. Obstacles", "4. Mission Plan"]

    def __init__(self):
        super().__init__()
        self.setFixedHeight(44)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 4, 16, 4)
        layout.setSpacing(4)

        self._labels = []
        for i, step in enumerate(self.STEPS):
            lbl = QLabel(step)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFixedHeight(32)
            lbl.setStyleSheet(
                f"background:{config.COLORS['bg_panel']};"
                f"border:1px solid {config.COLORS['border']};"
                f"border-radius:3px; padding:2px 10px;"
                f"color:{config.COLORS['text_secondary']}; font-size:12px;"
            )
            self._labels.append(lbl)
            layout.addWidget(lbl)

        self.set_active(0)

    def set_active(self, idx: int):
        for i, lbl in enumerate(self._labels):
            if i == idx:
                lbl.setStyleSheet(
                    f"background:{config.COLORS['accent_strong']};"
                    f"border:1px solid {config.COLORS['accent']};"
                    f"border-radius:3px; padding:2px 10px;"
                    f"color:white; font-size:12px; font-weight:bold;"
                )
            elif i < idx:
                lbl.setStyleSheet(
                    f"background:{config.COLORS['bg_panel_alt']};"
                    f"border:1px solid {config.COLORS['accent']};"
                    f"border-radius:3px; padding:2px 10px;"
                    f"color:{config.COLORS['accent']}; font-size:12px;"
                )
            else:
                lbl.setStyleSheet(
                    f"background:{config.COLORS['bg_panel']};"
                    f"border:1px solid {config.COLORS['border']};"
                    f"border-radius:3px; padding:2px 10px;"
                    f"color:{config.COLORS['text_secondary']}; font-size:12px;"
                )


# =============================================================================
# SCREEN 1 — DATA SETUP
# =============================================================================

class DataSetupScreen(QWidget):
    ready = pyqtSignal()   # emitted when database is built

    def __init__(self, db_manager: core.DatabaseManager):
        super().__init__()
        self.db       = db_manager
        self._worker  = None

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(32, 24, 32, 24)

        # Title
        title = QLabel("Data Setup — Build Terrain Database")
        title.setStyleSheet(f"font-size:18px; font-weight:bold; "
                            f"color:{config.COLORS['accent']}; margin-bottom:8px;")
        layout.addWidget(title)

        # --- Map Database Management ---
        db_grp = QGroupBox("Map Database Management")
        dl = QGridLayout(db_grp)
        
        dl.addWidget(QLabel("Active Map / Save As:"), 0, 0)
        self.db_cb = QComboBox()
        self.db_cb.setEditable(True)
        # populate with existing .db files
        if config.DATA_DIR.exists():
            for f in config.DATA_DIR.glob("*.db"):
                self.db_cb.addItem(f.name)
        if self.db.db_name not in [self.db_cb.itemText(i) for i in range(self.db_cb.count())]:
            self.db_cb.addItem(self.db.db_name)
        self.db_cb.setCurrentText(self.db.db_name)
        dl.addWidget(self.db_cb, 0, 1)
        
        btn_load = QPushButton("Load Selected Map")
        btn_load.clicked.connect(self._load_selected_map)
        dl.addWidget(btn_load, 0, 2)
        
        note_db = QLabel("Select an existing map to load instantly, or type a new name (e.g. map2.db) and click Build below.")
        note_db.setStyleSheet(f"color:{config.COLORS['text_secondary']}; font-size:11px;")
        dl.addWidget(note_db, 1, 0, 1, 3)

        layout.addWidget(db_grp)

        # --- Terrain Source ---
        terrain_grp = QGroupBox("Terrain Source")
        tl = QGridLayout(terrain_grp)

        tl.addWidget(QLabel("Format:"), 0, 0)
        self.src_type_cb = QComboBox()
        self.src_type_cb.addItems([
            "Pre-built Voxel Array (.npy)", 
            "3D Mesh (.obj)", 
            "Digital Elevation Model (.tif)"
        ])
        self.src_type_cb.currentIndexChanged.connect(self._on_src_type_changed)
        tl.addWidget(self.src_type_cb, 0, 1)
        
        self.lbl_src_file = QLabel("File Path:")
        tl.addWidget(self.lbl_src_file, 1, 0)
        
        self.src_edit = QLineEdit(str(config.ANKUR_NPY_DEFAULT))
        tl.addWidget(self.src_edit, 1, 1)
        
        btn_src = QPushButton("Browse")
        btn_src.clicked.connect(self._browse_src)
        tl.addWidget(btn_src, 1, 2)

        self.note = QLabel("Default: Ankur's voxel_database.npy (89,204 voxels, Kargil terrain)")
        self.note.setStyleSheet(f"color:{config.COLORS['text_secondary']}; font-size:11px;")
        tl.addWidget(self.note, 2, 0, 1, 3)

        layout.addWidget(terrain_grp)

        # --- LULC File ---
        lulc_grp = QGroupBox("Land Cover (LULC) — ESA WorldCover .tif")
        ll = QGridLayout(lulc_grp)

        ll.addWidget(QLabel("LULC .tif file:"), 0, 0)
        self.lulc_edit = QLineEdit()
        # Auto-detect if file exists in project folder
        _default_lulc = str(
            Path(__file__).parent / "ESA_WorldCover_10m_2021_v200_N33E075_Map.tif"
        )
        if Path(_default_lulc).exists():
            self.lulc_edit.setText(_default_lulc)
        ll.addWidget(self.lulc_edit, 0, 1)
        btn_lulc = QPushButton("Browse")
        btn_lulc.clicked.connect(self._browse_lulc)
        ll.addWidget(btn_lulc, 0, 2)

        note2 = QLabel("Optional. Adds forest/river/snow semantic labels to voxels.\n"
                       "If not provided, semantics are estimated from elevation.")
        note2.setStyleSheet(f"color:{config.COLORS['text_secondary']}; font-size:11px;")
        ll.addWidget(note2, 1, 0, 1, 3)

        layout.addWidget(lulc_grp)



        # --- Build Button + Progress ---
        self.btn_build = QPushButton("Build Terrain Database")
        self.btn_build.setObjectName("btn_primary")
        self.btn_build.setFixedHeight(38)
        self.btn_build.clicked.connect(self._start_build)
        layout.addWidget(self.btn_build)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.status_lbl = QLabel("Ready.")
        self.status_lbl.setStyleSheet(f"color:{config.COLORS['text_secondary']};")
        layout.addWidget(self.status_lbl)

        layout.addStretch()

        # Check if already built
        if self.db.is_built():
            self._set_built_state()

    def _on_src_type_changed(self):
        idx = self.src_type_cb.currentIndex()
        if idx == 0:
            self.lbl_src_file.setText("NPY File:")
            self.src_edit.setText(str(config.ANKUR_NPY_DEFAULT))
            self.note.setText("Default: Ankur's voxel_database.npy (89,204 voxels, Kargil terrain)")
        elif idx == 1:
            self.lbl_src_file.setText("OBJ File:")
            self.src_edit.clear()
            self.note.setText("Requires a 3D Mesh (.obj). Requires 'trimesh' library.")
            self.note.setText("Requires a 3D Mesh (.obj). Requires 'trimesh' library.")
        elif idx == 2:
            self.lbl_src_file.setText("DEM TIF File:")
            self.src_edit.clear()
            self.note.setText("Requires a standard 1-band elevation GeoTIFF. Requires 'rasterio' library.")

    def _browse_src(self):
        idx = self.src_type_cb.currentIndex()
        if idx == 0:
            filt = "NumPy Files (*.npy)"
        elif idx == 1:
            filt = "OBJ Files (*.obj)"
        else:
            filt = "GeoTIFF Files (*.tif *.tiff)"
            
        path, _ = QFileDialog.getOpenFileName(self, "Select Terrain Source File", "", filt)
        if path:
            self.src_edit.setText(path)

    def _browse_lulc(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select LULC GeoTIFF", "", "GeoTIFF Files (*.tif *.tiff)"
        )
        if path:
            self.lulc_edit.setText(path)

    def _start_build(self):
        src_path  = self.src_edit.text().strip()
        lulc_path = self.lulc_edit.text().strip() or None

        if not src_path or not Path(src_path).exists():
            QMessageBox.warning(self, "Missing File",
                                "Please provide a valid path for the terrain source file.")
            return

        idx = self.src_type_cb.currentIndex()
        if idx == 0:
            src_type = "NPY"
        elif idx == 1:
            src_type = "OBJ"
        else:
            src_type = "TIF"

        db_name = self.db_cb.currentText().strip()
        if not db_name:
            db_name = "voxel_database.db"
        if not db_name.endswith(".db"):
            db_name += ".db"
        
        self.db.switch_database(db_name)

        self.btn_build.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_lbl.setText("Building...")

        self._worker = BuildWorker(src_type, src_path, lulc_path, self.db)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_done)
        self._worker.start()

    def _on_progress(self, msg: str, pct: int):
        self.progress_bar.setValue(pct)
        self.status_lbl.setText(msg)

    def _load_selected_map(self):
        db_name = self.db_cb.currentText().strip()
        if not db_name: return
        if not db_name.endswith(".db"): db_name += ".db"
        
        self.db.switch_database(db_name)
        if self.db.is_built():
            self._set_built_state()
            self.ready.emit()
        else:
            QMessageBox.warning(self, "Map Not Built", f"Database '{db_name}' is empty. Please select a terrain source and click Build.")

    def _on_done(self, ok: bool, msg: str):
        if ok:
            self._set_built_state()
            self.ready.emit()
        else:
            self.status_lbl.setText(f"Error: {msg}")
            self.btn_build.setEnabled(True)
            QMessageBox.critical(self, "Build Failed", msg)

    def _set_built_state(self):
        stats = self.db.get_stats()
        self.progress_bar.setValue(100)
        self.status_lbl.setText(
            f"Database ready — {stats['total_voxels']:,} voxels "
            f"| Grid {stats['grid_max']}"
        )
        self.btn_build.setText("Rebuild Database")
        self.btn_build.setEnabled(True)


# =============================================================================
# SCREEN 2 — TERRAIN VIEWER
# =============================================================================

class TerrainViewScreen(QWidget):

    def __init__(self, db_manager: core.DatabaseManager):
        super().__init__()
        self.db = db_manager
        self._terrain_arr = None
        self._scene       = None

        h_split = QSplitter(Qt.Horizontal, self)
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(h_split)

        # --- Left info panel ---
        left = QWidget()
        left.setFixedWidth(290)
        left.setStyleSheet(f"background:{config.COLORS['bg_panel']};")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(10, 10, 10, 10)
        lv.setSpacing(6)

        # Title
        t = QLabel("VOXEL TERRAIN INSPECTOR")
        t.setStyleSheet(f"color:{config.COLORS['accent_strong']}; font-weight:bold;"
                        f"font-size:13px;")
        lv.addWidget(t)
        lv.addWidget(self._separator())

        # Dataset info block
        self._info_box = QTextEdit()
        self._info_box.setReadOnly(True)
        self._info_box.setFixedHeight(180)
        lv.addWidget(self._info_box)
        lv.addWidget(self._separator())

        # Selected voxel block
        lv.addWidget(QLabel("SELECTED VOXEL", objectName="section_title"))
        self._voxel_box = QTextEdit()
        self._voxel_box.setReadOnly(True)
        self._voxel_box.setFixedHeight(160)
        self._voxel_box.setPlainText("Click any voxel on the terrain\nto inspect its properties.")
        lv.addWidget(self._voxel_box)
        lv.addWidget(self._separator())

        # Colour mode toggle
        lv.addWidget(QLabel("COLOUR MODE", objectName="section_title"))
        btn_elev = QPushButton("Elevation (gist_earth)")
        btn_sem  = QPushButton("Land Cover (LULC)")
        btn_elev.clicked.connect(self._mode_elevation)
        btn_sem.clicked.connect(self._mode_semantic)
        lv.addWidget(btn_elev)
        lv.addWidget(btn_sem)
        lv.addWidget(self._separator())

        # Controls guide
        controls = QLabel(
            "Left drag   Rotate\n"
            "Right drag  Pan\n"
            "Scroll      Zoom\n"
            "Left click  Select voxel"
        )
        controls.setStyleSheet(
            f"color:{config.COLORS['text_secondary']}; font-size:11px;"
            f"font-family:'Courier New',monospace;"
        )
        lv.addWidget(controls)
        lv.addStretch()

        h_split.addWidget(left)

        # --- Right PyVista viewport ---
        if PYVISTA_QT:
            self.plotter = QtInteractor(self)
            h_split.addWidget(self.plotter)
        else:
            ph = QLabel("[3D View — install pyvistaqt]")
            ph.setAlignment(Qt.AlignCenter)
            h_split.addWidget(ph)
            self.plotter = None

        h_split.setSizes([290, 900])

    def _separator(self):
        f = QFrame()
        f.setObjectName("separator")
        return f

    def load_and_render(self):
        """Load terrain from DB and build 3D scene."""
        self._terrain_arr = self.db.load_terrain_array()
        if self._terrain_arr is None:
            QMessageBox.warning(self, "No Data", "Database is empty. Build it first.")
            return

        self._update_info_panel()

        if self.plotter:
            self._scene = viz.TerrainScene(
                self.plotter, self._terrain_arr,
                info_callback=self._on_voxel_selected
            )
            self._scene.build()

    def _update_info_panel(self):
        stats = self.db.get_stats()
        arr   = self._terrain_arr
        gx, gy, gz = stats["grid_max"]

        sem_dist = stats["semantic_dist"]
        sem_lines = "\n".join(
            f"  {config.semantic_label(int(k))[:18]:<18}: {v:>7,}"
            for k, v in sorted(sem_dist.items())
        )

        text = (
            f"File       Active Terrain Database\n"
            f"Voxels     {stats['total_voxels']:,}\n"
            f"Grid       {gx} x {gy} x {gz}\n"
            f"Lat        {arr[:,3].min():.4f} → {arr[:,3].max():.4f}\n"
            f"Lon        {arr[:,4].min():.4f} → {arr[:,4].max():.4f}\n"
            f"Elev (VY)  {int(arr[:,1].min())} → {int(arr[:,1].max())}\n"
            f"\nLand Cover Distribution:\n"
            f"{sem_lines}"
        )
        self._info_box.setPlainText(text)

    def _on_voxel_selected(self, info: dict):
        text = (
            f"ID         #{info['idx']:,}\n"
            f"Position   ({info['vx']}, {info['vy']}, {info['vz']})\n"
            f"\nGPS COORDINATES\n"
            f"Latitude   {info['lat']:.6f}°\n"
            f"Longitude  {info['lon']:.6f}°\n"
            f"\nSEMANTICS\n"
            f"Code       {info['semantic_code']}\n"
            f"Label      {info['semantic_label']}\n"
            f"\nELEVATION (est.)\n"
            f"           ~{info['elevation_est_m']} m MSL\n"
            f"           VY layer {info['vy']}"
        )
        self._voxel_box.setPlainText(text)

    def _mode_elevation(self):
        if self._scene:
            self._scene.overlay_elevation_colours()

    def _mode_semantic(self):
        if self._scene:
            self._scene.overlay_semantic_colours()


# =============================================================================
# SCREEN 3 — MISSION PLANNING
# =============================================================================

class PathWorker(QThread):
    finished_ok = pyqtSignal(dict)
    finished_err = pyqtSignal(str)
    
    def __init__(self, arr, threats, start, end, aircraft_key):
        super().__init__()
        self.arr = arr
        self.threats = threats
        self.start_pos = start
        self.end_pos = end
        self.aircraft_key = aircraft_key

    def run(self):
        try:
            engine = core.AStarEngine(self.arr, self.threats)
            results = engine.find_paths(self.start_pos, self.end_pos, self.aircraft_key)
            self.finished_ok.emit(results)
        except Exception as e:
            self.finished_err.emit(str(e))

class MissionScreen(QWidget):

    def __init__(self, db_manager: core.DatabaseManager,
                 threat_manager: core.ThreatManager):
        super().__init__()
        self.db         = db_manager
        self.tm         = threat_manager
        self._arr       = None
        self._engine    = None
        self._scene     = None
        self._col_worker = None   # ColumnLoadWorker reference (keeps it alive)

        h_split = QSplitter(Qt.Horizontal, self)
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(h_split)

        # --- Left control panel ---
        left = QWidget()
        left.setFixedWidth(300)
        left.setStyleSheet(f"background:{config.COLORS['bg_panel']};")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(10, 10, 10, 10)
        lv.setSpacing(6)

        lv.addWidget(QLabel("MISSION PLANNING", objectName="section_title"))
        lv.addWidget(self._sep())
        
        # Colour mode toggle (same as TerrainView)
        lv.addWidget(QLabel("COLOUR MODE", objectName="section_title"))
        btn_layout = QHBoxLayout()
        btn_elev = QPushButton("Elevation")
        btn_sem  = QPushButton("Land Cover")
        btn_elev.clicked.connect(self._mode_elevation)
        btn_sem.clicked.connect(self._mode_semantic)
        btn_layout.addWidget(btn_elev)
        btn_layout.addWidget(btn_sem)
        lv.addLayout(btn_layout)
        lv.addWidget(self._sep())

        # Map click selector
        click_grp = QGroupBox("Map Click Action")
        cl_layout = QHBoxLayout(click_grp)
        self.rb_start = QRadioButton("Set Start")
        self.rb_end = QRadioButton("Set End")
        self.rb_start.setChecked(True)
        cl_layout.addWidget(self.rb_start)
        cl_layout.addWidget(self.rb_end)
        lv.addWidget(click_grp)

        # Clicked Voxel Info
        lv.addWidget(QLabel("CLICKED LOCATION", objectName="section_title"))
        self._voxel_box = QTextEdit()
        self._voxel_box.setReadOnly(True)
        self._voxel_box.setFixedHeight(120)
        self._voxel_box.setStyleSheet(f"background:{config.COLORS['bg_main']}; font-family:monospace; font-size:11px;")
        self._voxel_box.setPlaceholderText("Click on the map to see coordinates...")
        lv.addWidget(self._voxel_box)
        lv.addWidget(self._sep())

        # Aircraft selector
        ac_grp = QGroupBox("Aircraft Type")
        ac_l   = QVBoxLayout(ac_grp)
        self.aircraft_cb = QComboBox()
        self.aircraft_cb.addItems(list(config.AIRCRAFT.keys()))
        self.ac_desc_lbl = QLabel()
        self.ac_desc_lbl.setWordWrap(True)
        self.ac_desc_lbl.setStyleSheet(
            f"color:{config.COLORS['text_secondary']}; font-size:11px;"
        )
        self.aircraft_cb.currentTextChanged.connect(self._on_aircraft_changed)
        ac_l.addWidget(self.aircraft_cb)
        ac_l.addWidget(self.ac_desc_lbl)
        lv.addWidget(ac_grp)

        # Mission profile
        mp_grp = QGroupBox("Mission Profile")
        mp_l   = QVBoxLayout(mp_grp)
        self._profile_group = QButtonGroup(self)
        for i, (name, cfg_p) in enumerate(config.MISSION_PROFILES.items()):
            rb = QRadioButton(f"{name}")
            rb.setStyleSheet(f"color:{cfg_p['color']}; font-weight:bold;")
            if i == 1:
                rb.setChecked(True)
            mp_l.addWidget(rb)
            self._profile_group.addButton(rb, i)
        lv.addWidget(mp_grp)

        # Start/End coords
        coord_grp = QGroupBox("Start / End Coordinates")
        cl = QGridLayout(coord_grp)
        cl.addWidget(QLabel("Start Lat:"), 0, 0)
        self.start_lat = QDoubleSpinBox()
        self.start_lat.setRange(30.0, 40.0)
        self.start_lat.setDecimals(5)
        self.start_lat.setValue(34.45)
        cl.addWidget(self.start_lat, 0, 1)

        cl.addWidget(QLabel("Start Lon:"), 1, 0)
        self.start_lon = QDoubleSpinBox()
        self.start_lon.setRange(70.0, 80.0)
        self.start_lon.setDecimals(5)
        self.start_lon.setValue(75.62)
        cl.addWidget(self.start_lon, 1, 1)

        cl.addWidget(QLabel("End Lat:"), 2, 0)
        self.end_lat = QDoubleSpinBox()
        self.end_lat.setRange(30.0, 40.0)
        self.end_lat.setDecimals(5)
        self.end_lat.setValue(34.52)
        cl.addWidget(self.end_lat, 2, 1)

        cl.addWidget(QLabel("End Lon:"), 3, 0)
        self.end_lon = QDoubleSpinBox()
        self.end_lon.setRange(70.0, 80.0)
        self.end_lon.setDecimals(5)
        self.end_lon.setValue(75.88)
        cl.addWidget(self.end_lon, 3, 1)
        lv.addWidget(coord_grp)

        self.btn_plan = QPushButton("Find Paths (All Profiles)")
        self.btn_plan.setObjectName("btn_primary")
        self.btn_plan.clicked.connect(self._run_pathfinding)
        lv.addWidget(self.btn_plan)

        lv.addWidget(self._sep())

        # Path results
        lv.addWidget(QLabel("PATH RESULTS", objectName="section_title"))
        self._results_box = QTextEdit()
        self._results_box.setReadOnly(True)
        self._results_box.setFixedHeight(140)
        lv.addWidget(self._results_box)

        # Active threats summary
        lv.addWidget(self._sep())
        lv.addWidget(QLabel("ACTIVE THREATS", objectName="section_title"))
        self._threats_list = QListWidget()
        self._threats_list.setFixedHeight(100)
        lv.addWidget(self._threats_list)

        lv.addStretch()
        h_split.addWidget(left)

        # --- Right 3D viewport ---
        if PYVISTA_QT:
            self.plotter = QtInteractor(self)
            h_split.addWidget(self.plotter)
        else:
            ph = QLabel("[3D View — install pyvistaqt]")
            ph.setAlignment(Qt.AlignCenter)
            h_split.addWidget(ph)
            self.plotter = None

        h_split.setSizes([300, 900])

        # Init aircraft desc
        self._on_aircraft_changed(self.aircraft_cb.currentText())

    def _sep(self):
        f = QFrame()
        f.setObjectName("separator")
        return f

    def _on_aircraft_changed(self, name: str):
        ac = config.AIRCRAFT.get(name, {})
        desc = ac.get("description", "")
        self.ac_desc_lbl.setText(
            f"{desc}\n"
            f"Alt: {ac.get('min_alt_m',0)}m – {ac.get('max_alt_m',0)}m  "
            f"| Nav: {ac.get('nav_alt_m',0)}m"
        )

    def load_and_render(self, terrain_arr=None):
        """
        Load terrain and build scene. Called when navigating to this screen.
        """
        # Use cached array if provided, otherwise query DB once
        if terrain_arr is not None:
            self._arr = terrain_arr
        elif self._arr is None:
            self._arr = self.db.load_terrain_array()

        if self._arr is None:
            return

        if self.plotter:
            # Build terrain scene immediately (fast)
            self._scene = viz.MissionScene(self.plotter, self._arr, info_callback=self._on_map_click)
            self._scene.build()

            # Load column info in background — draw obstacles when ready
            self._col_worker = ColumnLoadWorker(self.db)
            self._col_worker.finished.connect(self._on_col_info_loaded)
            self._col_worker.start()

        self._refresh_threats_list()
        
    def _mode_elevation(self):
        if self._scene and hasattr(self._scene, 'ts'):
            self._scene.ts.overlay_elevation_colours()

    def _mode_semantic(self):
        if self._scene and hasattr(self._scene, 'ts'):
            self._scene.ts.overlay_semantic_colours()

    def _on_map_click(self, info: dict):
        # Update text box with clicked info
        text = (
            f"GPS COORDINATES\n"
            f"Latitude   {info['lat']:.6f}°\n"
            f"Longitude  {info['lon']:.6f}°\n\n"
            f"ELEVATION (est.)\n"
            f"~{info['elevation_est_m']} m MSL"
        )
        self._voxel_box.setPlainText(text)
        
        # Populate input fields based on selection
        if self.rb_start.isChecked():
            self.start_lat.setValue(info["lat"])
            self.start_lon.setValue(info["lon"])
        else:
            self.end_lat.setValue(info["lat"])
            self.end_lon.setValue(info["lon"])

    def _on_col_info_loaded(self, col_info: list):
        """Called from ColumnLoadWorker when column DB query finishes."""
        if self._scene and col_info:
            self._scene.draw_semantic_obstacles(col_info, self._geo_to_disp)

    def _geo_to_disp(self, lat: float, lon: float):
        """
        Convert geographic coordinates to PyVista display coords.
        Display axis: X=vx, Y=vz, Z=vy (same as point cloud axis swap).
        Reference [B]: Ank7r/Ank7r/build_transform_system.py — geo_to_voxel()
        """
        if self._arr is None:
            return (0, 0, 0)
        gx = int(self._arr[:, 0].max()) + 1
        gz = int(self._arr[:, 2].max()) + 1
        u  = (lon - config.GEO_WEST)  / (config.GEO_EAST  - config.GEO_WEST)
        v  = (lat - config.GEO_SOUTH) / (config.GEO_NORTH - config.GEO_SOUTH)
        vx = u * (gx - 1)
        vz = v * (gz - 1)
        
        # Find exact surface height at this voxel
        mask = (self._arr[:, 0] == int(vx)) & (self._arr[:, 2] == int(vz))
        matches = self._arr[mask, 1]
        if len(matches) > 0:
            vy = float(np.max(matches))
        else:
            vy = float(self._arr[:, 1].mean())
            
        return (vx, vz, vy)  # display: X=vx, Y=vz, Z=vy

    def _run_pathfinding(self):
        if self._arr is None:
            QMessageBox.warning(self, "No Data", "Load terrain first (Screen 2).")
            return

        self.btn_plan.setEnabled(False)
        self.btn_plan.setText("Computing...")

        aircraft_key = self.aircraft_cb.currentText()
        start = (self.start_lat.value(), self.start_lon.value())
        end   = (self.end_lat.value(),   self.end_lon.value())
        threats = self.tm.list_threats()

        self._path_worker = PathWorker(self._arr, threats, start, end, aircraft_key)
        
        # Save start/end for the success callback
        self._last_start = start
        self._last_end = end
        
        self._path_worker.finished_ok.connect(self._on_paths_done_slot)
        self._path_worker.finished_err.connect(self._on_path_error)
        self._path_worker.start()

    def _on_paths_done_slot(self, results: dict):
        self._on_paths_done(results, self._last_start, self._last_end)

    def _on_paths_done(self, results: dict, start_latlon, end_latlon):
        self.btn_plan.setEnabled(True)
        self.btn_plan.setText("Find Paths (All Profiles)")

        # Text results
        lines = []
        for prof, res in results.items():
            col = config.MISSION_PROFILES[prof]["color"]
            lines.append(
                f"{prof:10}  {res['length_m']:.0f} m  "
                f"({res['length_vx']:.1f} vx)"
            )
        self._results_box.setPlainText("\n".join(lines))

        # Draw on scene
        if self._scene and self._arr is not None:
            # Convert start/end lat/lon to voxel indices for markers
            gx = int(self._arr[:, 0].max()) + 1
            gz = int(self._arr[:, 2].max()) + 1

            s_vx = self._geo_to_disp(*start_latlon)
            e_vx = self._geo_to_disp(*end_latlon)
            self._scene.draw_paths(results, s_vx, e_vx)

            # Draw threats
            threats = self.tm.list_threats()
            self._scene.draw_threats(threats, self._geo_to_disp)

    def _on_path_error(self, msg: str):
        self.btn_plan.setEnabled(True)
        self.btn_plan.setText("Find Paths (All Profiles)")
        QMessageBox.critical(self, "Pathfinding Error", msg)

    def _refresh_threats_list(self):
        self._threats_list.clear()
        for t in self.tm.list_threats():
            cfg_t = config.THREAT_TYPES.get(t["type_code"], {})
            label = cfg_t.get("label", t["type_code"])
            item  = QListWidgetItem(
                f"{label}  ({t['lat']:.4f}N, {t['lon']:.4f}E)  r={t['radius_km']}km"
            )
            self._threats_list.addItem(item)


# =============================================================================
# SCREEN 4 — OBSTACLE PAINTER
# =============================================================================

class ObstacleScreen(QWidget):

    def __init__(self, db_manager: core.DatabaseManager,
                 threat_manager: core.ThreatManager):
        super().__init__()
        self.db   = db_manager
        self.tm   = threat_manager
        self._arr = None
        self._scene = None

        h_split = QSplitter(Qt.Horizontal, self)
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(h_split)

        # --- Left panel ---
        left = QWidget()
        left.setFixedWidth(300)
        left.setStyleSheet(f"background:{config.COLORS['bg_panel']};")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(10, 10, 10, 10)
        lv.setSpacing(6)

        lv.addWidget(QLabel("OBSTACLE / THREAT PAINTER", objectName="section_title"))
        lv.addWidget(self._sep())

        # Colour mode toggle (same as TerrainView)
        lv.addWidget(QLabel("COLOUR MODE", objectName="section_title"))
        btn_layout = QHBoxLayout()
        btn_elev = QPushButton("Elevation (gist_earth)")
        btn_sem  = QPushButton("Land Cover (LULC)")
        btn_elev.clicked.connect(self._mode_elevation)
        btn_sem.clicked.connect(self._mode_semantic)
        btn_layout.addWidget(btn_elev)
        btn_layout.addWidget(btn_sem)
        lv.addLayout(btn_layout)
        
        hint = QLabel("Click on the 3D map to select coordinates")
        hint.setStyleSheet(f"color:{config.COLORS['text_secondary']}; font-style:italic;")
        lv.addWidget(hint)
        lv.addWidget(self._sep())

        # Threat type
        type_grp = QGroupBox("Threat Type")
        tl = QVBoxLayout(type_grp)
        self.type_cb = QComboBox()
        for k, v in config.THREAT_TYPES.items():
            self.type_cb.addItem(v["label"], k)
        self.type_cb.currentIndexChanged.connect(self._on_type_changed)
        self.type_desc = QLabel()
        self.type_desc.setWordWrap(True)
        self.type_desc.setStyleSheet(
            f"color:{config.COLORS['text_secondary']}; font-size:11px;"
        )
        tl.addWidget(self.type_cb)
        tl.addWidget(self.type_desc)
        lv.addWidget(type_grp)

        # Coordinates
        pos_grp = QGroupBox("Position")
        pl_g = QGridLayout(pos_grp)
        pl_g.addWidget(QLabel("Latitude:"),  0, 0)
        self.th_lat = QDoubleSpinBox()
        self.th_lat.setRange(30, 40)
        self.th_lat.setDecimals(5)
        self.th_lat.setValue(34.48)
        pl_g.addWidget(self.th_lat, 0, 1)

        pl_g.addWidget(QLabel("Longitude:"), 1, 0)
        self.th_lon = QDoubleSpinBox()
        self.th_lon.setRange(70, 80)
        self.th_lon.setDecimals(5)
        self.th_lon.setValue(75.75)
        pl_g.addWidget(self.th_lon, 1, 1)

        pl_g.addWidget(QLabel("Name:"), 2, 0)
        self.th_name = QLineEdit("Threat-1")
        pl_g.addWidget(self.th_name, 2, 1)
        lv.addWidget(pos_grp)

        # Parameters
        param_grp = QGroupBox("Parameters")
        pal = QGridLayout(param_grp)
        pal.addWidget(QLabel("Radius (km):"), 0, 0)
        self.th_radius = QDoubleSpinBox()
        self.th_radius.setRange(0.1, 50.0)
        self.th_radius.setDecimals(1)
        self.th_radius.setValue(3.0)
        pal.addWidget(self.th_radius, 0, 1)

        pal.addWidget(QLabel("Alt ceiling (m):"), 1, 0)
        self.th_alt = QDoubleSpinBox()
        self.th_alt.setRange(100, 25000)
        self.th_alt.setDecimals(0)
        self.th_alt.setValue(5000)
        pal.addWidget(self.th_alt, 1, 1)

        pal.addWidget(QLabel("Threat level:"), 2, 0)
        self.th_level = QSpinBox()
        self.th_level.setRange(1, 5)
        self.th_level.setValue(1)
        pal.addWidget(self.th_level, 2, 1)
        lv.addWidget(param_grp)

        # Buttons
        btn_place = QPushButton("Place Obstacle")
        btn_place.setObjectName("btn_primary")
        btn_place.clicked.connect(self._place_threat)
        lv.addWidget(btn_place)

        btn_clear = QPushButton("Remove All Obstacles")
        btn_clear.setObjectName("btn_danger")
        btn_clear.clicked.connect(self._clear_all)
        lv.addWidget(btn_clear)

        lv.addWidget(self._sep())

        # Active list
        lv.addWidget(QLabel("ACTIVE OBSTACLES", objectName="section_title"))
        self.active_list = QListWidget()
        lv.addWidget(self.active_list)

        btn_remove_sel = QPushButton("Remove Selected")
        btn_remove_sel.clicked.connect(self._remove_selected)
        lv.addWidget(btn_remove_sel)

        lv.addWidget(self._sep())

        lv.addStretch()
        h_split.addWidget(left)

        # --- Right 3D viewport ---
        if PYVISTA_QT:
            self.plotter = QtInteractor(self)
            h_split.addWidget(self.plotter)
        else:
            ph = QLabel("[3D View — install pyvistaqt]")
            ph.setAlignment(Qt.AlignCenter)
            h_split.addWidget(ph)
            self.plotter = None

        h_split.setSizes([300, 900])
        self._on_type_changed(0)

    def _sep(self):
        f = QFrame()
        f.setObjectName("separator")
        return f

    def _on_type_changed(self, _):
        key = self.type_cb.currentData()
        cfg = config.THREAT_TYPES.get(key, {})
        self.th_radius.setValue(cfg.get("default_radius_km", 2.0))
        self.th_alt.setValue(cfg.get("default_alt_ceil_m", 5000))
        self.type_desc.setText(
            f"Default radius: {cfg.get('default_radius_km',2)}km  "
            f"| Alt ceil: {cfg.get('default_alt_ceil_m',5000)}m\n"
            f"Cost added to A*: +{cfg.get('cost_add',100)}"
        )

    def load_and_render(self, terrain_arr=None):
        """Accept cached array from MainWindow to avoid re-querying DB."""
        if terrain_arr is not None:
            self._arr = terrain_arr
        elif self._arr is None:
            self._arr = self.db.load_terrain_array()
        if self._arr is None:
            return

        if self.plotter:
            self._scene = viz.ObstacleScene(self.plotter, self._arr, info_callback=self._on_map_click)
            self._scene.build()
            
            # Show threats that are already in DB
            self._scene.refresh_threats(self.tm.list_threats(), self._geo_to_disp)

    def _on_map_click(self, info: dict):
        """Called when user left-clicks the TerrainScene inside ObstacleScene."""
        self.th_lat.setValue(info["lat"])
        self.th_lon.setValue(info["lon"])
        
    def _mode_elevation(self):
        if self._scene and hasattr(self._scene, 'ts'):
            self._scene.ts.overlay_elevation_colours()

    def _mode_semantic(self):
        if self._scene and hasattr(self._scene, 'ts'):
            self._scene.ts.overlay_semantic_colours()

        self._refresh_list()

    def _geo_to_disp(self, lat, lon):
        if self._arr is None:
            return (0, 0, 0)
        gx = int(self._arr[:, 0].max()) + 1
        gz = int(self._arr[:, 2].max()) + 1
        u  = (lon - config.GEO_WEST)  / (config.GEO_EAST  - config.GEO_WEST)
        v  = (lat - config.GEO_SOUTH) / (config.GEO_NORTH - config.GEO_SOUTH)
        return (u * (gx - 1), v * (gz - 1), float(self._arr[:, 1].mean()))

    def _place_threat(self):
        key   = self.type_cb.currentData()
        name  = self.th_name.text().strip() or "Threat"
        lat   = self.th_lat.value()
        lon   = self.th_lon.value()
        rad   = self.th_radius.value()
        alt   = self.th_alt.value()
        level = self.th_level.value()

        self.tm.add(name, key, lat, lon, rad, alt, level)
        self._refresh_list()

        if self._scene:
            threats = self.tm.list_threats()
            self._scene.refresh_threats(threats, self._geo_to_disp)

    def _remove_selected(self):
        selected = self.active_list.currentRow()
        threats  = self.tm.list_threats()
        if 0 <= selected < len(threats):
            self.tm.remove(threats[selected]["id"])
            self._refresh_list()
            if self._scene:
                self._scene.refresh_threats(self.tm.list_threats(), self._geo_to_disp)

    def _clear_all(self):
        self.tm.clear_all()
        self._refresh_list()
        if self._scene:
            self._scene.refresh_threats([], self._geo_to_disp)

    def _refresh_list(self):
        self.active_list.clear()
        for t in self.tm.list_threats():
            cfg = config.THREAT_TYPES.get(t["type_code"], {})
            label = cfg.get("label", t["type_code"])
            self.active_list.addItem(
                f"{t['name']}  |  {label}  |  "
                f"{t['lat']:.4f}N {t['lon']:.4f}E  |  r={t['radius_km']}km"
            )



# =============================================================================
# MAIN WINDOW
# =============================================================================

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aviation Tactical Mission Planner")
        self.setMinimumSize(1280, 780)

        # Shared managers
        self.db_manager     = core.DatabaseManager()
        self.threat_manager = core.ThreatManager(self.db_manager)

        # Terrain array cache — loaded once, reused by all screens
        # Avoids repeated 89k-row SQLite queries on every screen switch
        self._cached_arr = None

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Navigation bar
        self.nav = NavBar()
        root_layout.addWidget(self.nav)

        # Screens
        self.stack = QStackedWidget()
        self.screen_data    = DataSetupScreen(self.db_manager)
        self.screen_terrain = TerrainViewScreen(self.db_manager)
        self.screen_mission = MissionScreen(self.db_manager, self.threat_manager)
        self.screen_obstacle= ObstacleScreen(self.db_manager, self.threat_manager)

        self.stack.addWidget(self.screen_data)
        self.stack.addWidget(self.screen_terrain)
        self.stack.addWidget(self.screen_obstacle)
        self.stack.addWidget(self.screen_mission)
        root_layout.addWidget(self.stack)

        # Navigation buttons bar
        btn_bar = QWidget()
        btn_bar.setFixedHeight(48)
        btn_bar.setStyleSheet(
            f"background:{config.COLORS['bg_panel']};"
            f"border-top:1px solid {config.COLORS['border']};"
        )
        bl = QHBoxLayout(btn_bar)
        bl.setContentsMargins(16, 8, 16, 8)
        self.btn_back = QPushButton("← Back")
        self.btn_back.setEnabled(False)
        self.btn_next = QPushButton("Next →")
        self.btn_next.setObjectName("btn_primary")
        self.btn_back.clicked.connect(self._go_back)
        self.btn_next.clicked.connect(self._go_next)
        bl.addWidget(self.btn_back)
        bl.addStretch()
        bl.addWidget(self.btn_next)
        root_layout.addWidget(btn_bar)

        # Signals
        self.screen_data.ready.connect(self._on_database_ready)

        self._current = 0
        self._update_nav()

        # If DB already built, unlock navigation
        if self.db_manager.is_built():
            self.btn_next.setEnabled(True)

    def _go_next(self):
        next_idx = self._current + 1
        if next_idx >= self.stack.count():
            return
        self._switch_to(next_idx)

    def _go_back(self):
        if self._current > 0:
            self._switch_to(self._current - 1)

    def _switch_to(self, idx: int):
        self._current = idx
        self.stack.setCurrentIndex(idx)
        self._update_nav()
        self.nav.set_active(idx)

        if idx == 1:
            # Terrain view: loads its own array and caches it here too
            self.screen_terrain.load_and_render()
            # After terrain view loads, grab the array for caching
            QTimer.singleShot(500, self._cache_terrain_arr)
        elif idx == 2:
            self.screen_obstacle.load_and_render(terrain_arr=self._cached_arr)
        elif idx == 3:
            self.screen_mission.load_and_render(terrain_arr=self._cached_arr)

    def _cache_terrain_arr(self):
        """Cache the terrain array after terrain view has loaded it."""
        if self._cached_arr is None and self.screen_terrain._terrain_arr is not None:
            self._cached_arr = self.screen_terrain._terrain_arr

    def _update_nav(self):
        self.btn_back.setEnabled(self._current > 0)
        self.btn_next.setEnabled(
            self._current < self.stack.count() - 1 and
            (self._current > 0 or self.db_manager.is_built())
        )
        if self._current == self.stack.count() - 1:
            self.btn_next.setEnabled(False)

    def _on_database_ready(self):
        self.btn_next.setEnabled(True)
        # Force all 3D screens to wipe their cached terrain and reload from the new DB
        self.screen_terrain._terrain_arr = None
        self.screen_terrain.load_and_render()
        
        self.screen_obstacle._arr = None
        self.screen_obstacle.load_and_render()
        
        self.screen_mission._arr = None
        self.screen_mission._engine = None
        self.screen_mission.load_and_render()


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    app.setApplicationName("Aviation Mission Planner")

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
