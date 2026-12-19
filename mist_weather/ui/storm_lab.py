"""Storm Lab: GPU volume viewport, draggable vertical slice, inspector and fallback."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..contracts import QUALITY_LABELS, TimelineCursor, VolumeSample
from ..radar.pack import StormPack, sample_volume
from ..util import format_utc
from .theme import AMBER, MUTED, role, tone
from .widgets import Card, Pill

try:  # PySide6 is a hard dependency, but keep a clear error if OpenGL modules are absent.
    from ..render.gl_volume import VolumeRenderWidget
except Exception:  # pragma: no cover - only on a broken Qt install
    VolumeRenderWidget = None  # type: ignore

from ..render.fallback import FallbackSliceWidget


class StormInspector(QFrame):
    """Text route to the 3D sample: value, height, scan time, basis and source."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(18)

        left = QVBoxLayout()
        left.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(8)
        cap = QLabel("DATA INSPECTOR")
        cap.setObjectName("sectionTitle")
        top.addWidget(cap)
        top.addStretch(1)
        self.quality_pill = Pill("NO SELECTION", "muted")
        top.addWidget(self.quality_pill)
        left.addLayout(top)
        self.title_label = QLabel("Select a point on the slice")
        self.title_label.setStyleSheet("font-size: 13px; font-weight: 700;")
        left.addWidget(self.title_label)
        self.value_label = QLabel("— dBZ")
        self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #f3f7fb;")
        left.addWidget(self.value_label)
        self.meta_label = QLabel("")
        self.meta_label.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        self.meta_label.setWordWrap(True)
        left.addWidget(self.meta_label)
        left.addStretch(1)
        lay.addLayout(left, 0)

        right = QVBoxLayout()
        right.setSpacing(5)
        self.derivation_label = QLabel("")
        self.derivation_label.setWordWrap(True)
        self.derivation_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.derivation_label.setStyleSheet("color: #d7e3ef; font-size: 12px;")
        right.addWidget(self.derivation_label)
        self.source_label = QLabel("")
        self.source_label.setWordWrap(True)
        self.source_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.source_label.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        right.addWidget(self.source_label)
        right.addStretch(1)
        lay.addLayout(right, 1)

    def set_hint(self) -> None:
        self.quality_pill.set_state("NO SELECTION", "muted")
        self.title_label.setText("Select a point on the slice")
        self.value_label.setText("— dBZ")
        self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #f3f7fb;")
        self.meta_label.setText("Click the lit vertical slice to inspect value, height, scan time and quality. Drag the amber base line to move the slice.")
        self.derivation_label.setText(
            "Quality is carried through the whole pipeline. Measured = a radar gate occupies that voxel. "
            "Estimated by gridding = the mean of neighbouring gates, with no gate at that voxel. "
            "Outside coverage = unknown space, never clear air."
        )
        self.source_label.setText("Reflectivity in dBZ. Height is km above mean sea level. " + QUALITY_LABELS[0] + " is shown blank.")

    def set_missing(self, frame_ref) -> None:
        self.quality_pill.set_state("FRAME MISSING", "red")
        self.title_label.setText("No observation at this time")
        self.value_label.setText("No value")
        self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #ffb3b3;")
        self.meta_label.setText(
            f"Shared cursor: {frame_ref.label} UTC · {frame_ref.frame_id}. The previous scan is cleared, not kept as current."
        )
        self.derivation_label.setText(frame_ref.reason or "This frame is not in the offline pack. MIST does not fill the gap.")
        self.source_label.setText(f"Source ID: {frame_ref.source_id or frame_ref.frame_id} · not bundled in this compact pack.")

    def set_sample(self, sample: VolumeSample, frame_ref) -> None:
        if sample.dbz is None:
            self.quality_pill.set_state("OUTSIDE COVERAGE", "muted")
            self.title_label.setText("Outside sampled coverage")
            self.value_label.setText("No value")
            self.value_label.setStyleSheet("font-size: 26px; font-weight: 700; color: #a9bccf;")
        elif sample.quality == "measured_gate":
            self.quality_pill.set_state("MEASURED AT RADAR GATE", "live")
            self.title_label.setText("Reflectivity at a radar gate")
            self.value_label.setText(f"{sample.dbz:.1f} dBZ")
            self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #f3f7fb;")
        else:
            self.quality_pill.set_state("ESTIMATED BY GRIDDING", "amber")
            self.title_label.setText("Reflectivity from a gridded estimate")
            self.value_label.setText(f"{sample.dbz:.1f} dBZ")
            self.value_label.setStyleSheet("font-size: 30px; font-weight: 750; color: #ffe0a3;")
        stamp = format_utc(sample.scan_time, "%Y-%m-%d %H:%M:%S UTC")
        self.meta_label.setText(
            f"{sample.lat:.4f}°N, {abs(sample.lon):.4f}°W · height {sample.z_km:.1f} km MSL\n"
            f"Scan: {stamp} · {sample.quality_label} · {frame_ref.label}"
        )
        self.derivation_label.setText("How this value is derived: " + sample.derivation)
        contrib = f" · contributing scan {sample.contributing_scan}" if sample.contributing_scan else ""
        self.source_label.setText(
            f"Source ID: {sample.source_id or sample.frame_id}{contrib} · units dBZ · heights km MSL (4/3-Earth beam model, KTLX 369 m site)."
        )


class StormLabWorkspace(QWidget):
    """Storm Lab workspace: 3D GPU volume with 2D fallback and a vertical slice."""

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.cinematic = False
        self._force_fallback = os.environ.get("MIST_NO_3D", "").strip().lower() in {"1", "true", "yes"}
        self._fallback_reason = "MIST_NO_3D is set; using the 2D slice fallback." if self._force_fallback else ""
        self._gl_failed = False
        self._build()
        self._wire_state()
        self._select_initial_view()
        self._sync_frame()
        self._sync_slice()
        self._sync_play_state()

    # ---- construction -------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 16, 22, 14)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("Storm Lab")
        title.setObjectName("pageTitle")
        titles.addWidget(title)
        sub = QLabel("Fly around a real storm, slice through it, and understand what you are seeing.")
        sub.setObjectName("muted")
        titles.addWidget(sub)
        head.addLayout(titles, 1)
        self.mode_pill = Pill("HISTORICAL REPLAY", "amber")
        head.addWidget(self.mode_pill)
        self.view_pill = Pill("DATA VIEW", "muted")
        head.addWidget(self.view_pill)
        self.render_pill = Pill("GPU", "muted")
        head.addWidget(self.render_pill)
        root.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(12)

        controls = Card()
        controls.setFixedWidth(250)
        cl = QVBoxLayout(controls)
        cl.setContentsMargins(14, 14, 14, 14)
        cl.setSpacing(8)

        def section(text: str) -> None:
            lbl = QLabel(text)
            lbl.setObjectName("sectionTitle")
            cl.addWidget(lbl)

        section("VIEW")
        row = QHBoxLayout()
        row.setSpacing(6)
        self.data_btn = QPushButton("Data View")
        self.data_btn.setProperty("role", "seg")
        self.data_btn.setProperty("active", "true")
        self.data_btn.setToolTip("Instrument colours and gridded estimates only. No illustrative clouds.")
        self.data_btn.clicked.connect(lambda: self.set_cinematic(False))
        row.addWidget(self.data_btn)
        self.cine_btn = QPushButton("Cinematic")
        self.cine_btn.setProperty("role", "seg")
        self.cine_btn.setToolTip("Adds atmospheric lighting and illustrative clouds. Clouds are labelled as not measured.")
        self.cine_btn.clicked.connect(lambda: self.set_cinematic(True))
        row.addWidget(self.cine_btn)
        cl.addLayout(row)
        self.view_note = QLabel("Data View: what the instrument captured and what was estimated.")
        self.view_note.setObjectName("small")
        self.view_note.setWordWrap(True)
        cl.addWidget(self.view_note)

        section("CAMERA")
        cam_row1 = QHBoxLayout()
        cam_row1.setSpacing(6)
        for name in ("orbit", "overhead", "side"):
            b = QPushButton(name.capitalize())
            b.setProperty("role", "ghost")
            b.setToolTip({
                "orbit": "Orbit camera: left-drag to rotate, wheel to zoom.",
                "overhead": "Overhead view of the volume.",
                "side": "Low side view across the vertical slice.",
            }[name])
            b.clicked.connect(lambda _=False, n=name: self._preset(n))
            cam_row1.addWidget(b)
        cl.addLayout(cam_row1)
        self.reset_btn = QPushButton("Reset view")
        self.reset_btn.setProperty("role", "ghost")
        self.reset_btn.setToolTip("Reset the camera (double-click the view also resets it).")
        self.reset_btn.clicked.connect(self._reset_view)
        cl.addWidget(self.reset_btn)
        pitch_lbl_row = QHBoxLayout()
        p1 = QLabel("Camera altitude")
        p1.setObjectName("small")
        pitch_lbl_row.addWidget(p1)
        pitch_lbl_row.addStretch(1)
        self.pitch_label = QLabel("24°")
        self.pitch_label.setObjectName("small")
        pitch_lbl_row.addWidget(self.pitch_label)
        cl.addLayout(pitch_lbl_row)
        self.pitch_slider = QSlider(Qt.Horizontal)
        self.pitch_slider.setRange(4, 84)
        self.pitch_slider.setValue(24)
        self.pitch_slider.setToolTip("Raise or lower the camera angle above the storm.")
        self.pitch_slider.valueChanged.connect(self._on_pitch)
        cl.addWidget(self.pitch_slider)

        section("VERTICAL SLICE")
        sl_row = QHBoxLayout()
        sl_row.addWidget(QLabel("Latitude"))
        sl_row.addStretch(1)
        self.slice_label = QLabel("35.340°N")
        self.slice_label.setStyleSheet(f"color: {AMBER}; font-weight: 700; font-size: 12px;")
        sl_row.addWidget(self.slice_label)
        cl.addLayout(sl_row)
        self.slice_slider = QSlider(Qt.Horizontal)
        self.slice_slider.setRange(0, 1000)
        self.slice_slider.setToolTip("Move the east-west vertical slice north or south through the storm.")
        self.slice_slider.valueChanged.connect(self._on_slice_slider)
        cl.addWidget(self.slice_slider)
        sl_note = QLabel("Drag the amber base line in the view, or use this slider. Click the lit slice to inspect.")
        sl_note.setObjectName("small")
        sl_note.setWordWrap(True)
        cl.addWidget(sl_note)

        self.fallback_btn = QPushButton("Use 2D fallback")
        self.fallback_btn.setProperty("role", "ghost")
        self.fallback_btn.setToolTip("Force the QPainter 2D slice fallback, the same path used when OpenGL 3.3 is unavailable.")
        self.fallback_btn.clicked.connect(self._force_fallback_view)
        cl.addWidget(self.fallback_btn)

        section("OFFLINE PACK")
        pack = self.state.pack
        self.pack_label = QLabel(
            f"KTLX · 20 May 2013 · Moore, OK\n"
            f"{len([f for f in pack.frames if not f.missing])} scans + {len([f for f in pack.frames if f.missing])} explicit gap · {pack.pack_bytes / 1e6:.2f} MB\n"
            "Reflectivity only. Radial velocity is not included in v1."
        )
        self.pack_label.setObjectName("small")
        self.pack_label.setWordWrap(True)
        cl.addWidget(self.pack_label)
        self.render_status = QLabel("Rendering: starting OpenGL 3.3…")
        self.render_status.setObjectName("small")
        self.render_status.setWordWrap(True)
        cl.addWidget(self.render_status)
        cl.addStretch(1)
        self.controls = controls
        body.addWidget(controls)

        right = QVBoxLayout()
        right.setSpacing(10)
        view_card = QFrame()
        view_card.setObjectName("card")
        view_card.setStyleSheet("QFrame#card { background: #08111c; border: 1px solid #1d2d40; border-radius: 12px; }")
        vl = QVBoxLayout(view_card)
        vl.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        self.gl_widget = None
        self.fallback_widget = FallbackSliceWidget()
        self.fallback_widget.pointPicked.connect(self._on_point_picked)
        self.fallback_widget.sliceFractionChanged.connect(self._on_view_slice_changed)
        self.stack.addWidget(self.fallback_widget)
        create_gl = VolumeRenderWidget is not None
        if self._force_fallback:
            create_gl = False
        try:
            from PySide6.QtGui import QGuiApplication
            if QGuiApplication.platformName() in {"offscreen", "minimal"}:
                create_gl = False
        except Exception:
            pass
        if create_gl:
            try:
                self.gl_widget = VolumeRenderWidget()
                self.gl_widget.pointPicked.connect(self._on_point_picked)
                self.gl_widget.sliceFractionChanged.connect(self._on_view_slice_changed)
                self.gl_widget.rendererFailed.connect(self._on_renderer_failed)
                self.stack.addWidget(self.gl_widget)
            except Exception as exc:  # pragma: no cover - depends on host GL
                self.gl_widget = None
                self._gl_failed = True
                self._fallback_reason = f"OpenGL widget could not be created: {exc}"
        else:
            self._gl_failed = True
            self._fallback_reason = "PySide6 OpenGL modules are not available."
        vl.addWidget(self.stack)
        right.addWidget(view_card, 1)

        self.inspector = StormInspector()
        right.addWidget(self.inspector)
        body.addLayout(right, 1)
        root.addLayout(body, 1)

        self.setFocusPolicy(Qt.StrongFocus)

    def _wire_state(self) -> None:
        self.state.cursorChanged.connect(self._sync_frame)
        self.state.sliceChanged.connect(self._sync_slice)
        self.state.selectionChanged.connect(self._sync_selection)
        self.state.playingChanged.connect(lambda _p: self._sync_play_state())

    # ---- active view helpers -----------------------------------------
    def _active_view(self):
        w = self.stack.currentWidget()
        return w

    def _select_initial_view(self) -> None:
        if self.gl_widget is not None and not self._force_fallback:
            self.stack.setCurrentWidget(self.gl_widget)
        else:
            self.stack.setCurrentWidget(self.fallback_widget)
            if self._force_fallback and not self._gl_failed:
                self._fallback_reason = self._fallback_reason or "2D fallback selected."
        self._update_render_status()

    def _force_fallback_view(self) -> None:
        if self._active_view() is self.fallback_widget:
            # Return to GPU when available.
            if self.gl_widget is not None and not self._gl_failed:
                self.stack.setCurrentWidget(self.gl_widget)
                self.fallback_btn.setText("Use 2D fallback")
                self._copy_view_state(self.fallback_widget, self.gl_widget)
                self._update_render_status()
            return
        self._fallback_reason = "2D fallback selected manually. It uses the same pack and masks."
        self._copy_view_state(self._active_view(), self.fallback_widget)
        self.stack.setCurrentWidget(self.fallback_widget)
        self.fallback_btn.setText("Return to GPU view" if self.gl_widget is not None and not self._gl_failed else "2D fallback active")
        self._update_render_status()

    def _on_renderer_failed(self, message: str) -> None:
        self._gl_failed = True
        self._fallback_reason = message
        gl = self.gl_widget
        if gl is not None and self._active_view() is gl:
            self._copy_view_state(gl, self.fallback_widget)
            self.stack.setCurrentWidget(self.fallback_widget)
        self.fallback_btn.setText("2D fallback active")
        self.fallback_btn.setEnabled(False)
        self._update_render_status()
        self.state.statusMessage.emit(f"GPU renderer unavailable — using 2D fallback. {message}")

    def _copy_view_state(self, src, dst) -> None:
        if src is None or dst is None or src is dst:
            return
        dst.set_slice_fraction(self.state.slice_fraction)
        dst.set_cinematic(self.cinematic)
        vol = self.state.frame_volume()
        dst.set_volume(vol)
        if self.state.selection and self.state.selection.get("frame_id") == (self.state.cursor.current().frame_id if self.state.cursor.current() else None):
            sel = self.state.selection
            dst.set_selected_point(sel.get("lat"), sel.get("lon"), sel.get("z_km"))
        else:
            dst.set_selected_point(None, None, None)

    def _update_render_status(self) -> None:
        active = self._active_view()
        info = dict(getattr(active, "gl_info", {}) or {})
        is_gpu = bool(info.get("is_gpu")) and active is self.gl_widget
        if is_gpu:
            self.render_pill.set_state("GPU · OPENGL 3.3", "live")
        else:
            self.render_pill.set_state("2D FALLBACK", "amber")
        adapter = info.get("adapter") or info.get("renderer") or "QPainter"
        version = info.get("version") or ""
        name = (info.get("renderer") or adapter).replace("/PCIe/SSE2", "")
        if active is self.gl_widget:
            self.render_status.setText(f"Rendering: {name} · {version}")
            self.render_status.setToolTip(
                f"Adapter: {adapter}\nVersion: {version}\nGPU: {'yes' if info.get('is_gpu') else 'no'}\n"
                f"Max 3D texture: {info.get('max_3d_texture_size', 0)}"
            )
        else:
            why = self._fallback_reason or "2D QPainter slice selected."
            self.render_status.setText(f"Rendering: 2D QPainter fallback. {why}")
            self.render_status.setToolTip(why)

    # ---- controls -----------------------------------------------------
    def set_cinematic(self, enabled: bool) -> None:
        self.cinematic = bool(enabled)
        role(self.data_btn, "seg")
        self.data_btn.setProperty("active", "false" if self.cinematic else "true")
        self.cine_btn.setProperty("role", "seg")
        self.cine_btn.setProperty("active", "true" if self.cinematic else "false")
        for b in (self.data_btn, self.cine_btn):
            b.style().unpolish(b)
            b.style().polish(b)
        if self.gl_widget is not None:
            self.gl_widget.set_cinematic(self.cinematic)
        self.fallback_widget.set_cinematic(self.cinematic)
        if self.cinematic:
            self.view_pill.set_state("CINEMATIC VIEW · CLOUDS ILLUSTRATIVE", "amber")
            self.view_note.setText("Cinematic View adds atmospheric lighting and illustrative clouds. Clouds are NOT measured and do not show real cloud outlines.")
        else:
            self.view_pill.set_state("DATA VIEW", "muted")
            self.view_note.setText("Data View: what the instrument captured and what was estimated. No illustrative clouds.")

    def _preset(self, name: str) -> None:
        if self.gl_widget is not None:
            self.gl_widget.preset_view(name)
            cam = self.gl_widget.camera()
            self.pitch_slider.blockSignals(True)
            self.pitch_slider.setValue(int(round(cam.pitch_deg)))
            self.pitch_slider.blockSignals(False)
            self.pitch_label.setText(f"{int(round(cam.pitch_deg))}°")

    def _reset_view(self) -> None:
        if self.gl_widget is not None:
            self.gl_widget.reset_view()
        self.pitch_slider.blockSignals(True)
        self.pitch_slider.setValue(24)
        self.pitch_slider.blockSignals(False)
        self.pitch_label.setText("24°")
        self.fallback_widget.preset_view("orbit")

    def _on_pitch(self, value: int) -> None:
        self.pitch_label.setText(f"{int(value)}°")
        if self.gl_widget is not None:
            self.gl_widget.set_camera(pitch_deg=float(value))

    def _on_slice_slider(self, value: int) -> None:
        self.state.set_slice_fraction(value / 1000.0)

    def _on_view_slice_changed(self, fraction: float) -> None:
        self.state.set_slice_fraction(fraction)

    def _sync_slice(self) -> None:
        frac = self.state.slice_fraction
        lat = self.state.pack.grid["lat_min"] + frac * (self.state.pack.grid["lat_max"] - self.state.pack.grid["lat_min"])
        self.slice_label.setText(f"{lat:.3f}°N")
        self.slice_slider.blockSignals(True)
        self.slice_slider.setValue(int(round(frac * 1000)))
        self.slice_slider.blockSignals(False)
        if self.gl_widget is not None:
            self.gl_widget.set_slice_fraction(frac)
        self.fallback_widget.set_slice_fraction(frac)

    def _on_point_picked(self, lat: float, lon: float, z_km: float) -> None:
        cur = self.state.cursor.current()
        if cur is None or cur.missing:
            self.state.clear_selection()
            return
        self.state.set_selection(lat, lon, z_km)

    def _sync_play_state(self) -> None:
        self.setFocus(Qt.OtherFocusReason) if self.isVisible() else None

    # ---- frame & selection sync --------------------------------------
    def _sync_frame(self) -> None:
        cur = self.state.cursor.current()
        active = self._active_view()
        if cur is None:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
                    w.set_selected_point(None, None, None)
            self.inspector.set_hint()
            self._update_render_status()
            return
        if cur.missing:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
                    w.set_selected_point(None, None, None)
            self.inspector.set_missing(cur)
            self._update_render_status()
            return
        vol = self.state.frame_volume()
        if vol is None:
            for w in (self.gl_widget, self.fallback_widget):
                if w is not None:
                    w.set_volume(None)
            self.inspector.set_missing(cur)
            return
        for w in (self.gl_widget, self.fallback_widget):
            if w is not None and w is not active:
                w.set_volume(vol)
        active.set_volume(vol)
        active.set_slice_fraction(self.state.slice_fraction)
        self._sync_selection()
        self._update_render_status()

    def _sync_selection(self) -> None:
        cur = self.state.cursor.current()
        active = self._active_view()
        sel = self.state.selection
        if cur is None or cur.missing:
            active.set_selected_point(None, None, None)
            return
        if not sel or sel.get("frame_id") != cur.frame_id or sel.get("lat") is None:
            active.set_selected_point(None, None, None)
            self.inspector.set_hint()
            return
        vol = self.state.frame_volume()
        if vol is None:
            self.inspector.set_missing(cur)
            return
        sample = sample_volume(vol, sel["lat"], sel["lon"], sel["z_km"])
        sel["quality"] = sample.quality
        sel["dbz"] = sample.dbz
        active.set_selected_point(sel["lat"], sel["lon"], sel["z_km"])
        self.inspector.set_sample(sample, cur)

    # ---- keyboard -----------------------------------------------------
    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Left:
            self.state.step_cursor(-1, include_missing=True)
            event.accept()
            return
        if key == Qt.Key_Right:
            self.state.step_cursor(1, include_missing=True)
            event.accept()
            return
        if key == Qt.Key_Space:
            self.state.toggle_play()
            event.accept()
            return
        super().keyPressEvent(event)
