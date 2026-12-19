"""OpenGL 3.3 ray-marched reflectivity viewport for Storm Lab.

The renderer is a single fullscreen-triangle fragment shader. It ray-marches a
RGBA8 3D texture built from the offline pack's reflectivity and coverage mask,
draws a crack-free 2D vertical slice texture at the chosen latitude, and puts a
procedural ground plane under the box. Data View keeps the instrument colours
clean; Cinematic View adds lighting and illustrative clouds that are labelled
as illustrative by the overlay.

If an OpenGL 3.3 core context cannot be created, ``rendererFailed`` is emitted
once and the caller should switch to ``FallbackSliceWidget``.
"""
from __future__ import annotations

import math
import statistics
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QPainter,
    QPen,
    QRadialGradient,
    QSurfaceFormat,
    QVector2D,
    QVector3D,
)
from PySide6.QtOpenGL import (
    QOpenGLFunctions_3_3_Core,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..contracts import DerivedVolume
from ..radar.colormap import dbz_to_rgba_volume, legend_entries
from . import (
    AMBER,
    MUTED,
    TEXT,
    CameraState,
    clamp_slice_fraction,
    data_fracs_to_latlonz,
    slice_index,
    slice_latitude,
    slice_rgba,
)

VERTEX_SHADER = """
#version 330 core
out vec2 vUv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vUv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330 core
in vec2 vUv;
out vec4 fragColor;

uniform sampler3D uVolume;
uniform sampler2D uSlice;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamForward;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uFloorY;
uniform float uSliceZ;
uniform float uSliceAxis;
uniform float uTime;
uniform float uCinematic;
uniform float uVolumeGain;
uniform float uSliceAlpha;
uniform float uSteps;
uniform int uHasVolume;
uniform int uHasSlice;

float hash21(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

vec3 skyColor(vec3 d) {
    float h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 low = vec3(0.11, 0.16, 0.21);
    vec3 mid = vec3(0.035, 0.065, 0.10);
    vec3 top = vec3(0.012, 0.026, 0.048);
    vec3 c = mix(mix(low, mid, smoothstep(0.46, 0.56, h)), top, smoothstep(0.56, 0.96, h));
    if (uCinematic > 0.5) {
        vec3 sunDir = normalize(vec3(0.55, 0.36, -0.75));
        float sun = pow(max(dot(d, sunDir), 0.0), 20.0);
        c += vec3(1.0, 0.55, 0.24) * sun * 0.5;
        float haze = pow(1.0 - abs(d.y), 6.0) * 0.10;
        c += vec3(0.38, 0.30, 0.22) * haze;
    }
    return c;
}

vec3 floorColor(vec2 p) {
    float broad = vnoise(p * 0.055);
    float detail = vnoise(p * 0.22 + 11.0);
    float ridge = vnoise(vec2(p.x * 0.09 + 3.0, p.y * 0.035));
    vec3 green = vec3(0.035, 0.070, 0.060);
    vec3 earth = vec3(0.085, 0.105, 0.078);
    vec3 c = mix(green, earth, clamp(broad * 0.75 + detail * 0.25, 0.0, 1.0));
    c += vec3(0.035, 0.040, 0.036) * smoothstep(0.55, 0.85, ridge);
    vec2 kmFine = p / 1.0;
    vec2 kmGrid = p / 5.0;
    float fine = smoothstep(0.485, 0.5, max(abs(fract(kmFine.x) - 0.5), abs(fract(kmFine.y) - 0.5)));
    float grid = smoothstep(0.478, 0.5, max(abs(fract(kmGrid.x) - 0.5), abs(fract(kmGrid.y) - 0.5)));
    c = mix(c, vec3(0.16, 0.20, 0.21), fine * 0.28);
    c = mix(c, vec3(0.30, 0.36, 0.36), grid * 0.42);
    return c;
}

void main() {
    vec2 ndc = vUv * 2.0 - 1.0;
    vec3 ro = uCamPos;
    vec3 rd = normalize(uCamForward + uCamRight * (ndc.x * uTanHalfFov * uAspect) + uCamUp * (ndc.y * uTanHalfFov));

    vec3 col = skyColor(rd);

    // Ground plane with an analytic grid and procedural terrain, fading to haze.
    if (rd.y < -0.0005) {
        float tf = (uFloorY - ro.y) / rd.y;
        if (tf > 0.0) {
            vec2 p = ro.xz + rd.xz * tf;
            float radius = length(p);
            float inside = 1.0 - smoothstep(135.0, 230.0, radius);
            vec3 ground = floorColor(p);
            float fog = exp(-tf * 0.0075);
            vec3 hazeCol = mix(vec3(0.07, 0.10, 0.13), vec3(0.20, 0.17, 0.13), uCinematic * 0.35);
            vec3 floorMix = mix(hazeCol, ground, fog);
            col = mix(col, floorMix, inside * smoothstep(-0.0005, -0.03, rd.y));
        }
    }

    vec4 acc = vec4(0.0);
    float t0 = 0.0;
    float t1 = -1.0;

    if (uHasVolume == 1) {
        vec3 inv = 1.0 / rd;
        vec3 ta = (uBoxMin - ro) * inv;
        vec3 tb = (uBoxMax - ro) * inv;
        vec3 tminv = min(ta, tb);
        vec3 tmaxv = max(ta, tb);
        float tn = max(max(tminv.x, tminv.y), tminv.z);
        float tx = min(min(tmaxv.x, tmaxv.y), tmaxv.z);
        if (tx > max(tn, 0.0)) {
            t0 = max(tn, 0.0);
            t1 = tx;
            float dt = (t1 - t0) / max(1.0, uSteps);
            float jitter = hash21(gl_FragCoord.xy + vec2(uTime * 0.0, 0.0));
            float t = t0 + dt * jitter;
            for (int i = 0; i < 160; i++) {
                if (float(i) >= uSteps || t > t1 || acc.a > 0.985) break;
                vec3 p = ro + rd * t;
                vec3 uvw = (p - uBoxMin) / (uBoxMax - uBoxMin);
                vec4 s = texture(uVolume, uvw);
                float a = s.a * uVolumeGain;
                if (a > 0.0035) {
                    vec3 c = s.rgb;
                    if (uCinematic > 0.5) {
                        float rim = clamp(1.15 - uvw.y, 0.0, 1.0);
                        c = mix(c, c * vec3(1.16, 1.04, 0.92) + vec3(0.11, 0.065, 0.025) * rim, 0.7);
                    } else {
                        c *= 0.94 + 0.14 * uvw.y;
                    }
                    acc.rgb += (1.0 - acc.a) * a * c;
                    acc.a += (1.0 - acc.a) * a;
                }
                t += dt;
            }
            col = col * (1.0 - acc.a) + acc.rgb;
        }
    }

    // Crisp vertical slice: north coordinate (axis 0) or east coordinate (axis 1).
    float sliceCoord = mix(rd.z, rd.x, uSliceAxis);
    float sliceOrigin = mix(ro.z, ro.x, uSliceAxis);
    if (uHasSlice == 1 && uHasVolume == 1 && abs(sliceCoord) > 1e-6) {
        float ts = (uSliceZ - sliceOrigin) / sliceCoord;
        if (ts > 0.0) {
            vec3 p = ro + rd * ts;
            vec3 uvw = (p - uBoxMin) / (uBoxMax - uBoxMin);
            float hcoord = mix(uvw.x, uvw.z, uSliceAxis);
            if (hcoord >= 0.0 && hcoord <= 1.0 && uvw.y >= 0.0 && uvw.y <= 1.0) {
                vec4 sc = texture(uSlice, mix(vec2(uvw.x, uvw.y), vec2(uvw.z, uvw.y), uSliceAxis));
                float sa = sc.a * uSliceAlpha;
                if (sa > 0.004) {
                    vec3 scz = sc.rgb;
                    if (uCinematic > 0.5) {
                        scz = mix(scz, scz * vec3(1.10, 1.02, 0.94), 0.6);
                    }
                    col = mix(col, scz, sa);
                }
            }
        }
    }

    // Very light tone curve; the palette is already display-referred.
    col = max(col, vec3(0.0));
    fragColor = vec4(col, 1.0);
}
"""


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(v):
    n = math.sqrt(_dot(v, v))
    if n < 1e-9:
        return (0.0, 0.0, 1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _qvec(v):
    return QVector3D(float(v[0]), float(v[1]), float(v[2]))


class VolumeRenderWidget(QOpenGLWidget):
    """GPU ray-marched reflectivity volume with a draggable vertical slice."""

    pointPicked = Signal(float, float, float)
    frameRendered = Signal(float)
    rendererFailed = Signal(str)
    sliceFractionChanged = Signal(float)

    TAN_HALF_FOV = math.tan(math.radians(19.0))

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setStencilBufferSize(8)
        fmt.setSamples(0)
        self.setFormat(fmt)
        self.setMinimumSize(520, 380)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.setAccessibleName("Storm Lab 3D radar volume")
        self.setAccessibleDescription(
            "OpenGL 3D reflectivity volume. Left-drag to orbit, wheel to zoom, "
            "double-click to reset, drag the amber slice base to move the slice, click the slice to inspect."
        )
        self._volume: DerivedVolume | None = None
        self._rgba_volume: np.ndarray | None = None
        self._rgba_slice: np.ndarray | None = None
        self._tex_volume_key: tuple | None = None
        self._tex_slice_key: tuple | None = None
        self._tex_volume_dims: tuple | None = None
        self._tex_slice_dims: tuple | None = None
        self._slice_fraction = 0.5
        self._slice_axis = "lat"
        self._threshold_dbz = -999.0
        self._elevation_km: float | None = None
        self._mode_label = ""
        self._cinematic = False
        self._camera = CameraState()
        self._frame_intervals: deque[float] = deque(maxlen=30)
        self._paint_samples: deque[float] = deque(maxlen=30)
        self._last_frame_ts: float | None = None
        self._fps = 0.0
        self._selected: tuple[float, float, float] | None = None
        self._gl_ready = False
        self._failed: str | None = None
        self._reported_failure = False
        self._funcs: QOpenGLFunctions_3_3_Core | None = None
        self._program: QOpenGLShaderProgram | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._uniform_locs: dict[str, int] = {}
        self._vol_tex: QOpenGLTexture | None = None
        self._slice_tex: QOpenGLTexture | None = None
        self._drag_mode: str | None = "idle"  # idle | orbit | slice | pick
        self._press_pos: QPointF | None = None
        self._last_pos: QPointF | None = None
        self._press_camera: CameraState | None = None
        self._press_fraction = 0.5
        self._moved = False
        self._first_frame_started: float | None = None
        self._first_frame_pending = False
        self.first_frame_ms: float | None = None
        self.last_frame_ms = 0.0
        self.frame_count = 0
        self.gl_info: dict = {
            "adapter": "unavailable",
            "vendor": "",
            "renderer": "",
            "version": "",
            "max_texture_size": 0,
            "max_3d_texture_size": 0,
            "is_gpu": False,
            "fallback": False,
            "qt_platform": "",
        }

    # ---- shared API ---------------------------------------------------
    def set_volume(self, volume: DerivedVolume | None) -> None:
        self._volume = volume
        self._tex_volume_key = None
        self._tex_slice_key = None
        self._rgba_volume = None
        self._rgba_slice = None
        if volume is None:
            self._first_frame_pending = False
            self._first_frame_started = None
        else:
            self._first_frame_started = time.perf_counter()
            self._first_frame_pending = True
        self.update()

    def volume(self) -> DerivedVolume | None:
        return self._volume

    def set_slice_fraction(self, fraction: float) -> None:
        new = clamp_slice_fraction(fraction)
        if abs(new - self._slice_fraction) > 1e-6:
            self._slice_fraction = new
            self._tex_slice_key = None
            self.update()
            self.sliceFractionChanged.emit(self._slice_fraction)

    def slice_fraction(self) -> float:
        return self._slice_fraction

    def set_slice_axis(self, axis: str) -> None:
        axis = "lon" if str(axis).lower().startswith("lon") else "lat"
        if axis != self._slice_axis:
            self._slice_axis = axis
            self._tex_slice_key = None
            self.update()
            self.sliceFractionChanged.emit(self._slice_fraction)

    def slice_axis(self) -> str:
        return self._slice_axis

    def set_threshold_dbz(self, value: float) -> None:
        try:
            val = float(value)
        except (TypeError, ValueError):
            val = -999.0
        if abs(val - self._threshold_dbz) > 1e-6:
            self._threshold_dbz = val
            self._tex_volume_key = None
            self._tex_slice_key = None
            self.update()

    def threshold_dbz(self) -> float:
        return self._threshold_dbz

    def set_elevation_km(self, km: float | None) -> None:
        try:
            val = None if km is None else float(km)
        except (TypeError, ValueError):
            val = None
        if self._volume is not None and val is not None:
            val = max(self._volume.z_min_km, min(self._volume.z_max_km, val))
        self._elevation_km = val
        self.update()

    def elevation_km(self) -> float | None:
        return self._elevation_km

    def set_mode_label(self, label: str) -> None:
        self._mode_label = str(label or "")
        self.update()

    def telemetry(self) -> dict:
        info = dict(self.gl_info or {})
        info.update({
            "fallback": False,
            "fps": self._fps,
            "paint_ms_median": statistics.median(self._paint_samples) if self._paint_samples else self.last_frame_ms,
            "last_frame_ms": self.last_frame_ms,
            "frame_count": self.frame_count,
            "slice_axis": self._slice_axis,
            "threshold_dbz": self._threshold_dbz,
            "elevation_km": self._elevation_km,
        })
        return info

    def set_cinematic(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._cinematic:
            return
        self._cinematic = enabled
        self._tex_volume_key = None
        self._tex_slice_key = None
        self.update()

    def cinematic(self) -> bool:
        return self._cinematic

    def preset_view(self, name: str) -> None:
        presets = {
            "orbit": CameraState(-38.0, 24.0, 1.0),
            "overhead": CameraState(0.0, 84.0, 1.22),
            "side": CameraState(-80.0, 6.0, 1.06),
        }
        self._camera = presets.get(str(name).lower(), presets["orbit"]).copy()
        self.update()

    def reset_view(self) -> None:
        self.preset_view("orbit")

    def set_camera(self, azimuth_deg: float | None = None, pitch_deg: float | None = None,
                   zoom: float | None = None) -> None:
        if azimuth_deg is not None:
            self._camera.azimuth_deg = float(azimuth_deg)
        if pitch_deg is not None:
            self._camera.pitch_deg = max(2.0, min(86.0, float(pitch_deg)))
        if zoom is not None:
            self._camera.zoom = max(0.42, min(2.8, float(zoom)))
        self.update()

    def camera(self) -> CameraState:
        return self._camera.copy()

    def set_selected_point(self, lat: float | None, lon: float | None, z_km: float | None) -> None:
        if lat is None or lon is None or z_km is None:
            self._selected = None
        else:
            self._selected = (float(lat), float(lon), float(z_km))
        self.update()

    # ---- geometry / camera math --------------------------------------
    def _box(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        vol = self._volume
        if vol is None:
            return (-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)
        w = max(1.0, (vol.nx - 1) * vol.dx_km)
        h = max(1.0, (vol.nz - 1) * vol.dz_km)
        d = max(1.0, (vol.ny - 1) * vol.dy_km)
        return (-w / 2.0, -h / 2.0, -d / 2.0), (w / 2.0, h / 2.0, d / 2.0)

    def _camera_basis(self):
        bmin, bmax = self._box()
        h = bmax[1] - bmin[1]
        w = bmax[0] - bmin[0]
        d = bmax[2] - bmin[2]
        target = (0.0, -0.08 * h, 0.0)
        base_dist = 1.34 * max(w, d, h * 1.55)
        dist = base_dist * self._camera.zoom
        az = math.radians(self._camera.azimuth_deg)
        pitch = math.radians(self._camera.pitch_deg)
        pos = (
            target[0] + dist * math.cos(pitch) * math.sin(az),
            target[1] + dist * math.sin(pitch),
            target[2] + dist * math.cos(pitch) * math.cos(az),
        )
        forward = _norm((target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]))
        right = _norm(_cross(forward, (0.0, 1.0, 0.0)))
        up = _norm(_cross(right, forward))
        return pos, right, up, forward, bmin, bmax

    def _ray(self, x: float, y: float):
        w = max(1, self.width())
        h = max(1, self.height())
        pos, right, up, forward, _, _ = self._camera_basis()
        ndc_x = (x / w) * 2.0 - 1.0
        ndc_y = 1.0 - (y / h) * 2.0
        aspect = w / h
        dx = forward[0] + right[0] * ndc_x * self.TAN_HALF_FOV * aspect + up[0] * ndc_y * self.TAN_HALF_FOV
        dy = forward[1] + right[1] * ndc_x * self.TAN_HALF_FOV * aspect + up[1] * ndc_y * self.TAN_HALF_FOV
        dz = forward[2] + right[2] * ndc_x * self.TAN_HALF_FOV * aspect + up[2] * ndc_y * self.TAN_HALF_FOV
        return pos, _norm((dx, dy, dz))

    def _project(self, point: tuple[float, float, float]) -> QPointF | None:
        pos, right, up, forward, _, _ = self._camera_basis()
        rel = (point[0] - pos[0], point[1] - pos[1], point[2] - pos[2])
        depth = _dot(rel, forward)
        if depth <= 0.02:
            return None
        w = max(1, self.width())
        h = max(1, self.height())
        aspect = w / h
        nx = _dot(rel, right) / (depth * self.TAN_HALF_FOV * aspect)
        ny = _dot(rel, up) / (depth * self.TAN_HALF_FOV)
        return QPointF((nx * 0.5 + 0.5) * w, (1.0 - (ny * 0.5 + 0.5)) * h)

    def slice_world_z(self) -> float:
        bmin, bmax = self._box()
        if self._slice_axis == "lon":
            return bmin[0] + clamp_slice_fraction(self._slice_fraction) * (bmax[0] - bmin[0])
        return bmin[2] + clamp_slice_fraction(self._slice_fraction) * (bmax[2] - bmin[2])

    def pick_data_point(self, x: float, y: float) -> tuple[float, float, float] | None:
        """Intersect the mouse ray with the slice plane and return lat, lon, z_km."""
        vol = self._volume
        if vol is None:
            return None
        origin, direction = self._ray(x, y)
        bmin, bmax = self._box()
        plane = self.slice_world_z()
        if self._slice_axis == "lon":
            if abs(direction[0]) < 1e-6:
                return None
            t = (plane - origin[0]) / direction[0]
            if t <= 0.0:
                return None
            p = (plane, origin[1] + direction[1] * t, origin[2] + direction[2] * t)
            mx = 0.03 * (bmax[0] - bmin[0])
            my = 0.03 * (bmax[1] - bmin[1])
            mz = 0.03 * (bmax[2] - bmin[2])
            if not (bmin[1] - my <= p[1] <= bmax[1] + my and bmin[2] - mz <= p[2] <= bmax[2] + mz):
                return None
            yf = max(0.0, min(1.0, (p[1] - bmin[1]) / (bmax[1] - bmin[1])))
            zf = max(0.0, min(1.0, (p[2] - bmin[2]) / (bmax[2] - bmin[2])))
            return data_fracs_to_latlonz(vol, self._slice_fraction, yf, zf)
        if abs(direction[2]) < 1e-6:
            return None
        t = (plane - origin[2]) / direction[2]
        if t <= 0.0:
            return None
        p = (origin[0] + direction[0] * t, origin[1] + direction[1] * t, plane)
        mx = 0.03 * (bmax[0] - bmin[0])
        my = 0.03 * (bmax[1] - bmin[1])
        if not (bmin[0] - mx <= p[0] <= bmax[0] + mx and bmin[1] - my <= p[1] <= bmax[1] + my):
            return None
        xf = max(0.0, min(1.0, (p[0] - bmin[0]) / (bmax[0] - bmin[0])))
        yf = max(0.0, min(1.0, (p[1] - bmin[1]) / (bmax[1] - bmin[1])))
        return data_fracs_to_latlonz(vol, xf, yf, self._slice_fraction)

    # ---- Qt GL lifecycle ---------------------------------------------
    def initializeGL(self) -> None:
        program = None
        vao = None
        try:
            ctx = self.context()
            fmt = ctx.format() if ctx is not None else None
            if ctx is None or not ctx.isValid() or fmt is None or fmt.majorVersion() < 3 or (
                fmt.majorVersion() == 3 and fmt.minorVersion() < 3
            ):
                raise RuntimeError(
                    "OpenGL 3.3 core is not available"
                    + (f" (context {fmt.majorVersion()}.{fmt.minorVersion()})" if fmt is not None else "")
                )
            funcs = QOpenGLFunctions_3_3_Core()
            if not funcs.initializeOpenGLFunctions():
                raise RuntimeError("OpenGL 3.3 functions could not be initialized")
            self._funcs = funcs
            renderer = str(funcs.glGetString(0x1F01) or "")
            vendor = str(funcs.glGetString(0x1F00) or "")
            version = str(funcs.glGetString(0x1F02) or "")
            try:
                max_tex = int(funcs.glGetIntegerv(0x0D33))
                max_3d = int(funcs.glGetIntegerv(0x8073))
            except Exception:
                max_tex, max_3d = 0, 0
            software = any(tag in renderer.lower() for tag in ("llvmpipe", "softpipe", "swiftshader", "software"))
            self.gl_info = {
                "adapter": renderer or vendor or "OpenGL",
                "vendor": vendor,
                "renderer": renderer,
                "version": version,
                "max_texture_size": max_tex,
                "max_3d_texture_size": max_3d,
                "is_gpu": not software,
                "fallback": False,
                "qt_platform": QGuiApplication.platformName(),
            }
            program = QOpenGLShaderProgram(self)
            if not program.addShaderFromSourceCode(QOpenGLShader.Vertex, VERTEX_SHADER):
                raise RuntimeError("Vertex shader compile failed: " + program.log())
            if not program.addShaderFromSourceCode(QOpenGLShader.Fragment, FRAGMENT_SHADER):
                raise RuntimeError("Fragment shader compile failed: " + program.log())
            if not program.link():
                raise RuntimeError("Shader link failed: " + program.log())
            vao = QOpenGLVertexArrayObject(self)
            if not vao.create():
                raise RuntimeError("Could not create a vertex array object")
            self._program = program
            self._vao = vao
            self._uniform_locs = {
                name: program.uniformLocation(name) for name in (
                    "uVolume", "uSlice", "uCamPos", "uCamRight", "uCamUp", "uCamForward",
                    "uBoxMin", "uBoxMax", "uTanHalfFov", "uAspect", "uFloorY", "uSliceZ", "uSliceAxis",
                    "uTime", "uCinematic", "uVolumeGain", "uSliceAlpha", "uSteps", "uHasVolume", "uHasSlice",
                )
            }
            self._gl_ready = True
        except Exception as exc:  # noqa: BLE001 - report to the caller for 2D fallback
            # Release any partially created GL objects before falling back.
            for obj in (vao, program):
                if obj is not None:
                    try:
                        obj.release()
                    except Exception:
                        pass
                    try:
                        obj.deleteLater()
                    except Exception:
                        pass
            self._vao = None
            self._program = None
            self._uniform_locs = {}
            self._destroy_textures()
            self._gl_ready = False
            self._fail(f"GPU renderer unavailable: {exc}")

    def _fail(self, message: str) -> None:
        self._failed = message
        if not self._reported_failure:
            self._reported_failure = True
            self.rendererFailed.emit(message)

    def _destroy_textures(self) -> None:
        for attr in ("_vol_tex", "_slice_tex"):
            tex = getattr(self, attr, None)
            if tex is not None:
                try:
                    tex.destroy()
                except Exception:
                    pass
                try:
                    tex.deleteLater()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._tex_volume_dims = None
        self._tex_slice_dims = None
        self._tex_volume_key = None
        self._tex_slice_key = None
        self._rgba_volume = None
        self._rgba_slice = None

    def _destroy_gl_resources(self) -> None:
        """Release textures, VAO and shader program with a current GL context.

        Safe to call when the widget was never shown or the GL context failed.
        """
        has_context = False
        try:
            ctx = self.context()
            if ctx is not None and ctx.isValid():
                self.makeCurrent()
                has_context = True
        except Exception:
            has_context = False
        self._destroy_textures()
        for attr in ("_vao", "_program"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
                try:
                    obj.deleteLater()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._uniform_locs = {}
        self._gl_ready = False
        if has_context:
            try:
                self.doneCurrent()
            except Exception:
                pass

    def _ensure_volume_texture(self, rgba: np.ndarray) -> None:
        ny, nz, nx = rgba.shape[:3]
        if self._vol_tex is None or self._tex_volume_dims != (nx, nz, ny):
            if self._vol_tex is not None:
                self._vol_tex.destroy()
            tex = QOpenGLTexture(QOpenGLTexture.Target.Target3D)
            tex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
            tex.setSize(nx, nz, ny)
            tex.setMipLevels(1)
            tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
            tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            tex.allocateStorage()
            self._vol_tex = tex
            self._tex_volume_dims = (nx, nz, ny)
        self._vol_tex.bind(0)
        self._vol_tex.setData(QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8,
                              np.ascontiguousarray(rgba).tobytes())

    def _ensure_slice_texture(self, rgba: np.ndarray) -> None:
        nz, nx = rgba.shape[:2]
        if self._slice_tex is None or self._tex_slice_dims != (nx, nz):
            if self._slice_tex is not None:
                self._slice_tex.destroy()
            tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            tex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
            tex.setSize(nx, nz)
            tex.setMipLevels(1)
            tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
            tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            tex.allocateStorage()
            self._slice_tex = tex
            self._tex_slice_dims = (nx, nz)
        self._slice_tex.bind(1)
        self._slice_tex.setData(QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8,
                                np.ascontiguousarray(rgba).tobytes())

    def _upload_pending(self) -> None:
        vol = self._volume
        if vol is None:
            return
        vkey = (vol.frame_id, self._cinematic, round(self._threshold_dbz, 3))
        if vkey != self._tex_volume_key or self._rgba_volume is None:
            # Texture memory layout: depth=north (y), height=up (z), width=east (x).
            rgba = dbz_to_rgba_volume(vol.dbz, vol.quality, accessible=False)
            if self._threshold_dbz > -900.0:
                below = np.isfinite(vol.dbz) & (vol.dbz < float(self._threshold_dbz))
                rgba = rgba.copy()
                rgba[below, 3] = 0
            self._rgba_volume = np.ascontiguousarray(np.transpose(rgba, (1, 0, 2, 3)))
            self._tex_volume_key = vkey
            self._tex_slice_key = None
        self._ensure_volume_texture(self._rgba_volume)

        axis = self._slice_axis
        skey = (vol.frame_id, axis, round(self._slice_fraction, 6), self._cinematic, round(self._threshold_dbz, 3))
        if skey != self._tex_slice_key or self._rgba_slice is None:
            if axis == "lat" and self._threshold_dbz <= -900.0:
                self._rgba_slice = slice_rgba(vol, self._slice_fraction, cinematic=self._cinematic)
            else:
                from .fallback import slice_rgba_axis

                self._rgba_slice = slice_rgba_axis(vol, self._slice_fraction, axis=axis,
                                                   cinematic=self._cinematic, threshold_dbz=self._threshold_dbz)
            self._tex_slice_key = skey
        self._ensure_slice_texture(self._rgba_slice)

    def paintGL(self) -> None:
        if not self._gl_ready or self._funcs is None or self._program is None or self._vao is None:
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#08111c"))
            p.setPen(QColor(TEXT))
            p.drawText(self.rect(), Qt.AlignCenter, "GPU renderer unavailable — use the 2D slice fallback.")
            p.end()
            return

        paint_t0 = time.perf_counter()
        funcs = self._funcs
        dpr = max(1.0, float(self.devicePixelRatioF()))
        fw = max(1, int(round(self.width() * dpr)))
        fh = max(1, int(round(self.height() * dpr)))
        funcs.glViewport(0, 0, fw, fh)
        funcs.glDisable(0x0B71)   # GL_DEPTH_TEST
        funcs.glDisable(0x0B44)   # GL_CULL_FACE
        funcs.glDisable(0x0BE2)   # GL_BLEND
        funcs.glClearColor(0.031, 0.067, 0.110, 1.0)
        funcs.glClear(0x4000 | 0x0100)

        vol = self._volume
        upload_ok = True
        if vol is not None:
            try:
                self._upload_pending()
            except Exception as exc:  # noqa: BLE001
                upload_ok = False
                self._fail(f"Texture upload failed: {exc}")

        if vol is not None and upload_ok:
            pos, right, up, forward, bmin, bmax = self._camera_basis()
            floor_y = bmin[1] - 0.6
            slice_z = self.slice_world_z()
            slice_axis_flag = 1.0 if self._slice_axis == "lon" else 0.0
            program = self._program
            program.bind()
            locs = self._uniform_locs

            def setu(name: str, value) -> None:
                loc = locs.get(name, -1)
                if loc is None or loc < 0:
                    return
                if isinstance(value, bool):
                    program.setUniformValue1i(loc, int(value))
                elif isinstance(value, int):
                    program.setUniformValue1i(loc, value)
                elif isinstance(value, float):
                    program.setUniformValue1f(loc, value)
                else:
                    program.setUniformValue(loc, value)

            setu("uVolume", 0)
            setu("uSlice", 1)
            setu("uCamPos", _qvec(pos))
            setu("uCamRight", _qvec(right))
            setu("uCamUp", _qvec(up))
            setu("uCamForward", _qvec(forward))
            setu("uBoxMin", _qvec(bmin))
            setu("uBoxMax", _qvec(bmax))
            setu("uTanHalfFov", float(self.TAN_HALF_FOV))
            setu("uAspect", float(self.width() / max(1, self.height())))
            setu("uFloorY", float(floor_y))
            setu("uSliceZ", float(slice_z))
            setu("uSliceAxis", float(slice_axis_flag))
            setu("uTime", float(time.monotonic() % 1000.0))
            setu("uCinematic", 1.0 if self._cinematic else 0.0)
            setu("uVolumeGain", 0.031 if self._cinematic else 0.022)
            setu("uSliceAlpha", 0.985)
            setu("uSteps", 128.0)
            setu("uHasVolume", 1)
            setu("uHasSlice", 1 if self._rgba_slice is not None else 0)
            if self._vol_tex is not None:
                self._vol_tex.bind(0)
            if self._slice_tex is not None:
                self._slice_tex.bind(1)
            self._vao.bind()
            funcs.glDrawArrays(0x0004, 0, 3)  # GL_TRIANGLES
            self._vao.release()
            program.release()

        # ---- QPainter overlay: frame, slice edge, marker, labels ---------
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing, True)
            if vol is not None and upload_ok:
                self._paint_overlay_depth(p, bmin, bmax, slice_z)
            else:
                p.setPen(QColor(TEXT))
                f = QFont(); f.setPointSize(13); f.setBold(True); p.setFont(f)
                p.drawText(self.rect(), Qt.AlignCenter, "NO FRAME AT THIS TIME\nNo observation is displayed for a missing slot.")
        finally:
            p.end()

        now = time.perf_counter()
        frame_ms = (now - paint_t0) * 1000.0
        self.last_frame_ms = frame_ms
        self._paint_samples.append(frame_ms)
        if self._last_frame_ts is not None and now > self._last_frame_ts:
            self._frame_intervals.append(now - self._last_frame_ts)
            recent = list(self._frame_intervals)[-12:]
            if recent:
                avg = sum(recent) / len(recent)
                self._fps = (1.0 / avg) if avg > 0 else 0.0
        self._last_frame_ts = now
        self.frame_count += 1
        if self._first_frame_pending and self._first_frame_started is not None:
            self._first_frame_pending = False
            self.first_frame_ms = (now - self._first_frame_started) * 1000.0
        self.frameRendered.emit(frame_ms)

    def _paint_overlay_depth(self, p: QPainter, bmin, bmax, slice_z: float) -> None:
        self._paint_overlay(p, bmin, bmax, slice_z)

    def _paint_overlay(self, p: QPainter, bmin, bmax, slice_z: float) -> None:
        w, h = self.width(), self.height()
        dim = QColor(150, 190, 220, 56)
        # Ground footprint and box wireframe.
        corners = [
            (bmin[0], bmin[1], bmin[2]), (bmax[0], bmin[1], bmin[2]),
            (bmax[0], bmin[1], bmax[2]), (bmin[0], bmin[1], bmax[2]),
            (bmin[0], bmax[1], bmin[2]), (bmax[0], bmax[1], bmin[2]),
            (bmax[0], bmax[1], bmax[2]), (bmin[0], bmax[1], bmax[2]),
        ]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(dim, 1.0))
        for a, b in edges:
            pa, pb = self._project(corners[a]), self._project(corners[b])
            if pa is not None and pb is not None:
                p.drawLine(pa, pb)

        # Selected vertical slice outline (lat axis: north const; lon axis: east const).
        if self._slice_axis == "lon":
            sp = [
                (slice_z, bmin[1], bmin[2]), (slice_z, bmin[1], bmax[2]),
                (slice_z, bmax[1], bmax[2]), (slice_z, bmax[1], bmin[2]),
            ]
            base_mid = self._project((slice_z, bmin[1], 0.0))
            top_mid = self._project((slice_z, bmax[1], 0.0))
        else:
            sp = [
                (bmin[0], bmin[1], slice_z), (bmax[0], bmin[1], slice_z),
                (bmax[0], bmax[1], slice_z), (bmin[0], bmax[1], slice_z),
            ]
            base_mid = self._project((0.0, bmin[1], slice_z))
            top_mid = self._project((0.0, bmax[1], slice_z))
        pp = [self._project(q) for q in sp]
        if all(q is not None for q in pp):
            p.setPen(QPen(QColor(AMBER), 1.8))
            for i in range(4):
                p.drawLine(pp[i], pp[(i + 1) % 4])
            if base_mid is not None and top_mid is not None:
                # Handles on the base line signal that the slice can be dragged.
                p.setBrush(QColor(AMBER))
                p.setPen(Qt.NoPen)
                handle2 = QPointF((base_mid.x() + top_mid.x()) / 2.0, (base_mid.y() + top_mid.y()) / 2.0)
                for pt in (base_mid, handle2):
                    p.drawEllipse(pt, 3.2, 3.2)

        # Horizontal elevation lock plane (amber dashed outline).
        if self._elevation_km is not None and self._volume is not None:
            v = self._volume
            yf = (self._elevation_km - v.z_min_km) / max(1e-6, v.z_max_km - v.z_min_km)
            ey = bmin[1] + max(0.0, min(1.0, yf)) * (bmax[1] - bmin[1])
            ep = [
                (bmin[0], ey, bmin[2]), (bmax[0], ey, bmin[2]),
                (bmax[0], ey, bmax[2]), (bmin[0], ey, bmax[2]),
            ]
            epp = [self._project(q) for q in ep]
            if all(q is not None for q in epp):
                pen = QPen(QColor(AMBER), 1.2, Qt.DashLine)
                p.setPen(pen)
                for i in range(4):
                    p.drawLine(epp[i], epp[(i + 1) % 4])
                p.drawText(int(epp[0].x()) + 4, int(epp[0].y()) - 4,
                           f"ELEVATION LOCK {self._elevation_km:.1f} km MSL")

        # Selected data point marker.
        if self._selected is not None and self._volume is not None:
            vol = self._volume
            lat, lon, z_km = self._selected
            xf = (lon - vol.lon_min) / (vol.lon_max - vol.lon_min)
            yf = (z_km - vol.z_min_km) / (vol.z_max_km - vol.z_min_km)
            zf = (lat - vol.lat_min) / (vol.lat_max - vol.lat_min)
            pt = self._project((bmin[0] + xf * (bmax[0] - bmin[0]),
                                bmin[1] + yf * (bmax[1] - bmin[1]),
                                bmin[2] + zf * (bmax[2] - bmin[2])))
            if pt is not None:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(AMBER), 2.2))
                p.drawEllipse(pt, 7.5, 7.5)
                p.drawLine(QPointF(pt.x() - 12, pt.y()), QPointF(pt.x() + 12, pt.y()))
                p.drawLine(QPointF(pt.x(), pt.y() - 12), QPointF(pt.x(), pt.y() + 12))

        # Cinematic illustrative clouds: soft layered screen-space puffs, clearly
        # labelled. Solid translucent ellipses are used instead of QPainter
        # gradients because gradients are unreliable on QOpenGLWidget backends.
        if self._cinematic:
            p.save()
            p.setClipRect(QRectF(0, 0, w, h * 0.40))
            p.setPen(Qt.NoPen)
            for cx, cy, rx, ry in (
                (0.17, 0.17, 150, 44), (0.40, 0.09, 170, 40), (0.66, 0.15, 180, 46),
                (0.88, 0.23, 125, 36), (0.52, 0.25, 115, 30),
            ):
                centre = QPointF(w * cx, h * cy)
                for scale, alpha in ((1.0, 8), (0.86, 11), (0.70, 14), (0.53, 17), (0.36, 14)):
                    p.setBrush(QColor(208, 218, 232, alpha))
                    p.drawEllipse(centre, rx * scale, ry * scale)
            p.restore()

        # Text chrome.
        small = QFont(); small.setPointSize(8); small.setBold(True); p.setFont(small)
        p.setPen(QColor(AMBER))
        view = "CINEMATIC VIEW" if self._cinematic else "DATA VIEW"
        vol = self._volume
        mode = self._mode_label or ("LIVE NEXRAD" if (vol is not None and getattr(vol.scan, "is_live", False)) else "HISTORICAL REPLAY")
        p.drawText(16, 24, f"{mode}  ·  {view}")
        p.setPen(QColor(MUTED))
        f2 = QFont(); f2.setPointSize(8); p.setFont(f2)
        station = vol.scan.station if vol is not None else "KTLX"
        if vol is not None:
            if self._slice_axis == "lon":
                lon0 = vol.lon_min + clamp_slice_fraction(self._slice_fraction) * (vol.lon_max - vol.lon_min)
                slice_txt = f"slice {abs(lon0):.3f}°W (N–S cut)"
            else:
                lat0 = slice_latitude(vol, self._slice_fraction)
                slice_txt = f"slice {lat0:.3f}°N"
        else:
            slice_txt = "no slice"
        thr = f" · ≥ {self._threshold_dbz:g} dBZ" if self._threshold_dbz > -900.0 else ""
        p.drawText(16, 40, f"{station} reflectivity · dBZ · {slice_txt} · height MSL{thr}")
        if self._cinematic:
            p.setPen(QColor(AMBER))
            p.drawText(16, 58, "ILLUSTRATIVE CLOUDS — NOT MEASURED")
        # Compass: screen direction of north at the box centre (north = +z).
        o = self._project((0.0, bmin[1], 0.0))
        npt = self._project((0.0, bmin[1], bmax[2] * 0.75))
        if o is not None and npt is not None:
            dx, dy = npt.x() - o.x(), npt.y() - o.y()
            ln = math.hypot(dx, dy) or 1.0
            dx, dy = dx / ln * 20.0, dy / ln * 20.0
            cx, cy = w - 42.0, 42.0
            p.setPen(QPen(QColor(TEXT), 1.6))
            p.drawLine(QPointF(cx - dx, cy - dy), QPointF(cx + dx, cy + dy))
            p.setBrush(QColor(AMBER)); p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(cx + dx, cy + dy), 3.5, 3.5)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(cx - 16, cy - 34, 32, 16), Qt.AlignCenter, "N")
        # Compact dBZ legend.
        entries = legend_entries(False)
        x = w - 92.0
        top = max(72.0, h * 0.22)
        bar_h = min(240.0, h - top - 70.0)
        if bar_h > 60:
            step_h = bar_h / len(entries)
            p.setPen(QColor(TEXT))
            p.drawText(int(x - 6), int(top - 22), "Reflectivity")
            p.setPen(QColor(MUTED))
            p.drawText(int(x - 6), int(top - 9), "dBZ")
            for i, (dbz, color) in enumerate(entries):
                y = top + bar_h - (i + 1) * step_h
                p.fillRect(QRectF(x, y, 13.0, step_h + 0.6), QColor(color))
                if dbz in (10, 25, 40, 55, 70):
                    p.setPen(QColor(TEXT))
                    p.drawText(int(x + 19), int(y + step_h + 1), str(dbz))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 46), 1.0))
            p.drawRect(QRectF(x, top, 13.0, bar_h))

    # ---- mouse / keyboard interaction --------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._press_pos = event.position()
            self._last_pos = event.position()
            self._press_camera = self._camera.copy()
            self._press_fraction = self._slice_fraction
            self._moved = False
            centre = self._project((0.0, 0.0, self.slice_world_z()))
            if centre is not None and abs(event.position().x() - centre.x()) <= 16.0 and self._volume is not None:
                # Dragging on the slice plane moves the slice north/south. A click
                # without movement still inspects the point.
                self._drag_mode = "slice_click"
            else:
                self._drag_mode = "orbit"
            self.setFocus(Qt.MouseFocusReason)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._press_pos is None or self._press_camera is None:
            return
        pos = event.position()
        dx = pos.x() - self._press_pos.x()
        dy = pos.y() - self._press_pos.y()
        if abs(dx) + abs(dy) > 3.0:
            self._moved = True
        if self._drag_mode == "orbit" and (event.buttons() & Qt.LeftButton):
            cam = self._press_camera.copy()
            cam.azimuth_deg = cam.azimuth_deg - dx * 0.32
            cam.pitch_deg = max(2.0, min(86.0, cam.pitch_deg + dy * 0.26))
            self._camera = cam
            self.update()
            event.accept()
            return
        if self._drag_mode == "slice_click" and (event.buttons() & Qt.LeftButton) and self._moved:
            # Vertical drag on the slice: screen up is roughly north.
            new_frac = self._press_fraction - dy / max(120.0, self.height() * 0.72)
            self.set_slice_fraction(new_frac)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._drag_mode:
            if not self._moved:
                picked = self.pick_data_point(event.position().x(), event.position().y())
                if picked is not None:
                    self.pointPicked.emit(float(picked[0]), float(picked[1]), float(picked[2]))
            self._drag_mode = "idle"
            self._press_pos = None
            self._last_pos = None
            self._press_camera = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta:
            factor = math.exp(-delta / 720.0)
            self._camera.zoom = max(0.42, min(2.8, self._camera.zoom * factor))
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def closeEvent(self, event) -> None:
        self._destroy_gl_resources()
        super().closeEvent(event)


__all__ = ["VolumeRenderWidget"]
