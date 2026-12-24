"""OpenGL 3.3 GPU ray-marched volumetric reflectivity viewport for Storm Lab.

A single fullscreen-triangle fragment shader ray-marches a smooth RGBA8 3D
texture built from the reflectivity volume and coverage mask. It uses
front-to-back Beer-Lambert compositing with hash ray jittering, gradient /
ambient-occlusion shading, lightning-flash subsurface scattering uniforms,
a hardware RHI cut-plane, and a dark radar baseplate with range rings and
azimuth spokes.

QPainter overlays add altitude ticks, tracked storm-cell motion vectors and
forecast cones, cell badges and lightning halos on top of the GL frame.

If an OpenGL 3.3 core context cannot be created, ``rendererFailed`` is emitted
once and the caller should switch to ``FallbackSliceWidget``.
"""
from __future__ import annotations

import math
import statistics
import time
from collections import deque

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QSurfaceFormat,
    QVector3D,
    QVector4D,
)
from PySide6.QtOpenGL import (
    QOpenGLFunctions_3_3_Core,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..contracts import DerivedVolume, LightningStrike, StormCellTrack
from ..radar.colormap import (
    PRODUCT_VELOCITY,
    dbz_to_rgb,
    dbz_to_rgba_volume,
    legend_entries_for_product,
    normalize_product,
    product_title_units,
    product_to_rgb,
    radar_product,
    velocity_to_rgb,
    velocity_to_rgba_volume,
)
from ..radar.storm_cells import destination_point, format_cell_badge, haversine_nm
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

ACCENT_HEX = "#2dd4bf"
LIGHTNING_HEX = "#e0f2fe"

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
uniform sampler3D uTint;
uniform sampler2D uSlice;
uniform sampler2D uRhiSlice;
uniform int uDualField;
uniform float uDualMix;
uniform vec3 uClipMin;
uniform vec3 uClipMax;
uniform int uRhiEnabled;
uniform vec3 uRhiOrigin;
uniform vec3 uRhiNormal;
uniform vec3 uRhiAlong;
uniform float uRhiLength;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamForward;
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uFloorY;
uniform float uBaseRadius;
uniform float uSliceZ;
uniform float uSliceAxis;
uniform float uTime;
uniform float uCinematic;
uniform float uVolumeGain;
uniform float uDensity;
uniform float uSliceAlpha;
uniform float uSteps;
uniform float uExposure;
uniform float uClipEnabled;
uniform vec4 uClipPlane;          // xyz normal, w offset: keep dot(p, n) + w <= 0
uniform int uHasVolume;
uniform int uHasSlice;
uniform int uLightningCount;
uniform vec3 uLightningPos[8];
uniform float uLightningIntensity[8];
uniform int uShowLightning;
uniform int uShowBaseplate;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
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
    vec3 low = vec3(0.055, 0.082, 0.125);
    vec3 mid = vec3(0.022, 0.040, 0.064);
    vec3 top = vec3(0.008, 0.016, 0.030);
    vec3 c = mix(mix(low, mid, smoothstep(0.46, 0.56, h)), top, smoothstep(0.56, 0.96, h));
    if (uCinematic > 0.5) {
        vec3 sunDir = normalize(vec3(0.55, 0.36, -0.75));
        float sun = pow(max(dot(d, sunDir), 0.0), 20.0);
        c += vec3(1.0, 0.55, 0.24) * sun * 0.35;
        float haze = pow(1.0 - abs(d.y), 6.0) * 0.07;
        c += vec3(0.30, 0.26, 0.22) * haze;
    }
    return c;
}

vec3 terrainColor(vec2 p) {
    float broad = vnoise(p * 0.055);
    float detail = vnoise(p * 0.22 + 11.0);
    vec3 slate = vec3(0.020, 0.038, 0.056);
    vec3 earth = vec3(0.048, 0.062, 0.070);
    vec3 c = mix(slate, earth, clamp(broad * 0.7 + detail * 0.3, 0.0, 1.0));
    return c;
}

vec3 baseplateColor(vec2 p) {
    // Dark circular radar baseplate with topographic contour, 25/50/75 NM
    // concentric range rings and 12 radial azimuth spokes.
    float r = length(p);
    float radius = max(1.0, uBaseRadius);
    float rn = r / radius;
    float disc = 1.0 - smoothstep(0.95, 1.0, rn);
    float broad = vnoise(p * 0.045);
    vec3 c = mix(vec3(0.022, 0.040, 0.056), vec3(0.040, 0.060, 0.072), broad);
    // Subtle topographic contour bands.
    float contour = abs(fract(rn * 8.0 + vnoise(p * 0.06) * 0.9) - 0.5);
    c += vec3(0.018, 0.032, 0.042) * smoothstep(0.10, 0.0, contour) * 0.45;
    // Range rings at 25, 50, 75 NM (one third spacing out to the plate edge).
    float rn3 = rn * 3.0;
    float ringLine = abs(fract(rn3 + 0.5) - 0.5);
    float ringMask = smoothstep(0.020, 0.0, ringLine) * smoothstep(0.02, 0.06, rn);
    c = mix(c, vec3(0.20, 0.72, 0.68), ringMask * 0.62);
    // Thin azimuth spokes every 30 degrees (angular distance in world units).
    float ang = atan(p.x, p.y);
    float sectorPos = abs(fract((ang + 3.14159265) / 6.2831853 * 12.0 + 0.5) - 0.5);
    float angularDist = sectorPos * (6.2831853 / 12.0) * max(rn, 0.06);
    float spokeMask = smoothstep(0.008, 0.0, angularDist) * smoothstep(0.16, 0.22, rn) * step(rn, 0.97);
    c = mix(c, vec3(0.16, 0.52, 0.52), spokeMask * 0.38);
    // Outer rim.
    c = mix(c, vec3(0.20, 0.78, 0.72), smoothstep(0.018, 0.0, abs(rn - 0.97)) * 0.65);
    return c * disc;
}

void main() {
    vec2 ndc = vUv * 2.0 - 1.0;
    vec3 ro = uCamPos;
    vec3 rd = normalize(uCamForward + uCamRight * (ndc.x * uTanHalfFov * uAspect) + uCamUp * (ndc.y * uTanHalfFov));

    vec3 col = skyColor(rd);

    // Baseplate / ground plane.
    if (rd.y < -0.0005) {
        float tf = (uFloorY - ro.y) / rd.y;
        if (tf > 0.0) {
            vec2 p = ro.xz + rd.xz * tf;
            float radius = length(p);
            float inside = 1.0 - smoothstep(uBaseRadius * 1.15, uBaseRadius * 1.9, radius);
            vec3 ground = terrainColor(p) * 0.75;
            if (uShowBaseplate == 1) {
                float discMix = 1.0 - smoothstep(uBaseRadius * 0.95, uBaseRadius * 1.02, radius);
                ground = mix(ground, baseplateColor(p), discMix);
            }
            float fog = exp(-tf * 0.0075);
            vec3 hazeCol = mix(vec3(0.030, 0.045, 0.065), vec3(0.10, 0.09, 0.08), uCinematic * 0.30);
            vec3 floorMix = mix(hazeCol, ground, fog);
            col = mix(col, floorMix, inside * smoothstep(-0.0005, -0.03, rd.y));
        } else if (uShowBaseplate == 1) {
            col = mix(col, skyColor(vec3(rd.x, -abs(rd.y), rd.z)), 0.25);
        }
    }

    vec3 acc = vec3(0.0);
    float trans = 1.0;
    float t0 = 0.0;
    float t1 = -1.0;
    vec3 lightDir = normalize(vec3(-0.42, 0.84, 0.34));

    if (uHasVolume == 1) {
        vec3 cmin = mix(uBoxMin, uBoxMax, clamp(uClipMin, 0.0, 1.0));
        vec3 cmax = mix(uBoxMin, uBoxMax, clamp(uClipMax, 0.0, 1.0));
        vec3 inv = 1.0 / rd;
        vec3 ta = (cmin - ro) * inv;
        vec3 tb = (cmax - ro) * inv;
        vec3 tminv = min(ta, tb);
        vec3 tmaxv = max(ta, tb);
        float tn = max(max(tminv.x, tminv.y), tminv.z);
        float tx = min(min(tmaxv.x, tmaxv.y), tmaxv.z);
        if (tx > max(tn, 0.0)) {
            t0 = max(tn, 0.0);
            t1 = tx;
            // Clip the ray interval against the hardware RHI cut-plane.
            if (uClipEnabled > 0.5) {
                float dn = dot(rd, uClipPlane.xyz);
                float doff = dot(ro, uClipPlane.xyz) + uClipPlane.w;
                if (abs(dn) < 1e-6) {
                    if (doff > 0.0) { t1 = -1.0; }
                } else {
                    float tc = -doff / dn;
                    if (dn > 0.0) { t1 = min(t1, tc); } else { t0 = max(t0, tc); }
                }
            }
            if (t1 > t0) {
                float steps = max(24.0, uSteps);
                float dt = (t1 - t0) / steps;
                // Blue-noise-like hash jitter eliminates slice banding.
                float jitter = hash31(vec3(gl_FragCoord.xy, floor(uTime * 24.0)));
                float t = t0 + dt * jitter;
                vec3 boxSize = max(uBoxMax - uBoxMin, vec3(1e-4));
                vec3 gradStep = boxSize * 0.018;
                for (int i = 0; i < 192; i++) {
                    if (float(i) >= steps || t > t1 || trans < 0.012) break;
                    vec3 p = ro + rd * t;
                    vec3 uvw = (p - uBoxMin) / boxSize;
                    vec4 s = texture(uVolume, uvw);
                    float a0 = s.a;
                    vec3 lightAcc = vec3(1.0);
                    if (a0 > 0.004) {
                        // Gradient-based directional shading + ambient occlusion.
                        float e = 0.012;
                        float gx = texture(uVolume, uvw + vec3(e, 0.0, 0.0)).a - texture(uVolume, uvw - vec3(e, 0.0, 0.0)).a;
                        float gy = texture(uVolume, uvw + vec3(0.0, e, 0.0)).a - texture(uVolume, uvw - vec3(0.0, e, 0.0)).a;
                        float gz = texture(uVolume, uvw + vec3(0.0, 0.0, e)).a - texture(uVolume, uvw - vec3(0.0, 0.0, e)).a;
                        vec3 grad = vec3(gx, gy, gz);
                        float glen = length(grad);
                        vec3 nrm = glen > 1e-5 ? grad / glen : vec3(0.0, 1.0, 0.0);
                        float diff = clamp(dot(nrm, lightDir) * 0.5 + 0.5, 0.0, 1.0);
                        // AO: density above the sample occludes light.
                        float above = texture(uVolume, clamp(uvw + vec3(0.0, e * 2.2, 0.0), 0.0, 1.0)).a;
                        float ao = clamp(1.0 - above * 0.75, 0.25, 1.0);
                        // Inner cores glow warmer and brighter than misty skirts.
                        float coreGlow = smoothstep(0.35, 0.9, a0);
                        lightAcc = (0.50 + 0.72 * diff) * (0.60 + 0.40 * ao) * vec3(1.0);
                        lightAcc += vec3(0.34, 0.11, 0.03) * coreGlow * (0.6 + 0.4 * diff);
                        if (uCinematic > 0.5) {
                            lightAcc = mix(lightAcc, lightAcc * vec3(1.08, 1.04, 0.98) + vec3(0.05, 0.03, 0.012), 0.55);
                        } else {
                            lightAcc *= 0.94 + 0.10 * uvw.y;
                        }
                    }
                    vec3 emission = vec3(0.0);
                    if (uShowLightning == 1 && uLightningCount > 0) {
                        for (int li = 0; li < 8; li++) {
                            if (li >= uLightningCount) break;
                            float inten = uLightningIntensity[li];
                            if (inten <= 0.01) continue;
                            vec3 lp = uLightningPos[li];
                            vec3 dvec = p - lp;
                            float dist2 = dot(dvec, dvec);
                            float rr = max(6.0, length(boxSize) * 0.16);
                            float fall = exp(-dist2 / (rr * rr)) * inten;
                            emission += vec3(0.72, 0.90, 1.0) * fall * 2.4;
                            // Brief vertical core-to-ground bolt line on peak flashes.
                            float hd = length(dvec.xz);
                            if (inten > 0.55 && p.y <= lp.y + 0.05) {
                                float lineW = max(0.35, length(boxSize) * 0.010);
                                float bolt = smoothstep(lineW, 0.0, hd) * smoothstep(0.55, 1.0, inten);
                                emission += vec3(0.88, 0.96, 1.0) * bolt * 5.0;
                            }
                        }
                    }
                    if (a0 > 0.004 || dot(emission, vec3(1.0)) > 0.001) {
                        // Beer-Lambert style front-to-back compositing.
                        float sigma = max(a0, 0.0) * uDensity;
                        float alpha = 1.0 - exp(-sigma * 26.0 * dt);
                        alpha = clamp(alpha, 0.0, 0.94);
                        vec3 src = s.rgb * lightAcc + emission;
                        if (uDualField == 1) {
                            vec4 tv = texture(uTint, uvw);
                            if (tv.a > 0.01) {
                                float lumS = dot(s.rgb, vec3(0.2126, 0.7152, 0.0722));
                                vec3 tinted = tv.rgb * (0.55 + 0.85 * smoothstep(0.05, 0.75, lumS));
                                src = mix(src, tinted, clamp(uDualMix, 0.0, 1.0));
                            }
                        }
                        // Mild saturation lift so severe cores stay rich.
                        float lum = dot(src, vec3(0.2126, 0.7152, 0.0722));
                        src = max(mix(vec3(lum), src, 1.28), vec3(0.0));
                        acc += trans * alpha * src;
                        trans *= (1.0 - alpha);
                    }
                    t += dt;
                }
                col = col * trans + acc;
            }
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
            bool clipped = (uClipEnabled > 0.5) && (dot(p, uClipPlane.xyz) + uClipPlane.w > 0.035);
            bool inClip = uvw.x >= uClipMin.x && uvw.x <= uClipMax.x && uvw.y >= uClipMin.y && uvw.y <= uClipMax.y && uvw.z >= uClipMin.z && uvw.z <= uClipMax.z;
            if (!clipped && inClip && hcoord >= 0.0 && hcoord <= 1.0 && uvw.y >= 0.0 && uvw.y <= 1.0) {
                vec4 sc = texture(uSlice, mix(vec2(uvw.x, uvw.y), vec2(uvw.z, uvw.y), uSliceAxis));
                float sa = sc.a * uSliceAlpha;
                if (sa > 0.004) {
                    vec3 scz = sc.rgb;
                    if (uCinematic > 0.5) {
                        scz = mix(scz, scz * vec3(1.10, 1.02, 0.94), 0.6);
                    }
                    // Lightning glows on the exposed cross-section face too.
                    if (uShowLightning == 1 && uLightningCount > 0) {
                        for (int li = 0; li < 8; li++) {
                            if (li >= uLightningCount) break;
                            float inten = uLightningIntensity[li];
                            vec3 dvec = p - uLightningPos[li];
                            float rr = max(6.0, length(uBoxMax - uBoxMin) * 0.18);
                            float fall = exp(-dot(dvec, dvec) / (rr * rr)) * inten;
                            scz += vec3(0.55, 0.85, 1.0) * fall * 0.9;
                        }
                    }
                    col = mix(col, scz, sa);
                }
            }
        }
    }

    // Arbitrary vertical slice synced to the 2D Radar Room RHI transect.
    if (uRhiEnabled == 1 && abs(dot(rd, uRhiNormal)) > 1e-6) {
        float tr = dot(uRhiOrigin - ro, uRhiNormal) / dot(rd, uRhiNormal);
        if (tr > 0.0) {
            vec3 rp = ro + rd * tr;
            vec3 ruvw = (rp - uBoxMin) / max(uBoxMax - uBoxMin, vec3(1e-4));
            float sCoord = dot(rp - uRhiOrigin, uRhiAlong) / max(uRhiLength, 1e-4);
            bool rInClip = ruvw.x >= uClipMin.x && ruvw.x <= uClipMax.x && ruvw.y >= uClipMin.y && ruvw.y <= uClipMax.y && ruvw.z >= uClipMin.z && ruvw.z <= uClipMax.z;
            if (rInClip && sCoord >= 0.0 && sCoord <= 1.0 && ruvw.y >= 0.0 && ruvw.y <= 1.0) {
                vec4 rc = texture(uRhiSlice, vec2(sCoord, ruvw.y));
                float ra = rc.a * uSliceAlpha;
                if (ra > 0.004) {
                    col = mix(col, rc.rgb, ra);
                }
            }
        }
    }

    // Gentle tone curve; the palette is already display-referred.
    col = max(col, vec3(0.0));
    col = vec3(1.0) - exp(-col * max(0.4, uExposure));
    col = pow(col, vec3(0.92));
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


def _flash_intensity(strike: LightningStrike, decay_seconds: float = 0.45) -> float:
    try:
        age = max(0.0, float(strike.age_seconds))
    except (TypeError, ValueError):
        age = 999.0
    return float(math.exp(-age / max(1e-3, decay_seconds)))


class VolumeRenderWidget(QOpenGLWidget):
    """GPU ray-marched reflectivity volume with lightning and cell overlays."""

    pointPicked = Signal(float, float, float)
    frameRendered = Signal(float)
    rendererFailed = Signal(str)
    sliceFractionChanged = Signal(float)

    TAN_HALF_FOV = math.tan(math.radians(19.0))

    # Camera presets: canonical names plus legacy aliases.
    PRESETS: dict[str, tuple[float, float, float]] = {
        "perspective": (-38.0, 24.0, 1.0),
        "orbit": (-38.0, 24.0, 1.0),
        "orbit_lock": (-38.0, 24.0, 1.0),
        "north": (0.0, 20.0, 1.02),
        "overhead": (0.0, 84.0, 1.22),
        "west": (-90.0, 20.0, 1.02),
        "side": (-80.0, 6.0, 1.06),
        "vertical": (0.0, 7.0, 1.08),
        "vertical_cross_section": (0.0, 7.0, 1.08),
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setStencilBufferSize(8)
        fmt.setSamples(0)
        self.setFormat(fmt)
        self.setMinimumSize(240, 160)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.setAccessibleName("Storm Lab 3D radar volume")
        self.setAccessibleDescription(
            "Volumetric OpenGL 3D reflectivity viewport. Left-drag to orbit, wheel to zoom, "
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
        self._camera_target: CameraState | None = None
        self._zoom_target: float | None = None
        self._orbit_vel = [0.0, 0.0]
        self._frame_intervals: deque[float] = deque(maxlen=30)
        self._paint_samples: deque[float] = deque(maxlen=30)
        self._last_frame_ts: float | None = None
        self._fps = 0.0
        self._selected: tuple[float, float, float] | None = None
        self._gl_ready = False
        self._failed: str | None = None
        self._reported_failure = False
        self._hooked_context = None
        self._quit_hooked = False
        self._gl_had_context = False
        self._funcs: QOpenGLFunctions_3_3_Core | None = None
        self._program: QOpenGLShaderProgram | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._uniform_locs: dict[str, int] = {}
        self._vol_tex: QOpenGLTexture | None = None
        self._slice_tex: QOpenGLTexture | None = None
        self._drag_mode: str | None = "idle"  # idle | orbit | slice_click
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
        # Severe-tactical overlays.
        self._storm_cells: list[StormCellTrack] = []
        self._lightning_strikes: list[LightningStrike] = []
        self._lightning_flashes: list[tuple[float, float, float]] = []
        self._show_cells = True
        self._show_lightning = True
        self._rhi_clip = False
        # Clipping box, dual-field tint and RHI transect sync (v0.3 upgrade).
        self._clip_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._clip_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self._dual_field = "off"
        self._dual_volume: DerivedVolume | None = None
        self._dual_mix = 0.65
        self._tint_tex: QOpenGLTexture | None = None
        self._tex_tint_dims: tuple | None = None
        self._tex_tint_key: tuple | None = None
        self._rgba_tint: np.ndarray | None = None
        self._rhi_transect = None
        self._rhi_slice = None
        self._rhi_slice_tex: QOpenGLTexture | None = None
        self._tex_rhi_key: tuple | None = None
        self._tex_rhi_slice_obj = None
        self._rgba_rhi = None
        self._half_fbo = None
        self._interactive = False
        self._interactive_timer = QTimer(self)
        self._interactive_timer.setSingleShot(True)
        self._interactive_timer.setInterval(160)
        self._interactive_timer.timeout.connect(self._end_interaction)
        self._raymarch_steps = 128
        self._render_scale = 1.0
        self._adaptive_enabled = True
        self._active_preset = "perspective"
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._on_anim_tick)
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
            "cells": len(self._storm_cells),
            "lightning": len(self._lightning_strikes),
            "preset": self._active_preset,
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

    # ---- severe-tactical overlays ------------------------------------
    def set_storm_cells(self, cells: list[StormCellTrack] | None) -> None:
        self._storm_cells = list(cells or [])
        self.update()

    def storm_cells(self) -> list[StormCellTrack]:
        return list(self._storm_cells)

    def set_lightning_strikes(self, strikes: list[LightningStrike] | None) -> None:
        self._lightning_strikes = list(strikes or [])
        self.update()

    def set_lightning_flashes(self, flashes: list[tuple[float, float, float]] | None) -> None:
        """Set active ``(lat, lon, intensity)`` flash pulses (highest first)."""
        clean: list[tuple[float, float, float]] = []
        for item in flashes or []:
            try:
                clean.append((float(item[0]), float(item[1]), float(item[2])))
            except (TypeError, ValueError, IndexError):
                continue
        self._lightning_flashes = clean[:8]
        self.update()

    def lightning_strikes(self) -> list[LightningStrike]:
        return list(self._lightning_strikes)

    def set_show_lightning(self, enabled: bool) -> None:
        self._show_lightning = bool(enabled)
        self.update()

    def show_lightning(self) -> bool:
        return self._show_lightning

    def set_show_cell_cones(self, enabled: bool) -> None:
        self._show_cells = bool(enabled)
        self.update()

    def show_cell_cones(self) -> bool:
        return self._show_cells

    def set_rhi_clip(self, enabled: bool) -> None:
        self._rhi_clip = bool(enabled)
        self.update()

    def rhi_clip(self) -> bool:
        return self._rhi_clip

    # ---- clipping planes, dual field, RHI sync -----------------------
    def _normalize_clip(self, value, current: np.ndarray) -> np.ndarray:
        if value is None:
            return current
        try:
            if isinstance(value, (tuple, list)) and len(value) == 2:
                lo, hi = float(value[0]), float(value[1])
            else:
                lo, hi = 0.0, float(value)
        except (TypeError, ValueError):
            return current
        if lo > hi:
            lo, hi = hi, lo
        lo = max(0.0, min(1.0, lo))
        hi = max(0.0, min(1.0, hi))
        if hi - lo < 0.01:
            hi = min(1.0, lo + 0.01)
        return np.array([lo, hi], dtype=np.float32)

    def set_clip_planes(self, x=None, y=None, z=None, *, reset: bool = False) -> None:
        """Set axis-aligned clip box fractions (0..1) in box coordinates.

        ``x`` is east, ``y`` is vertical height, ``z`` is north. Each value is
        either ``(low, high)`` or a single upper fraction (keep 0..value).
        """
        if reset:
            self._clip_min = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            self._clip_max = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        else:
            for axis, val in ((0, x), (1, y), (2, z)):
                cur = np.array([self._clip_min[axis], self._clip_max[axis]], dtype=np.float32)
                if val is not None:
                    new = self._normalize_clip(val, cur)
                    self._clip_min[axis], self._clip_max[axis] = float(new[0]), float(new[1])
        self.update()

    def clip_planes(self) -> dict[str, tuple[float, float]]:
        return {
            "x": (float(self._clip_min[0]), float(self._clip_max[0])),
            "y": (float(self._clip_min[1]), float(self._clip_max[1])),
            "z": (float(self._clip_min[2]), float(self._clip_max[2])),
        }

    def set_dual_field(self, field: str = "off", volume: DerivedVolume | None = None, *,
                       mix: float | None = None) -> None:
        """Tint the reflectivity volume with velocity, shear or CC.

        ``field`` is ``off``, ``velocity``, ``shear`` or ``cc``. ``volume`` is
        an optional secondary volume; when omitted the attribute arrays on the
        reflectivity volume (``velocity``, ``cc``) are used.
        """
        key = str(field or "off").strip().lower()
        if key in {"srv", "vel", "velocity"}:
            key = "velocity"
        elif key in {"correlation", "correlation_coefficient"}:
            key = "cc"
        elif key not in {"off", "shear", "cc"}:
            key = "off"
        self._dual_field = key
        self._dual_volume = volume
        if mix is not None:
            try:
                self._dual_mix = max(0.0, min(1.0, float(mix)))
            except (TypeError, ValueError):
                pass
        self._tex_tint_key = None
        self.update()

    def dual_field(self) -> str:
        return self._dual_field

    def dual_volume(self) -> DerivedVolume | None:
        return self._dual_volume

    def set_rhi_transect(self, transect, slice_data=None) -> None:
        """Sync an RHI A→B transect and its computed slice (RhiSlice) into 3D."""
        self._rhi_transect = transect
        self._rhi_slice = slice_data
        self._tex_rhi_key = None
        if transect is not None and bool(getattr(transect, "active", True)):
            self._rhi_clip = True
        self.update()

    def rhi_transect(self):
        return self._rhi_transect

    def rhi_slice(self):
        return self._rhi_slice

    # ---- adaptive raymarching ----------------------------------------
    def _begin_interaction(self) -> None:
        if not self._adaptive_enabled:
            return
        was = self._interactive
        self._interactive = True
        try:
            self._interactive_timer.start()
        except Exception:
            pass
        if not was:
            self.update()

    def _end_interaction(self) -> None:
        if self._interactive:
            self._interactive = False
            self.update()

    def set_interactive(self, active: bool) -> None:
        """Test/UI hook: force interactive budget (half-res + fewer steps)."""
        self._interactive = bool(active)
        self.update()

    def adaptive_step_budget(self, *, interactive: bool | None = None) -> float:
        """Dynamic raymarch budget derived from paint time and interaction state."""
        inter = self._interactive if interactive is None else bool(interactive)
        base = 128.0
        if not self._adaptive_enabled:
            return base
        if inter:
            return 64.0
        if self._paint_samples:
            med = float(statistics.median(self._paint_samples))
            if med > 12.0:
                return 80.0
            if med > 7.0:
                return 96.0
            if med < 2.0:
                return 144.0
        return base

    def render_scale(self) -> float:
        return 0.5 if (self._interactive and self._adaptive_enabled) else 1.0

    # ---- camera -------------------------------------------------------
    def preset_target(self, name: str) -> CameraState:
        key = str(name or "perspective").strip().lower()
        az, pitch, zoom = self.PRESETS.get(key, self.PRESETS["perspective"])
        return CameraState(az, pitch, zoom)

    def preset_view(self, name: str, *, animate: bool | None = None) -> None:
        key = str(name or "perspective").strip().lower()
        target = self.preset_target(key)
        self._active_preset = key
        if key in {"vertical", "vertical_cross_section"}:
            self._rhi_clip = True
        if animate is None:
            animate = self.isVisible()
        if not animate:
            self._camera = target
            self._camera_target = None
            self._orbit_vel = [0.0, 0.0]
            self.update()
            return
        self._camera_target = target
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def reset_view(self) -> None:
        self.preset_view("perspective")

    def set_camera(self, azimuth_deg: float | None = None, pitch_deg: float | None = None,
                   zoom: float | None = None) -> None:
        self._camera_target = None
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

    def _on_anim_tick(self) -> None:
        active = False
        if self._camera_target is not None:
            cam = self._camera
            tgt = self._camera_target
            k = 0.22
            cam.azimuth_deg += (tgt.azimuth_deg - cam.azimuth_deg) * k
            cam.pitch_deg += (tgt.pitch_deg - cam.pitch_deg) * k
            cam.zoom += (tgt.zoom - cam.zoom) * k
            if (abs(tgt.azimuth_deg - cam.azimuth_deg) < 0.05
                    and abs(tgt.pitch_deg - cam.pitch_deg) < 0.05
                    and abs(tgt.zoom - cam.zoom) < 0.002):
                self._camera = tgt.copy()
                self._camera_target = None
            else:
                active = True
        if self._zoom_target is not None:
            cam = self._camera
            cam.zoom += (self._zoom_target - cam.zoom) * 0.25
            if abs(self._zoom_target - cam.zoom) < 0.002:
                cam.zoom = self._zoom_target
                self._zoom_target = None
            else:
                active = True
        if abs(self._orbit_vel[0]) > 0.01 or abs(self._orbit_vel[1]) > 0.01:
            if self._camera_target is None and self._drag_mode != "orbit":
                self._camera.azimuth_deg += self._orbit_vel[0]
                self._camera.pitch_deg = max(2.0, min(86.0, self._camera.pitch_deg + self._orbit_vel[1]))
                self._orbit_vel = [self._orbit_vel[0] * 0.90, self._orbit_vel[1] * 0.90]
                active = True
        if active:
            self.update()
        else:
            self._anim_timer.stop()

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

    def _latlon_to_world(self, lat: float, lon: float, z_km: float | None = None):
        """Map geographic coordinates into the renderer's world box."""
        vol = self._volume
        if vol is None:
            return None
        bmin, bmax = self._box()
        xf = (float(lon) - vol.lon_min) / max(1e-9, vol.lon_max - vol.lon_min)
        zf = (float(lat) - vol.lat_min) / max(1e-9, vol.lat_max - vol.lat_min)
        if z_km is None:
            yf = 0.0
        else:
            yf = (float(z_km) - vol.z_min_km) / max(1e-9, vol.z_max_km - vol.z_min_km)
        xf = max(-0.05, min(1.05, xf))
        zf = max(-0.05, min(1.05, zf))
        yf = max(0.0, min(1.0, yf))
        return (
            bmin[0] + xf * (bmax[0] - bmin[0]),
            bmin[1] + yf * (bmax[1] - bmin[1]),
            bmin[2] + zf * (bmax[2] - bmin[2]),
        )

    def _base_world(self, lat: float, lon: float):
        pt = self._latlon_to_world(lat, lon, None)
        if pt is None:
            return None
        bmin, _ = self._box()
        return (pt[0], bmin[1] - 0.6, pt[2])

    def _flash_world(self, lat: float, lon: float, intensity: float) -> tuple[tuple[float, float, float], float]:
        vol = self._volume
        bmin, bmax = self._box()
        if vol is None:
            return (0.0, 0.0, 0.0), 0.0
        z_mid = vol.z_min_km + 0.55 * (vol.z_max_km - vol.z_min_km)
        pt = self._latlon_to_world(lat, lon, z_mid)
        if pt is None:
            return (0.0, 0.0, 0.0), 0.0
        return pt, float(intensity)

    def _collect_flashes(self) -> list[tuple[tuple[float, float, float], float]]:
        flashes: list[tuple[tuple[float, float, float], float]] = []
        for lat, lon, inten in self._lightning_flashes[:8]:
            pt, i = self._flash_world(lat, lon, inten)
            if i > 0.01:
                flashes.append((pt, i))
        if len(flashes) < 8:
            recent = sorted(
                self._lightning_strikes,
                key=lambda s: float(getattr(s, "age_seconds", 999.0)),
            )[: 8 - len(flashes)]
            for strike in recent:
                inten = _flash_intensity(strike)
                if inten <= 0.02:
                    continue
                pt, i = self._flash_world(strike.lat, strike.lon, inten)
                if i > 0.01:
                    flashes.append((pt, i))
        while len(flashes) < 8:
            flashes.append(((0.0, 0.0, 0.0), 0.0))
        return flashes[:8]

    def slice_world_z(self) -> float:
        bmin, bmax = self._box()
        if self._slice_axis == "lon":
            return bmin[0] + clamp_slice_fraction(self._slice_fraction) * (bmax[0] - bmin[0])
        return bmin[2] + clamp_slice_fraction(self._slice_fraction) * (bmax[2] - bmin[2])

    def _clip_plane(self) -> tuple[tuple[float, float, float], float, bool]:
        """Hardware RHI cut-plane: hide the half beyond the active slice plane."""
        bmin, bmax = self._box()
        plane = self.slice_world_z()
        if self._slice_axis == "lon":
            normal = (1.0, 0.0, 0.0) if self._slice_fraction <= 0.5 else (-1.0, 0.0, 0.0)
        else:
            normal = (0.0, 0.0, 1.0) if self._slice_fraction <= 0.5 else (0.0, 0.0, -1.0)
        if self._slice_fraction <= 0.5:
            # Keep coordinates <= plane.
            w = -plane * (normal[0] + normal[2])
        else:
            # Keep coordinates >= plane.
            w = plane * (normal[0] + normal[2])
        return normal, float(w), bool(self._rhi_clip)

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
    def event(self, event) -> bool:
        # Qt sends Hide to child widgets before a parent window/widget is
        # destroyed. This is the last point where the QOpenGLWidget's context
        # is still valid, so release GPU objects now instead of leaving the
        # QOpenGLTexture wrappers to be destroyed later without a context
        # (which prints "destroy() called without a current context").
        if event is not None and event.type() == QEvent.Type.Hide:
            for timer_name in ("_anim_timer", "_interactive_timer"):
                timer = getattr(self, timer_name, None)
                if timer is not None:
                    try:
                        timer.stop()
                    except Exception:
                        pass
            self._interactive = False
            try:
                self._destroy_gl_resources()
            except Exception:
                pass
        return super().event(event)

    def showEvent(self, event) -> None:
        # Make sure an app-quit cleanup hook exists even before the first paint.
        self._hook_context_lifecycle()
        super().showEvent(event)
        # Resources are released on Hide; repaint so they are rebuilt lazily.
        try:
            self.update()
        except Exception:
            pass

    def _hook_context_lifecycle(self) -> None:
        """Release GL objects while their context is still alive.

        ``closeEvent`` only runs when the widget itself is closed. When a
        parent window or the application tears down, the widget's context is
        destroyed without ``closeEvent``. Hooking the context's
        ``aboutToBeDestroyed`` signal and the application's ``aboutToQuit``
        signal covers every teardown path while a current context still
        exists, so no texture is destroyed without a context.
        """
        try:
            ctx = self.context()
        except Exception:
            ctx = None
        if ctx is not None:
            try:
                if ctx.isValid() and self._hooked_context is not ctx:
                    ctx.aboutToBeDestroyed.connect(self._on_context_about_to_be_destroyed)
                    self._hooked_context = ctx
            except Exception:
                pass
        try:
            app = QCoreApplication.instance()
            if app is not None and not self._quit_hooked:
                app.aboutToQuit.connect(self._on_app_about_to_quit)
                self._quit_hooked = True
        except Exception:
            pass

    def _on_context_about_to_be_destroyed(self) -> None:
        self._hooked_context = None
        for timer_name in ("_anim_timer", "_interactive_timer"):
            timer = getattr(self, timer_name, None)
            if timer is not None:
                try:
                    timer.stop()
                except Exception:
                    pass
        self._interactive = False
        self._destroy_gl_resources()

    def _on_app_about_to_quit(self) -> None:
        for timer_name in ("_anim_timer", "_interactive_timer"):
            timer = getattr(self, timer_name, None)
            if timer is not None:
                try:
                    timer.stop()
                except Exception:
                    pass
        self._interactive = False
        self._destroy_gl_resources()

    def initializeGL(self) -> None:
        program = None
        vao = None
        try:
            # Release any stale wrappers (same-context re-init); if the old
            # context is gone, release() is caught and references are dropped.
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
            self._program = None
            self._vao = None
            self._uniform_locs = {}
            self._destroy_textures()
            self._half_fbo = None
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
            self._gl_had_context = True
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
                    "uBoxMin", "uBoxMax", "uTanHalfFov", "uAspect", "uFloorY", "uBaseRadius",
                    "uSliceZ", "uSliceAxis", "uTime", "uCinematic", "uVolumeGain", "uDensity",
                    "uSliceAlpha", "uSteps", "uExposure", "uClipEnabled", "uClipPlane",
                    "uHasVolume", "uHasSlice", "uLightningCount", "uLightningPos", "uLightningIntensity",
                    "uShowLightning", "uShowBaseplate",
                    "uTint", "uRhiSlice", "uDualField", "uDualMix", "uClipMin", "uClipMax",
                    "uRhiEnabled", "uRhiOrigin", "uRhiNormal", "uRhiAlong", "uRhiLength",
                    "u_lightning_pos", "u_lightning_intensity", "uLightningPos[0]", "uLightningIntensity[0]",
                    "u_lightning_pos[0]", "u_lightning_intensity[0]",
                )
            }
            self._gl_ready = True
            self._hook_context_lifecycle()
        except Exception as exc:  # noqa: BLE001 - report to the caller for 2D fallback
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
        for attr in ("_vol_tex", "_slice_tex", "_tint_tex", "_rhi_slice_tex"):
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
        self._tex_tint_key = None
        self._tex_tint_dims = None
        self._tex_rhi_key = None
        self._tex_rhi_dims = None
        self._tex_rhi_slice_obj = None
        self._rgba_volume = None
        self._rgba_slice = None
        self._rgba_tint = None
        self._rgba_rhi = None

    def _release_gl_objects(self) -> None:
        """Destroy textures/VAO/program. The caller must make the context current."""
        self._destroy_textures()
        self._funcs = None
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
        self._half_fbo = None
        self._gl_ready = False

    def _destroy_gl_resources(self) -> None:
        """Release textures, VAO and shader program with a current GL context.

        Safe to call repeatedly and from teardown hooks (widget close, parent
        destruction, context destruction and application quit). If the context
        is already gone, Python references are dropped without calling GL.
        """
        has_context = False
        made_current = False
        try:
            ctx = self.context()
            if ctx is not None and ctx.isValid():
                self.makeCurrent()
                made_current = True
                has_context = bool(self.context() is not None and self.context().isValid())
        except Exception:
            has_context = False
        if has_context:
            self._release_gl_objects()
            if made_current:
                try:
                    self.doneCurrent()
                except Exception:
                    pass
        elif not self._gl_had_context:
            # Never had a real context (e.g. offscreen stub objects in tests):
            # release wrappers directly as before.
            self._release_gl_objects()
        else:
            # A real context existed but is already gone: calling
            # QOpenGLTexture.destroy() now would print the missing-context
            # warning. Drop references; the native context already freed them.
            self._vol_tex = None
            self._slice_tex = None
            self._tint_tex = None
            self._rhi_slice_tex = None
            self._tex_volume_dims = None
            self._tex_slice_dims = None
            self._tex_volume_key = None
            self._tex_slice_key = None
            self._tex_tint_key = None
            self._tex_tint_dims = None
            self._tex_rhi_key = None
            self._tex_rhi_dims = None
            self._tex_rhi_slice_obj = None
            self._rgba_volume = None
            self._rgba_slice = None
            self._rgba_tint = None
            self._rgba_rhi = None
            self._funcs = None
            for attr in ("_vao", "_program"):
                setattr(self, attr, None)
            self._uniform_locs = {}
            self._half_fbo = None
            self._gl_ready = False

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

    def _ensure_tint_texture(self, rgba: np.ndarray) -> None:
        ny, nz, nx = rgba.shape[:3]
        if self._tint_tex is None or self._tex_tint_dims != (nx, nz, ny):
            if self._tint_tex is not None:
                self._tint_tex.destroy()
            tex = QOpenGLTexture(QOpenGLTexture.Target.Target3D)
            tex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
            tex.setSize(nx, nz, ny)
            tex.setMipLevels(1)
            tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
            tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            tex.allocateStorage()
            self._tint_tex = tex
            self._tex_tint_dims = (nx, nz, ny)
        self._tint_tex.bind(2)
        self._tint_tex.setData(QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8,
                               np.ascontiguousarray(rgba).tobytes())

    def _ensure_rhi_texture(self, rgba: np.ndarray) -> None:
        nz, nx = rgba.shape[:2]
        if self._rhi_slice_tex is None or getattr(self, "_tex_rhi_dims", None) != (nx, nz):
            if self._rhi_slice_tex is not None:
                self._rhi_slice_tex.destroy()
            tex = QOpenGLTexture(QOpenGLTexture.Target.Target2D)
            tex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
            tex.setSize(nx, nz)
            tex.setMipLevels(1)
            tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
            tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
            tex.allocateStorage()
            self._rhi_slice_tex = tex
            self._tex_rhi_dims = (nx, nz)
        self._rhi_slice_tex.bind(3)
        self._rhi_slice_tex.setData(QOpenGLTexture.PixelFormat.RGBA, QOpenGLTexture.PixelType.UInt8,
                                    np.ascontiguousarray(rgba).tobytes())

    def _build_tint_rgba(self, vol: DerivedVolume) -> np.ndarray | None:
        field = self._dual_field
        if field == "off":
            return None
        src = None
        if self._dual_volume is not None:
            src = np.asarray(self._dual_volume.dbz, dtype=np.float32)
        elif field == "velocity":
            raw = getattr(vol, "velocity", None)
            if raw is None and radar_product(vol) == PRODUCT_VELOCITY:
                raw = vol.dbz
            if raw is not None:
                src = np.asarray(raw, dtype=np.float32)
        elif field == "cc":
            raw = getattr(vol, "cc", None)
            if raw is not None:
                src = np.asarray(raw, dtype=np.float32)
        elif field == "shear":
            raw = getattr(vol, "velocity", None)
            if raw is None and radar_product(vol) == PRODUCT_VELOCITY:
                raw = vol.dbz
            if raw is not None:
                arr = np.asarray(raw, dtype=np.float32)
                clean = np.nan_to_num(arr, nan=0.0)
                gx = np.gradient(clean, axis=2)
                gz = np.gradient(clean, axis=1)
                src = np.hypot(gx, gz).astype(np.float32) * 6.0
        if src is None or src.shape != (vol.nz, vol.ny, vol.nx):
            return None
        mask = np.isfinite(src)
        rgba = np.zeros((vol.nz, vol.ny, vol.nx, 4), dtype=np.uint8)
        if field == "cc":
            cc = np.clip(src, 0.4, 1.05)
            t = (cc - 0.4) / 0.65
            r = np.clip(1.6 - 1.6 * t, 0.0, 1.0)
            g = np.clip(0.35 + 1.3 * t, 0.0, 1.0)
            b = np.clip(1.6 * t - 0.2, 0.0, 1.0)
            rgb = np.stack([r, g, b], axis=-1) * 255.0
        elif field == "velocity":
            rgb = velocity_to_rgb(np.nan_to_num(src, nan=0.0)).astype(np.float32)
        else:
            rgb = dbz_to_rgb(np.nan_to_num(src, nan=0.0), accessible=False).astype(np.float32)
        rgba[..., :3] = np.clip(np.nan_to_num(rgb, nan=0.0, posinf=255.0, neginf=0.0), 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(mask, 255, 0).astype(np.uint8)
        return np.ascontiguousarray(np.transpose(rgba, (1, 0, 2, 3)))

    def _build_rhi_rgba(self) -> np.ndarray | None:
        sl = self._rhi_slice
        if sl is None:
            return None
        vals = getattr(sl, "values", None)
        if not vals:
            return None
        try:
            arr = np.array([[np.nan if v is None else float(v) for v in row] for row in vals], dtype=np.float32)
        except (TypeError, ValueError):
            return None
        if arr.ndim != 2 or arr.size == 0:
            return None
        product = normalize_product(str(getattr(sl, "product", "REF") or "REF"))
        mask = np.isfinite(arr)
        rgb = product_to_rgb(product, arr)
        rgba = np.zeros(arr.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(mask, 235, 0).astype(np.uint8)
        return np.ascontiguousarray(rgba)

    def _upload_pending(self) -> None:
        vol = self._volume
        if vol is None:
            return
        product = radar_product(vol)
        vkey = (vol.frame_id, product, self._cinematic, round(self._threshold_dbz, 3))
        if vkey != self._tex_volume_key or self._rgba_volume is None:
            # Texture memory layout: depth=north (y), height=up (z), width=east (x).
            if product == PRODUCT_VELOCITY:
                rgba = velocity_to_rgba_volume(vol.dbz, vol.quality)
            else:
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

        # Dual-field tint volume texture (optional).
        if self._dual_field != "off":
            tkey = (vol.frame_id, self._dual_field, id(self._dual_volume), getattr(self._dual_volume, "frame_id", ""),
                    round(self._dual_mix, 3))
            if tkey != self._tex_tint_key or self._rgba_tint is None:
                self._rgba_tint = self._build_tint_rgba(vol)
                self._tex_tint_key = tkey
            if self._rgba_tint is not None:
                self._ensure_tint_texture(self._rgba_tint)
        else:
            self._rgba_tint = None
            self._tex_tint_key = None

        # RHI transect slice texture (optional).
        transect = self._rhi_transect
        if transect is not None and bool(getattr(transect, "active", True)) and self._rhi_slice is not None:
            rkey = (id(self._rhi_slice), str(getattr(self._rhi_slice, "product", "")))
            if (self._rhi_slice is not self._tex_rhi_slice_obj or rkey != self._tex_rhi_key
                    or self._rgba_rhi is None):
                self._rgba_rhi = self._build_rhi_rgba()
                self._tex_rhi_key = rkey
                self._tex_rhi_slice_obj = self._rhi_slice
            if self._rgba_rhi is not None:
                self._ensure_rhi_texture(self._rgba_rhi)
        else:
            self._rgba_rhi = None
            self._tex_rhi_key = None
            self._tex_rhi_slice_obj = None

    def paintGL(self) -> None:
        if (
            not self._gl_ready
            and self._failed is None
            and self._funcs is None
            and self._program is None
            and self._vao is None
        ):
            # Rebuild lazily if resources were released by a teardown hook but
            # the widget is shown again with a still-valid context.
            try:
                ctx = self.context()
                if ctx is not None and ctx.isValid():
                    self.initializeGL()
            except Exception:
                pass
        if not self._gl_ready or self._funcs is None or self._program is None or self._vao is None:
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#090d14"))
            p.setPen(QColor(TEXT))
            p.drawText(self.rect(), Qt.AlignCenter, "GPU renderer unavailable — use the 2D slice fallback.")
            p.end()
            return

        paint_t0 = time.perf_counter()
        funcs = self._funcs
        dpr = max(1.0, float(self.devicePixelRatioF()))
        fw = max(1, int(round(self.width() * dpr)))
        fh = max(1, int(round(self.height() * dpr)))
        # Half-resolution interactive orbit / scrub with full-resolution settle.
        fbo = None
        prev_fbo = None
        render_w, render_h = fw, fh
        use_half = self._interactive and self._adaptive_enabled and fw > 8 and fh > 8
        if use_half:
            try:
                from PySide6.QtOpenGL import QOpenGLFramebufferObject
                half_w, half_h = max(1, fw // 2), max(1, fh // 2)
                cand = self._half_fbo
                if cand is None or cand.width() != half_w or cand.height() != half_h:
                    cand = QOpenGLFramebufferObject(half_w, half_h)
                    self._half_fbo = cand
                if cand.isValid():
                    try:
                        prev_fbo = int(funcs.glGetIntegerv(0x8CA6))
                    except Exception:
                        prev_fbo = None
                    cand.bind()
                    fbo = cand
                    render_w, render_h = cand.width(), cand.height()
                else:
                    self._half_fbo = None
            except Exception:
                fbo = None
                prev_fbo = None
        funcs.glViewport(0, 0, render_w, render_h)
        funcs.glDisable(0x0B71)   # GL_DEPTH_TEST
        funcs.glDisable(0x0B44)   # GL_CULL_FACE
        funcs.glDisable(0x0BE2)   # GL_BLEND
        funcs.glClearColor(0.035, 0.051, 0.078, 1.0)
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
            base_radius = 0.5 * max(bmax[0] - bmin[0], bmax[2] - bmin[2]) * 1.18
            program = self._program
            program.bind()
            locs = self._uniform_locs

            def setu(name: str, value) -> None:
                loc = locs.get(name, -1)
                if loc is None or loc < 0:
                    return
                try:
                    if isinstance(value, bool):
                        program.setUniformValue1i(loc, int(value))
                    elif isinstance(value, int):
                        program.setUniformValue1i(loc, value)
                    elif isinstance(value, float):
                        program.setUniformValue1f(loc, value)
                    else:
                        program.setUniformValue(loc, value)
                except Exception:
                    pass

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
            setu("uBaseRadius", float(base_radius))
            setu("uSliceZ", float(slice_z))
            setu("uSliceAxis", float(slice_axis_flag))
            setu("uTime", float(time.monotonic() % 1000.0))
            setu("uCinematic", 1.0 if self._cinematic else 0.0)
            setu("uVolumeGain", 0.031 if self._cinematic else 0.024)
            setu("uDensity", 1.35)
            setu("uSliceAlpha", 0.985)
            setu("uSteps", float(self.adaptive_step_budget()))
            setu("uExposure", 1.7)
            setu("uTint", 2)
            setu("uRhiSlice", 3)
            setu("uDualField", 1 if (self._dual_field != "off" and self._rgba_tint is not None) else 0)
            setu("uDualMix", float(self._dual_mix))
            setu("uClipMin", _qvec(self._clip_min))
            setu("uClipMax", _qvec(self._clip_max))
            rhi_on = self._rhi_transect is not None and bool(getattr(self._rhi_transect, "active", True)) and getattr(self, "_rgba_rhi", None) is not None
            setu("uRhiEnabled", 1 if rhi_on else 0)
            if rhi_on:
                tr = self._rhi_transect
                origin = self._latlon_to_world(tr.start_lat, tr.start_lon, vol.z_min_km) or (0.0, 0.0, 0.0)
                endp = self._latlon_to_world(tr.end_lat, tr.end_lon, vol.z_min_km) or (0.0, 0.0, 1.0)
                dx, dy, dz = endp[0] - origin[0], endp[1] - origin[1], endp[2] - origin[2]
                alen = math.sqrt(dx * dx + dy * dy + dz * dz)
                if alen < 1e-6:
                    along = (0.0, 0.0, 1.0)
                    alen = 1.0
                else:
                    along = (dx / alen, dy / alen, dz / alen)
                normal = _norm((-along[2], 0.0, along[0]))
                setu("uRhiOrigin", _qvec(origin))
                setu("uRhiNormal", _qvec(normal))
                setu("uRhiAlong", _qvec(along))
                setu("uRhiLength", float(alen))
            setu("uHasVolume", 1)
            setu("uHasSlice", 1 if self._rgba_slice is not None else 0)
            setu("uShowLightning", 1 if self._show_lightning else 0)
            setu("uShowBaseplate", 1)
            clip_normal, clip_w, clip_enabled = self._clip_plane()
            setu("uClipEnabled", 1.0 if clip_enabled else 0.0)
            clip_loc = locs.get("uClipPlane", -1)
            if clip_loc is not None and clip_loc >= 0:
                program.setUniformValue(
                    clip_loc, QVector4D(float(clip_normal[0]), float(clip_normal[1]),
                                        float(clip_normal[2]), float(clip_w))
                )

            # Lightning uniforms (up to 8 active strikes), set per array element
            # so PySide6 never has to marshal a generic sequence.
            flashes = self._collect_flashes() if self._show_lightning else [((0.0, 0.0, 0.0), 0.0)] * 8
            vecs = [_qvec(pt) for pt, _i in flashes]
            ints = [float(i) for _pt, i in flashes]
            count = sum(1 for i in ints if i > 0.0)
            setu("uLightningCount", int(min(8, count)))
            for i in range(8):
                try:
                    pl = locs.get(f"u_lightning_pos[{i}]")
                    if pl is None or pl < 0:
                        pl = program.uniformLocation(f"u_lightning_pos[{i}]")
                        locs[f"u_lightning_pos[{i}]"] = pl
                    if pl is not None and pl >= 0:
                        program.setUniformValue(pl, vecs[i])
                    il = locs.get(f"u_lightning_intensity[{i}]")
                    if il is None or il < 0:
                        il = program.uniformLocation(f"u_lightning_intensity[{i}]")
                        locs[f"u_lightning_intensity[{i}]"] = il
                    if il is not None and il >= 0:
                        program.setUniformValue1f(il, ints[i])
                except Exception:
                    pass

            if self._vol_tex is not None:
                self._vol_tex.bind(0)
            if self._slice_tex is not None:
                self._slice_tex.bind(1)
            if self._tint_tex is not None and self._dual_field != "off":
                self._tint_tex.bind(2)
            if self._rhi_slice_tex is not None and rhi_on:
                self._rhi_slice_tex.bind(3)
            self._vao.bind()
            funcs.glDrawArrays(0x0004, 0, 3)  # GL_TRIANGLES
            self._vao.release()
            program.release()

        fbo_image = None
        if fbo is not None:
            try:
                fbo_image = fbo.toImage()
            except Exception:
                fbo_image = None
            try:
                restore = prev_fbo
                if restore is None:
                    try:
                        restore = int(self.defaultFramebufferObject())
                    except Exception:
                        restore = None
                if restore is not None:
                    funcs.glBindFramebuffer(0x8D40, int(restore))
                else:
                    fbo.release()
            except Exception:
                try:
                    fbo.release()
                except Exception:
                    pass
            fbo = None

        # ---- QPainter overlay: frame, slice edge, markers, labels ---------
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setRenderHint(QPainter.TextAntialiasing, True)
            if fbo_image is not None:
                p.drawImage(self.rect(), fbo_image)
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

    # ---- overlay helpers ---------------------------------------------
    def _paint_cell_overlays(self, p: QPainter, bmin, bmax) -> None:
        if not self._show_cells or not self._storm_cells or self._volume is None:
            return
        for cell in self._storm_cells:
            cone = list(getattr(cell, "cone_polygon", []) or [])
            if len(cone) >= 3:
                poly = QPolygonF()
                ok = True
                for lat, lon in cone:
                    pt = self._base_world(float(lat), float(lon))
                    pp = self._project(pt) if pt is not None else None
                    if pp is None:
                        ok = False
                        break
                    poly.append(pp)
                if ok:
                    p.setPen(QPen(QColor(45, 212, 191, 135), 1.2, Qt.DashLine))
                    p.setBrush(QColor(45, 212, 191, 36))
                    p.drawPolygon(poly)
            # Motion vector arrow from the cell centroid.
            centre = self._base_world(cell.centroid_lat, cell.centroid_lon)
            cpt = self._project(centre) if centre is not None else None
            if cpt is not None:
                speed = max(float(cell.speed_mph or 0.0), 0.0)
                heading = float(cell.heading_deg or 0.0)
                # Arrow length scales with speed (~1.4 NM per mph, bounded).
                length_nm = min(42.0, max(6.0, speed * 1.4)) if speed > 0.5 else 8.0
                tlat, tlon = destination_point(cell.centroid_lat, cell.centroid_lon, heading, length_nm)
                tip = self._base_world(tlat, tlon)
                tpt = self._project(tip) if tip is not None else None
                p.setBrush(QColor(45, 212, 191, 230))
                p.setPen(QPen(QColor(45, 212, 191), 2.0))
                if tpt is not None and speed > 0.5:
                    p.drawLine(cpt, tpt)
                    if cell.track_points:
                        for pt_lat, pt_lon, minutes in cell.track_points:
                            wp = self._base_world(float(pt_lat), float(pt_lon))
                            wpp = self._project(wp) if wp is not None else None
                            if wpp is not None:
                                p.setBrush(QColor(94, 234, 212, 210))
                                p.setPen(Qt.NoPen)
                                p.drawEllipse(wpp, 2.2, 2.2)
                # Centroid marker.
                p.setBrush(QColor(245, 158, 11, 235))
                p.setPen(QPen(QColor(9, 13, 20), 1.4))
                p.drawEllipse(cpt, 4.6, 4.6)
                # Floating badge.
                badge = format_cell_badge(cell)
                f = QFont(); f.setPointSize(8); f.setBold(True); p.setFont(f)
                fm = p.fontMetrics()
                bw = fm.horizontalAdvance(badge) + 14
                bh = 20
                rect = QRectF(cpt.x() - bw / 2.0, cpt.y() - 32.0, bw, bh)
                p.setPen(QPen(QColor(45, 212, 191, 120), 1.0))
                p.setBrush(QColor(10, 18, 28, 205))
                p.drawRoundedRect(rect, 5.0, 5.0)
                p.setPen(QColor(TEXT))
                p.drawText(rect, Qt.AlignCenter, badge)

    def _paint_lightning_overlays(self, p: QPainter, bmin, bmax) -> None:
        if not self._show_lightning or self._volume is None:
            return
        now_t = time.monotonic()
        for lat, lon, inten in self._lightning_flashes[:8]:
            self._paint_bolt_marker(p, lat, lon, inten, bmin, now_t)
        for strike in self._lightning_strikes[-24:]:
            inten = _flash_intensity(strike)
            if inten <= 0.03:
                continue
            self._paint_bolt_marker(p, strike.lat, strike.lon, inten, bmin, now_t)

    def _paint_bolt_marker(self, p: QPainter, lat: float, lon: float, intensity: float,
                           bmin, now_t: float) -> None:
        base = self._base_world(lat, lon)
        if base is None:
            return
        bpt = self._project(base)
        if bpt is None:
            return
        top = self._latlon_to_world(lat, lon, None)
        alpha = int(max(0, min(255, 235 * intensity)))
        if alpha <= 4:
            return
        # Vertical bolt line from the baseplate up into the storm.
        if intensity > 0.35:
            p.setPen(QPen(QColor(224, 242, 254, alpha), 1.6))
            p.drawLine(QPointF(bpt.x(), bpt.y()), QPointF(bpt.x(), bpt.y() - 42.0 * intensity - 8.0))
        # Pulsing halo ring.
        pulse = 0.75 + 0.25 * math.sin(now_t * 18.0)
        radius = 5.0 + 12.0 * (1.0 - intensity) * pulse
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(56, 189, 248, int(alpha * 0.55)), 1.4))
        p.drawEllipse(bpt, radius, radius)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(224, 242, 254, min(255, alpha + 20)))
        p.drawEllipse(bpt, 2.6, 2.6)

    def _paint_overlay(self, p: QPainter, bmin, bmax, slice_z: float) -> None:
        w, h = self.width(), self.height()
        dim = QColor(148, 178, 212, 42)
        accent = QColor(ACCENT_HEX)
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

        # Altitude ticks (0/5/10/15 km MSL) on the vertical box edge nearest the viewer.
        vol = self._volume
        if vol is not None:
            edge_x = bmin[0] if self._camera.azimuth_deg <= 0 else bmax[0]
            edge_z = bmin[2]
            max_km = max(15.0, float(vol.z_max_km))
            tick_font = QFont(); tick_font.setPointSize(8); p.setFont(tick_font)
            for km in (0.0, 5.0, 10.0, 15.0):
                if km > max_km + 0.6:
                    continue
                yf = (km - vol.z_min_km) / max(1e-6, vol.z_max_km - vol.z_min_km)
                yf = max(0.0, min(1.0, yf))
                wy = bmin[1] + yf * (bmax[1] - bmin[1])
                tp = self._project((edge_x, wy, edge_z))
                if tp is not None:
                    p.setPen(QPen(QColor(148, 178, 212, 130), 1.0))
                    p.drawLine(QPointF(tp.x() - 5, tp.y()), QPointF(tp.x(), tp.y()))
                    p.setPen(QColor(MUTED))
                    p.drawText(QRectF(tp.x() - 68, tp.y() - 8, 60, 16),
                               Qt.AlignRight | Qt.AlignVCenter, f"{int(km)} km MSL")

        # Storm-cell cones, vectors and badges.
        self._paint_cell_overlays(p, bmin, bmax)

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
            # Glowing amber/red cut-plane rim.
            p.setPen(QPen(QColor(245, 158, 11, 90), 5.0))
            for i in range(4):
                p.drawLine(pp[i], pp[(i + 1) % 4])
            p.setPen(QPen(QColor(AMBER), 1.8))
            for i in range(4):
                p.drawLine(pp[i], pp[(i + 1) % 4])
            if base_mid is not None and top_mid is not None:
                p.setBrush(QColor(AMBER))
                p.setPen(Qt.NoPen)
                handle2 = QPointF((base_mid.x() + top_mid.x()) / 2.0, (base_mid.y() + top_mid.y()) / 2.0)
                for pt in (base_mid, handle2):
                    p.drawEllipse(pt, 3.2, 3.2)

        # Hardware RHI clip plane highlight line at the cut base.
        if self._rhi_clip and self._slice_axis in {"lat", "lon"}:
            if self._slice_axis == "lon":
                c0, c1 = (slice_z, bmin[1], bmin[2]), (slice_z, bmin[1], bmax[2])
            else:
                c0, c1 = (bmin[0], bmin[1], slice_z), (bmax[0], bmin[1], slice_z)
            q0, q1 = self._project(c0), self._project(c1)
            if q0 is not None and q1 is not None:
                p.setPen(QPen(QColor(45, 212, 191, 150), 1.2, Qt.DashLine))
                p.drawLine(q0, q1)
            p.setPen(QColor(ACCENT_HEX))
            f = QFont(); f.setPointSize(8); f.setBold(True); p.setFont(f)
            p.drawText(QRectF(16, h - 24, 280, 16), Qt.AlignLeft | Qt.AlignVCenter,
                       "RHI CUT-PLANE ACTIVE · GL CLIP")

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
                p.setPen(QPen(QColor(AMBER), 1.2, Qt.DashLine))
                for i in range(4):
                    p.drawLine(epp[i], epp[(i + 1) % 4])
                p.drawText(int(epp[0].x()) + 4, int(epp[0].y()) - 4,
                           f"ELEVATION LOCK {self._elevation_km:.1f} km MSL")

        # Lightning halos and bolts.
        self._paint_lightning_overlays(p, bmin, bmax)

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
                p.setPen(QPen(accent, 2.2))
                p.drawEllipse(pt, 7.5, 7.5)
                p.drawLine(QPointF(pt.x() - 12, pt.y()), QPointF(pt.x() + 12, pt.y()))
                p.drawLine(QPointF(pt.x(), pt.y() - 12), QPointF(pt.x(), pt.y() + 12))

        # Cinematic illustrative clouds.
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
        p.setPen(accent)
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
        product = radar_product(vol)
        title, units = product_title_units(product)
        thr = (f" · ≥ {self._threshold_dbz:g} dBZ"
               if self._threshold_dbz > -900.0 and product != PRODUCT_VELOCITY else "")
        p.drawText(16, 40, f"{station} {title.lower()} · {units} · {slice_txt} · height MSL{thr}")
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
            p.setBrush(accent); p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(cx + dx, cy + dy), 3.5, 3.5)
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(cx - 16, cy - 34, 32, 16), Qt.AlignCenter, "N")
        # Compact product legend: dBZ reflectivity or m/s base velocity.
        product = radar_product(vol)
        legend_title, legend_units = product_title_units(product)
        entries = legend_entries_for_product(product, False)
        x = w - 92.0
        top = max(72.0, h * 0.22)
        bar_h = min(240.0, h - top - 70.0)
        if bar_h > 60:
            step_h = bar_h / len(entries)
            p.setPen(QColor(TEXT))
            p.drawText(int(x - 6), int(top - 22), legend_title)
            p.setPen(QColor(MUTED))
            p.drawText(int(x - 6), int(top - 9), legend_units)
            for i, (value, color) in enumerate(entries):
                y = top + bar_h - (i + 1) * step_h
                p.fillRect(QRectF(x, y, 13.0, step_h + 0.6), QColor(color))
                if (product == PRODUCT_VELOCITY and value % 20 == 0) or (product != PRODUCT_VELOCITY and value in (10, 25, 40, 55, 70)):
                    p.setPen(QColor(TEXT))
                    p.drawText(int(x + 19), int(y + step_h + 1), str(value))
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 46), 1.0))
            p.drawRect(QRectF(x, top, 13.0, bar_h))

    # ---- mouse / keyboard interaction --------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._anim_timer.stop()
            self._zoom_target = None
            self._orbit_vel = [0.0, 0.0]
            self._press_pos = event.position()
            self._last_pos = event.position()
            self._press_camera = self._camera.copy()
            self._press_fraction = self._slice_fraction
            self._moved = False
            centre = self._project((0.0, 0.0, self.slice_world_z()))
            if centre is not None and abs(event.position().x() - centre.x()) <= 16.0 and self._volume is not None:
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
            self._begin_interaction()
            cam = self._press_camera.copy()
            cam.azimuth_deg = cam.azimuth_deg - dx * 0.32
            cam.pitch_deg = max(2.0, min(86.0, cam.pitch_deg + dy * 0.26))
            if self._last_pos is not None:
                mdx = pos.x() - self._last_pos.x()
                mdy = pos.y() - self._last_pos.y()
                self._orbit_vel = [
                    self._orbit_vel[0] * 0.6 + (-mdx * 0.32) * 0.4,
                    self._orbit_vel[1] * 0.6 + (mdy * 0.26) * 0.4,
                ]
            self._camera = cam
            self.update()
            event.accept()
            return
        if self._drag_mode == "slice_click" and (event.buttons() & Qt.LeftButton) and self._moved:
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
            if self._drag_mode == "orbit" and (
                abs(self._orbit_vel[0]) > 0.05 or abs(self._orbit_vel[1]) > 0.05
            ) and self.isVisible():
                if not self._anim_timer.isActive():
                    self._anim_timer.start()
            else:
                self._orbit_vel = [0.0, 0.0]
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
            self._begin_interaction()
            factor = math.exp(-delta / 720.0)
            target = max(0.42, min(2.8, self._camera.zoom * factor))
            if self.isVisible():
                self._zoom_target = target
                if not self._anim_timer.isActive():
                    self._anim_timer.start()
            else:
                self._camera.zoom = target
                self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def closeEvent(self, event) -> None:
        for timer_name in ("_anim_timer", "_interactive_timer"):
            timer = getattr(self, timer_name, None)
            if timer is not None:
                try:
                    timer.stop()
                except Exception:
                    pass
        self._interactive = False
        self._destroy_gl_resources()
        super().closeEvent(event)


__all__ = ["FRAGMENT_SHADER", "VERTEX_SHADER", "VolumeRenderWidget"]
