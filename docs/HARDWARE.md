# MIST hardware and large-viewport verification

Date of these measurements: **2026-12-20 (UTC)**. Project: `mist-weather` (source checkout, `tests/test_render.py`).

This record covers large-viewport (4K) and high device-pixel-ratio rendering, GL adapter reporting and the GL teardown check. It follows the honesty rules of `docs/VERIFICATION.md`: only measured values are written as facts, and anything not measured is listed under "Not verified". Passing a test here does not prove the app on other hardware.

## 1. Host used (measured)

| Item | Measured value |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0.0-48-generic |
| Display | X11/XWayland via `xcb`, **1920x1080 px** (508x286 mm) — not a 4K monitor |
| GPU 0 (`nvidia-smi`) | NVIDIA GeForce RTX 5060 Ti, 16311 MiB, driver 620.73.04 |
| GPU 1 (`nvidia-smi`) | NVIDIA GeForce RTX 3050, 6144 MiB, driver 620.73.04 |
| GL adapter seen by MIST in these runs | `NVIDIA GeForce RTX 5060 Ti/PCIe/SSE2`, `3.3.0 NVIDIA 620.73.04`, Qt platform `xcb` |
| Python / packages | Python 3.14.4, PySide6 6.12.1, NumPy 2.5.5 |

The earlier record (`docs/VERIFICATION.md`, 2026-12-19) saw `NVIDIA GeForce RTX 3050/PCIe/SSE2` with driver 595.112.07 on this same machine. MIST does not pin a GPU: it reports the adapter that the system OpenGL stack provides at run time. That adapter can change between sessions or driver updates.

## 2. GL adapter choice and GPU selection

- `mist-weather --check` lists the GPUs that `nvidia-smi` reports (index 0 RTX 5060 Ti 16311 MiB, index 1 RTX 3050 6144 MiB, driver 620.73.04). It does not state which GPU OpenGL will use.
- The GL widget's telemetry (`gl_info`) reports the actual adapter, vendor, renderer and OpenGL version from the current context. The profile tool and tests record these values.
- MIST has **no GPU selector, no per-GPU setting and no split-GPU scheduling**. If a user wants to steer OpenGL to another GPU, that is done outside MIST with the graphics driver's own environment variables (for example `__GLX_VENDOR_LIBRARY_NAME`, `DRI_PRIME`, `MESA_VK_DEVICE_SELECT`). MIST does not read these variables, and no switching mechanism was validated in this run. Treat that as unverified.

## 3. 1080p baseline from the earlier record

From `profile/storm_profile_1080p.json` (2026-12-19, RTX 3050, driver 595.112.07, window clamped to 1920x989):

- Time to first frame: 17.729 ms (widget, from `set_volume`), 28.888 ms (profiler wall).
- `paintGL` CPU time, 30 steady frames: min 0.496 ms, median 0.674 ms, p95 1.110 ms, max 1.171 ms, mean 0.766 ms.
- Wall interval between paints: median 16.316 ms (includes the event-loop wait; not an FPS claim).
- Peak VRAM: `null` — `nvidia-smi` did not attribute memory to the process.

## 4. New measurements (this run, RTX 5060 Ti, driver 620.73.04)

### 4.1 Window-manager clamp on a 1080p display

A normal top-level window cannot be larger than the 1920x1080 screen, so the profile tool was clamped:

| Command | Requested | Measured window | DPR | Framebuffer | Adapter | First frame (widget / wall) | `paintGL` median (30 frames) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tools/profile_storm.py --frames 30 --width 3840 --height 2160` | 3840x2160 | 1920x981 | 1.0 | 1920x981 | RTX 5060 Ti | 20.723 / 31.159 ms | 0.707 ms (p95 1.058, max 1.073) |
| `QT_SCALE_FACTOR=2 tools/profile_storm.py --frames 30 --width 1920 --height 1080` | 1920x1080 logical | 960x491 logical | 2.0 | 1920x982 | RTX 5060 Ti | 15.416 / 25.788 ms | 0.697 ms (p95 1.086, max 1.161) |

Notes: both rows ran 30 steady frames with no failures; stderr was empty. Peak VRAM was `null` in both rows. The first row is **not** a 4K render: the window manager shrank the window to the screen. The second row shows Qt scaling a clamped window; it also does not give a 4K framebuffer.

### 4.2 True 4K render (hidden window with a real GL framebuffer)

`test_real_gl_4k_viewport_renders_without_window_clamp` shows the widget with `WA_DontShowOnScreen` at 3840x2160. Qt still creates a real GL context and FBO at the requested size, so this is a true 4K paint on this GPU, without a visible 4K window (the monitor is 1080p).

Measured over two runs:

- Logical size 3840x2160, DPR 1.0, grabbed framebuffer 3840x2160, Qt platform `xcb`.
- Adapter `NVIDIA GeForce RTX 5060 Ti/PCIe/SSE2`, `3.3.0 NVIDIA 620.73.04`.
- Frames painted: 3; time to first frame 11.139 ms and 17.130 ms.
- `paintGL` CPU time samples (first upload frame then two steady frames): 4.270 / 0.645 / 0.724 ms. Median steady `paintGL` time: 0.687 ms and 0.724 ms across the runs.
- Rendered frame contained more than 30 distinct sampled colours (not blank) and was saved to the test temp dir as `storm_gl_4k.png`.
- No `rendererFailed` signals.

`paintGL` time is CPU time inside paint including texture upload and the QPainter overlay. GPU completion is asynchronous and the wall interval is polled, so these numbers are **not** an FPS claim.

### 4.3 Device pixel ratio 2.0 (4K framebuffer from 1080p logical)

`test_real_gl_dpr2_subprocess_renders_4k_framebuffer` runs a child process with `QT_SCALE_FACTOR=2`:

- Logical size 1920x1080, DPR 2.0, framebuffer 3840x2160, adapter RTX 5060 Ti.
- Frames painted: 4, failures 0, `paintGL` median 1.199 ms.
- No GL teardown warnings on stderr.

## 5. GL teardown check

The teardown fix in `gl_volume.py` (another change, not part of this doc's tests) was exercised by all of these runs:

- `tests/test_render.py` on xcb with `MIST_GL_TEST=1`: **19 passed**, stderr 0 lines, **0** occurrences of `destroy() called without a current context` or `Texture has not been destroyed`.
- Both profiler runs and the DPR 2.0 subprocess: stderr empty, no teardown warnings observed.
- Offscreen run (`QT_QPA_PLATFORM=offscreen`): **15 passed, 4 skipped** (the 4 opt-in GL tests skip without `MIST_GL_TEST=1`).

New test names in `tests/test_render.py`:

- `test_real_gl_4k_viewport_renders_without_window_clamp`
- `test_real_gl_dpr2_subprocess_renders_4k_framebuffer`

Commands used:

```bash
cd mist-weather
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_render.py -q
QT_QPA_PLATFORM=xcb DISPLAY=:0 MIST_GL_TEST=1 .venv/bin/python -m pytest tests/test_render.py -q
QT_QPA_PLATFORM=xcb DISPLAY=:0 .venv/bin/python tools/profile_storm.py --frames 30 --width 3840 --height 2160
QT_QPA_PLATFORM=xcb DISPLAY=:0 QT_SCALE_FACTOR=2 .venv/bin/python tools/profile_storm.py --frames 30 --width 1920 --height 1080
```

## 6. Not verified

- **Another machine's RTX 5060 Ti 16 GB.** This host has one visible to `nvidia-smi` and its GL adapter did the 4K test, but that says nothing about other cards, other drivers or other cooling/power limits.
- **A real visible 4K window on a 4K monitor**, including desktop scaling and a 4K display's window manager. Only a hidden `QOpenGLWidget` FBO at 3840x2160 was measured; the test monitor is 1920x1080.
- **Sustained frame rate or FPS at 4K.** Only per-frame CPU `paintGL` time was recorded, with no GPU timing or vsync measurement.
- **Mixed-GPU selection, split scheduling or device-ID selection** across the RTX 5060 Ti and RTX 3050.
- **Peak VRAM attribution.** `nvidia-smi` returned no memory entry for this process in every run; reported as `null`.
- **Forcing a specific GPU through driver environment variables.** Not read or tested by MIST.
- **A full app window at 4K on another display** (menus, panels, timeline and fallback view at 4K). The 4K check covers the Storm Lab GL viewport only; the 2D fallback and other widgets were not measured at 4K.
