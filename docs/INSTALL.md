# Installing MIST on Linux

There are two ways to install MIST. Both leave your data and settings in
`~/.local/share/mist-weather/` and `~/.config/mist-weather/`.

## 1. One-file package (`.deb`, recommended for Ubuntu/Debian)

Build the package once:

```shell
./setup-dev.sh                # only needed for the build tools / pip
./tools/build_release.sh      # creates dist/mist-weather_0.1.0_amd64.deb
```

The first build downloads the Python wheels into `dist/wheelhouse/` and
reuses them on later builds. The package bundles the app, the launcher,
the desktop entry, the icon and all wheels, so installing it needs no
network access for Python packages.

Install it with `apt` so the declared system dependencies are resolved
automatically:

```shell
sudo apt install ./dist/mist-weather_0.1.0_amd64.deb
```

The package declares: `python3`, `python3-venv`, `libxcb-cursor0`,
`libxcb-icccm4`, `libxcb-image0`, `libxcb-keysyms1`,
`libxcb-render-util0`, `libxkbcommon-x11-0`, `libgl1`, `libegl1`.

What the package installs:

| What | Where |
| --- | --- |
| App code copy and bundled storm data | `/opt/mist-weather/app/` |
| Private virtual environment (made by `postinst` from bundled wheels) | `/opt/mist-weather/venv/` |
| Bundled Python wheels | `/opt/mist-weather/wheels/` |
| Launcher | `/usr/bin/mist-weather` |
| Menu entry | `/usr/share/applications/mist-weather.desktop` |
| Icon | `/usr/share/icons/hicolor/scalable/apps/mist-weather.svg` |

Run MIST from the app menu ("MIST") or with `mist-weather`.

Notes:

- The bundled wheels in the current build target CPython 3.14 and glibc
  2.34 or newer (Ubuntu 22.04 or newer). Rebuild with `MIST_PYTHON=...`
  to target another interpreter.
- `postinst` falls back to `uv` when `python3 -m venv` has no `ensurepip`
  support. If neither works it stops with a clear message; install
  `python3-venv` and run `sudo dpkg --configure -a`.
- Removing the package (`sudo apt remove mist-weather`) removes the app
  and its virtual environment. Cached weather and settings stay until you
  delete `~/.local/share/mist-weather/` and `~/.config/mist-weather/`.

## 2. Per-user install (no root)

From the cloned `mist-weather` folder:

```shell
./install-linux.sh
```

This installs into `~/.local/share/mist-weather/` (or `MIST_HOME`),
creates the launcher `~/.local/bin/mist-weather`, the app-menu entry
`~/.local/share/applications/mist-weather.desktop`, the icon and the
desktop shortcut `~/Desktop/mist-weather.desktop`. It never uses `sudo`.

Useful commands:

```shell
./install-linux.sh --check-deps   # check Python venv support and X11 libraries only
./install-linux.sh --uninstall    # remove code, launcher, shortcut; keep weather cache/settings
```

## Troubleshooting missing requirements

The installer checks both requirements before it copies any files and
prints the exact fix.

**Python cannot make a virtual environment with pip** (`ensurepip` is
missing):

```shell
sudo apt install python3.14-venv     # use your detected Python version
```

or install `uv` (https://docs.astral.sh/uv/). Both scripts use `uv venv
--seed` as an automatic fallback when it is on `PATH`.

**The window does not open and Qt prints "Could not load the Qt platform
plugin xcb"** — an X11 library is missing:

```shell
sudo apt install libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxkbcommon-x11-0
```

You can check the installed app at any time with:

```shell
mist-weather --check
```
