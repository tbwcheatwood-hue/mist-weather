"""MIST visual identity: obsidian surfaces, teal accent, atmospheric telemetry.

This module is the single source of truth for the UI design system. Legacy
names (``AMBER``, ``PANEL``, ``QSS`` and the ``role``/``tone`` helpers) remain
exported so existing widgets keep working while new views use the frozen
tokens below.
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

# ---------------------------------------------------------------------------
# Surface hierarchy (deep obsidian / atmospheric slate)
# ---------------------------------------------------------------------------
CANVAS = "#090d14"
INK_NAVY = CANVAS
DEEP_NAVY = "#0b111a"
PANEL = "#101722"
PANEL_SURFACE = PANEL
PANEL_ALT = "#16202e"
INPUT_SURFACE = "#16202e"
ELEVATED = "#16202e"
PANEL_SHEEN_TOP = "#131c2a"
PANEL_SHEEN_BOTTOM = "#0d131d"
GRAPHITE = "#16202e"
BORDER = "#243247"
BORDER_SOFT = "#182231"
BORDER_HAIRLINE = "rgba(148, 178, 212, 0.14)"
ACTIVE_BORDER = "rgba(45, 212, 191, 0.45)"

# ---------------------------------------------------------------------------
# Accent and semantic palette
# ---------------------------------------------------------------------------
ACCENT = "#2dd4bf"
ACCENT_HOVER = "#5eead4"
ACCENT_WASH = "rgba(45, 212, 191, 0.14)"
PRIMARY = ACCENT
LIVE_GREEN = "#22c55e"
LIVE_RED = "#ef4444"
SEVERE_AMBER = "#f59e0b"
SEVERE_AMBER_TINT = "rgba(245, 158, 11, 0.08)"
SEVERE_AMBER_BORDER = "rgba(245, 158, 11, 0.45)"
TEXT_PRIMARY = "#eef4fb"
TEXT_SECONDARY = "#94a8c0"
TEXT_MUTED = "#647992"

# Legacy aliases used by existing widgets. The primary accent is now teal;
# severe-warning amber is available as SEVERE_AMBER / AMBER_WARN.
AMBER = ACCENT
AMBER_DIM = "#1f6f66"
AMBER_BG = "#102a2a"
AMBER_WARN = SEVERE_AMBER
GREEN = LIVE_GREEN
RED = LIVE_RED
RED_BG = "#311a1d"
BLUE = "#38bdf8"
BLUE_BG = "#10283c"
TEXT = TEXT_PRIMARY
MUTED = TEXT_SECONDARY
DIM = TEXT_MUTED

# Official SPC risk palette, dark-mode adapted.
SPC_COLORS: dict[str, str] = {
    "TSTM": "#6ee7b7",
    "MRGL": "#22c55e",
    "SLGT": "#facc15",
    "ENH": "#fb923c",
    "MDT": "#ef4444",
    "HIGH": "#e879f9",
}
SPC_RISK_RANK: dict[str, int] = {
    "TSTM": 1, "MRGL": 2, "SLGT": 3, "ENH": 4, "MDT": 5, "HIGH": 6,
}

# ---------------------------------------------------------------------------
# Typography, spacing and radii
# ---------------------------------------------------------------------------
FONT_FAMILY = '"Inter", "Segoe UI", "Cantarell", "DejaVu Sans", sans-serif'
MONO_FONT_FAMILY = '"JetBrains Mono", "DejaVu Sans Mono", monospace'
FONT_STACK = ["Inter", "Segoe UI", "Cantarell", "DejaVu Sans"]
MONO_FONT_STACK = ["JetBrains Mono", "DejaVu Sans Mono"]
RADIUS_PANEL = 10
RADIUS_CONTROL = 6
RADIUS_PILL = 999

QSS = f"""
* {{
    font-family: {FONT_FAMILY};
    color: {TEXT_PRIMARY};
    outline: none;
}}
QMainWindow, QDialog {{ background: {CANVAS}; }}
QWidget#appRoot {{ background: {CANVAS}; }}
QWidget#topBar, QWidget#commandHeader {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {PANEL_SHEEN_TOP}, stop:1 {DEEP_NAVY});
    border-bottom: 1px solid {BORDER_SOFT};
}}
QWidget#navBar {{
    background: {DEEP_NAVY};
    border-bottom: 1px solid {BORDER_SOFT};
}}
QWidget#workspaceArea {{ background: {CANVAS}; }}
QWidget#presentationBar {{ background: #0c1320; border-bottom: 1px solid {BORDER}; }}
QWidget#telemetryRail {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {PANEL_SHEEN_TOP}, stop:1 {PANEL_SHEEN_BOTTOM});
    border-right: 1px solid {BORDER_SOFT};
}}
QWidget#telemetryFooter {{
    background: {DEEP_NAVY};
    border-top: 1px solid {BORDER_SOFT};
}}
QStatusBar {{ background: {DEEP_NAVY}; color: {TEXT_MUTED}; font-size: 10px; border-top: 1px solid {BORDER_SOFT}; }}
QStatusBar::item {{ border: none; }}
QFrame#timelineDock {{ background: {DEEP_NAVY}; border-top: 1px solid {BORDER_SOFT}; }}
QFrame#card, QFrame#cardGlass {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {PANEL_SHEEN_TOP}, stop:1 {PANEL_SHEEN_BOTTOM});
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: {RADIUS_PANEL}px;
}}
QFrame#cardAlt {{
    background: {INPUT_SURFACE};
    border: 1px solid {BORDER_HAIRLINE};
    border-radius: 8px;
}}
QFrame#severeCard {{
    background: {SEVERE_AMBER_TINT};
    border: 1px solid {SEVERE_AMBER_BORDER};
    border-radius: {RADIUS_PANEL}px;
}}
QFrame#aiPane {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {PANEL_SHEEN_TOP}, stop:1 {DEEP_NAVY});
    border-left: 1px solid {BORDER_SOFT};
}}
QFrame#sidePanel {{ background: {DEEP_NAVY}; border-right: 1px solid {BORDER_SOFT}; }}
QFrame#splitLine, QWidget#splitLine {{ background: {BORDER}; max-height: 1px; min-height: 1px; border: none; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {ACCENT_WASH}; }}

QLabel {{ background: transparent; }}
QLabel#brand {{ font-size: 19px; font-weight: 800; letter-spacing: 1.6px; color: {TEXT_PRIMARY}; }}
QLabel#brandSub {{ font-size: 9px; color: {TEXT_MUTED}; letter-spacing: 1.2px; }}
QLabel#pageTitle {{ font-size: 22px; font-weight: 750; color: {TEXT_PRIMARY}; }}
QLabel#sectionTitle {{ font-size: 10px; font-weight: 700; color: {TEXT_SECONDARY}; letter-spacing: 1.3px; }}
QLabel#cardTitle {{ font-size: 13px; font-weight: 700; color: {TEXT_PRIMARY}; }}
QLabel#muted {{ color: {TEXT_SECONDARY}; font-size: 12px; }}
QLabel#emptyStateTitle {{ color: {TEXT_PRIMARY}; font-size: 20px; font-weight: 700; }}
QLabel#small {{ color: {TEXT_SECONDARY}; font-size: 11px; }}
QLabel#mono, QLabel#telemetry {{ font-family: {MONO_FONT_FAMILY}; font-size: 10px; color: {TEXT_SECONDARY}; }}
QLabel#body {{ color: #d5e1ef; font-size: 13px; }}
QLabel#heroTemp {{ font-size: 68px; font-weight: 300; color: {TEXT_PRIMARY}; letter-spacing: -2px; }}
QLabel#heroCondition {{ font-size: 15px; font-weight: 600; color: #dce8f4; }}
QLabel#alertBanner {{
    background: {SEVERE_AMBER_TINT}; border: 1px solid {SEVERE_AMBER_BORDER}; border-radius: 9px;
    padding: 10px 12px; color: #ffe2ad; font-size: 12px;
}}
QLabel#alertBanner[tone="none"] {{
    background: #0f1a27; border: 1px solid {BORDER_HAIRLINE}; color: #bbccdc;
}}
QLabel#alertBanner[tone="unavailable"] {{
    background: {SEVERE_AMBER_TINT}; border: 1px solid {SEVERE_AMBER_BORDER}; color: #ffe2ad;
}}
QLabel#alertBanner[tone="sample"] {{
    background: #101b2a; border: 1px solid {BORDER_HAIRLINE}; color: #c9d8e8;
}}
QLabel[tone="amber"] {{
    background: {SEVERE_AMBER_TINT}; color: {SEVERE_AMBER}; border: 1px solid {SEVERE_AMBER_BORDER};
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="live"] {{
    background: rgba(34, 197, 94, 0.12); color: {LIVE_GREEN}; border: 1px solid rgba(34, 197, 94, 0.42);
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="muted"] {{
    background: #111b29; color: {TEXT_SECONDARY}; border: 1px solid {BORDER_HAIRLINE};
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="red"] {{
    background: rgba(239, 68, 68, 0.14); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.45);
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="blue"] {{
    background: rgba(56, 189, 248, 0.12); color: #a8d5ff; border: 1px solid rgba(56, 189, 248, 0.38);
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="teal"] {{
    background: {ACCENT_WASH}; color: {ACCENT}; border: 1px solid {ACTIVE_BORDER};
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}

QPushButton {{
    background: {GRAPHITE}; color: {TEXT_PRIMARY}; border: 1px solid {BORDER_HAIRLINE};
    border-radius: {RADIUS_CONTROL}px; padding: 7px 12px; font-size: 12px; font-weight: 600;
}}
QPushButton:hover {{ background: #1c2a3c; border-color: {ACTIVE_BORDER}; }}
QPushButton:pressed {{ background: #0f1a28; }}
QPushButton:disabled {{ color: {DIM}; background: #0e1622; border-color: {BORDER_SOFT}; }}
QPushButton:focus {{ border: 1px solid {ACCENT}; }}
QPushButton[role="primary"] {{
    background: {ACCENT}; color: #041614; border: 1px solid {ACCENT}; font-weight: 700;
}}
QPushButton[role="primary"]:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton[role="ghost"] {{
    background: transparent; color: #c6d6e6; border: 1px solid {BORDER_HAIRLINE};
}}
QPushButton[role="ghost"]:hover {{ background: {ACCENT_WASH}; color: {TEXT_PRIMARY}; border-color: {ACTIVE_BORDER}; }}
QPushButton[role="nav"] {{
    background: transparent; color: {TEXT_SECONDARY}; border: 1px solid transparent; border-radius: 7px;
    padding: 6px 12px; font-size: 11px; font-weight: 700; letter-spacing: 0.8px;
}}
QPushButton[role="nav"]:hover {{ color: {TEXT_PRIMARY}; background: #111c2b; }}
QPushButton[role="nav"][active="true"] {{
    color: {TEXT_PRIMARY}; background: {ACCENT_WASH}; border: 1px solid {ACTIVE_BORDER};
    border-bottom: 2px solid {ACCENT};
}}
QPushButton[role="chip"] {{
    background: #111c2b; color: #cddaea; border: 1px solid {BORDER_HAIRLINE};
    border-radius: 14px; padding: 6px 11px; font-size: 11px; font-weight: 500;
    text-align: left;
}}
QPushButton[role="chip"]:hover {{ border-color: {ACTIVE_BORDER}; color: {TEXT_PRIMARY}; background: #16283a; }}
QPushButton[role="link"] {{
    background: transparent; color: {ACCENT}; border: none; padding: 2px 0px;
    font-size: 11px; font-weight: 600; text-align: left;
}}
QPushButton[role="link"]:hover {{ color: {ACCENT_HOVER}; text-decoration: underline; }}
QPushButton[role="row"] {{
    background: transparent; border: 1px solid transparent; border-radius: 8px;
    padding: 5px 8px; text-align: left; font-weight: 500;
}}
QPushButton[role="row"]:hover {{ background: #111f2f; }}
QPushButton[role="row"][selected="true"] {{ background: #142434; border: 1px solid {ACTIVE_BORDER}; }}
QPushButton[role="row"][highlight="true"] {{ background: {ACCENT_WASH}; border: 1px solid {ACCENT}; }}
QPushButton[role="seg"] {{
    background: #111c2b; border: 1px solid {BORDER_HAIRLINE}; border-radius: {RADIUS_CONTROL}px;
    padding: 6px 10px; font-size: 11px; color: #b9cbdd;
}}
QPushButton[role="seg"]:hover {{ border-color: {ACTIVE_BORDER}; color: {TEXT_PRIMARY}; }}
QPushButton[role="seg"][active="true"] {{
    background: {ACCENT}; color: #041614; border-color: {ACCENT}; font-weight: 700;
}}
QPushButton[role="danger"] {{ background: #271b1d; border-color: #6a2d33; color: #ffb3b3; }}
QPushButton[role="toggle"]:checked {{
    background: {ACCENT_WASH}; color: {ACCENT}; border-color: {ACTIVE_BORDER}; font-weight: 700;
}}

QComboBox {{
    background: {INPUT_SURFACE}; color: {TEXT_PRIMARY}; border: 1px solid {BORDER_HAIRLINE};
    border-radius: {RADIUS_CONTROL}px; padding: 6px 26px 6px 10px; font-size: 12px;
    min-height: 20px;
}}
QComboBox:hover {{ border-color: {ACTIVE_BORDER}; }}
QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{
    image: none; border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_SECONDARY}; margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background: #111c2b; color: {TEXT_PRIMARY}; border: 1px solid {BORDER_HAIRLINE};
    selection-background-color: {ACCENT_WASH}; selection-color: {ACCENT}; outline: none; padding: 4px;
}}
QLineEdit, QDoubleSpinBox, QSpinBox {{
    background: {INPUT_SURFACE}; color: {TEXT_PRIMARY}; border: 1px solid {BORDER_HAIRLINE};
    border-radius: {RADIUS_CONTROL}px; padding: 7px 9px; font-size: 12px;
    min-height: 20px;
}}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus {{ border-color: {ACCENT}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button, QSpinBox::down-button {{ width: 14px; border: none; background: transparent; }}
QCheckBox {{ color: #c4d4e4; font-size: 12px; spacing: 7px; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: 4px; border: 1px solid #3a526b; background: #0c1826;
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

QSlider::groove:horizontal {{ height: 4px; background: #223246; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0; border-radius: 7px;
    background: {ACCENT}; border: 2px solid #06201e;
}}
QSlider::groove:vertical {{ width: 4px; background: #223246; border-radius: 2px; }}
QSlider::sub-page:vertical {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:vertical {{
    width: 14px; height: 14px; margin: 0 -6px; border-radius: 7px;
    background: {ACCENT}; border: 2px solid #06201e;
}}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #223449; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {AMBER_DIM}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #223449; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}

QToolTip {{
    background: #132235; color: {TEXT_PRIMARY}; border: 1px solid {ACTIVE_BORDER}; padding: 5px 7px;
}}
QMenu {{ background: #111c2b; border: 1px solid {BORDER_HAIRLINE}; padding: 5px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 5px; color: {TEXT_PRIMARY}; }}
QMenu::item:selected {{ background: {ACCENT_WASH}; }}
QListWidget {{ background: #0d1622; border: 1px solid {BORDER_HAIRLINE}; border-radius: 8px; padding: 4px; }}
QListWidget::item {{ padding: 5px 6px; border-radius: 4px; }}
QListWidget::item:selected {{ background: {ACCENT_WASH}; color: {TEXT_PRIMARY}; }}
"""


def _font_available(family: str) -> bool:
    try:
        return family in QFontDatabase.families()
    except Exception:
        return False


def pick_font_family(stack: list[str] | None = None, fallback: str = "DejaVu Sans") -> str:
    """Return the first installed font from a stack."""
    for family in stack or FONT_STACK:
        if _font_available(family):
            return family
    return fallback


# Selectable appearance themes. Each maps the frozen obsidian token names to
# a small override set, then swaps them in the generated QSS.
THEME_NAMES: dict[str, str] = {
    "obsidian": "Obsidian Teal (default)",
    "high_contrast": "High Contrast",
    "ocean": "Deep Ocean Blue",
    "amber": "Severe Amber",
}
_THEME_OVERRIDES: dict[str, dict[str, str]] = {
    "obsidian": {},
    "high_contrast": {
        "#090d14": "#000000", "#0b111a": "#000000", "#101722": "#070b12",
        "#16202e": "#0d1622", "#eef4fb": "#ffffff", "#94a8c0": "#d8e4f2",
        "#647992": "#b9c8d9", "#2dd4bf": "#ffd400", "#5eead4": "#ffe566",
    },
    "ocean": {
        "#2dd4bf": "#38bdf8", "#5eead4": "#7dd3fc", "#1f6f66": "#1e5f86",
        "#102a2a": "#0e2438", "#041614": "#04121f",
    },
    "amber": {
        "#2dd4bf": "#f59e0b", "#5eead4": "#fbbf24", "#1f6f66": "#7a5a18",
        "#102a2a": "#2a2110", "#041614": "#1a1204",
    },
}


def normalize_theme(name: str | None) -> str:
    key = str(name or "obsidian").strip().lower().replace("-", "_")
    if key in {"contrast", "black"}:
        key = "high_contrast"
    return key if key in _THEME_OVERRIDES else "obsidian"


def theme_qss(name: str | None = None) -> str:
    key = normalize_theme(name)
    overrides = _THEME_OVERRIDES.get(key) or {}
    if not overrides:
        return QSS
    out = QSS
    for old, new in overrides.items():
        out = out.replace(old, new)
        out = out.replace(old.upper(), new.upper())
    return out


def apply_theme(app, theme: str | None = None) -> None:
    key = normalize_theme(theme)
    overrides = _THEME_OVERRIDES.get(key) or {}
    def col(token: str) -> str:
        return overrides.get(token, token)
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(col(CANVAS)))
    palette.setColor(QPalette.WindowText, QColor(col(TEXT_PRIMARY)))
    palette.setColor(QPalette.Base, QColor("#0d1622"))
    palette.setColor(QPalette.AlternateBase, QColor(col(PANEL)))
    palette.setColor(QPalette.Text, QColor(col(TEXT_PRIMARY)))
    palette.setColor(QPalette.Button, QColor(col(INPUT_SURFACE)))
    palette.setColor(QPalette.ButtonText, QColor(col(TEXT_PRIMARY)))
    palette.setColor(QPalette.Highlight, QColor(col(ACCENT)))
    palette.setColor(QPalette.HighlightedText, QColor(col("#041614")))
    palette.setColor(QPalette.ToolTipBase, QColor("#132235"))
    palette.setColor(QPalette.ToolTipText, QColor(col(TEXT_PRIMARY)))
    palette.setColor(QPalette.PlaceholderText, QColor(col(DIM)))
    app.setPalette(palette)
    app.setFont(QFont(pick_font_family(), 10))
    app.setStyleSheet(theme_qss(key))


def role(widget, value: str) -> None:
    widget.setProperty("role", value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def tone(widget, value: str) -> None:
    widget.setProperty("tone", value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()
