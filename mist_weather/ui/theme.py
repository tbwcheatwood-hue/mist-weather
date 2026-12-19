"""MIST visual identity: ink navy, graphite, white type, thin amber accent."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QPalette

INK_NAVY = "#07111d"
DEEP_NAVY = "#091522"
PANEL = "#0d1a29"
PANEL_ALT = "#111f30"
GRAPHITE = "#182535"
BORDER = "#1d2d40"
BORDER_SOFT = "#172536"
TEXT = "#f3f7fb"
MUTED = "#a9bccf"
DIM = "#7d91a6"
AMBER = "#ffc65a"
AMBER_DIM = "#7d5e2b"
AMBER_BG = "#2a2418"
GREEN = "#58d6a3"
RED = "#ff6b6b"
RED_BG = "#311a1d"
BLUE = "#6db8ff"
BLUE_BG = "#132a40"

FONT_FAMILY = '"Inter", "Noto Sans", "DejaVu Sans", sans-serif'

QSS = f"""
* {{
    font-family: {FONT_FAMILY};
    color: {TEXT};
    outline: none;
}}
QMainWindow, QDialog {{ background: {INK_NAVY}; }}
QWidget#appRoot {{ background: {INK_NAVY}; }}
QWidget#topBar {{ background: {DEEP_NAVY}; border-bottom: 1px solid {BORDER_SOFT}; }}
QWidget#workspaceArea {{ background: {INK_NAVY}; }}
QWidget#presentationBar {{ background: #0c1927; border-bottom: 1px solid {BORDER}; }}
QStatusBar {{ background: {INK_NAVY}; color: {MUTED}; font-size: 10px; border-top: 1px solid {BORDER_SOFT}; }}
QStatusBar::item {{ border: none; }}
QFrame#timelineDock {{ background: {DEEP_NAVY}; border-top: 1px solid {BORDER_SOFT}; }}
QFrame#card {{
    background: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 12px;
}}
QFrame#cardAlt {{
    background: {PANEL_ALT};
    border: 1px solid {BORDER};
    border-radius: 10px;
}}
QFrame#aiPane {{
    background: {DEEP_NAVY};
    border-left: 1px solid {BORDER_SOFT};
}}
QFrame#sidePanel {{ background: {DEEP_NAVY}; border-right: 1px solid {BORDER_SOFT}; }}
QFrame#splitLine {{ background: {BORDER}; max-height: 1px; min-height: 1px; border: none; }}

QLabel {{ background: transparent; }}
QLabel#brand {{ font-size: 22px; font-weight: 800; letter-spacing: 2px; color: {TEXT}; }}
QLabel#brandSub {{ font-size: 9px; color: {MUTED}; letter-spacing: 1.2px; }}
QLabel#pageTitle {{ font-size: 24px; font-weight: 750; color: {TEXT}; }}
QLabel#sectionTitle {{ font-size: 11px; font-weight: 700; color: {MUTED}; letter-spacing: 1.3px; }}
QLabel#cardTitle {{ font-size: 13px; font-weight: 700; color: {TEXT}; }}
QLabel#muted {{ color: {MUTED}; font-size: 12px; }}
QLabel#emptyStateTitle {{ color: {TEXT}; font-size: 20px; font-weight: 700; }}
QLabel#pageTitle {{ font-size: 25px; font-weight: 750; color: {TEXT}; }}
QLabel#small {{ color: {MUTED}; font-size: 11px; }}
QLabel#body {{ color: #d8e3ee; font-size: 13px; }}
QLabel#heroTemp {{ font-size: 72px; font-weight: 300; color: {TEXT}; }}
QLabel#heroCondition {{ font-size: 16px; font-weight: 600; color: #dce8f4; }}
QLabel#alertBanner {{
    background: {RED_BG}; border: 1px solid #6a2d33; border-radius: 10px;
    padding: 10px 12px; color: #ffd7d7; font-size: 12px;
}}
QLabel#alertBanner[tone="none"] {{
    background: #101f2c; border: 1px solid {BORDER}; color: #bbccdc;
}}
QLabel#alertBanner[tone="unavailable"] {{
    background: #2a2216; border: 1px solid #6b552c; color: #ffe2ad;
}}
QLabel#alertBanner[tone="sample"] {{
    background: #1a2332; border: 1px solid {BORDER}; color: #c9d8e8;
}}
QLabel[tone="amber"] {{
    background: {AMBER_BG}; color: {AMBER}; border: 1px solid {AMBER_DIM};
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="live"] {{
    background: #112a24; color: {GREEN}; border: 1px solid #225347;
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="muted"] {{
    background: #132131; color: #a9bfd5; border: 1px solid {BORDER};
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="red"] {{
    background: {RED_BG}; color: #ffb3b3; border: 1px solid #6a2d33;
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}
QLabel[tone="blue"] {{
    background: {BLUE_BG}; color: #a8d5ff; border: 1px solid #264b6d;
    border-radius: 9px; padding: 3px 9px; font-size: 10px; font-weight: 700; letter-spacing: 0.8px;
}}

QPushButton {{
    background: {GRAPHITE}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 9px; padding: 7px 12px; font-size: 12px; font-weight: 600;
}}
QPushButton:hover {{ background: #213348; border-color: #2d465e; }}
QPushButton:pressed {{ background: #122030; }}
QPushButton:disabled {{ color: {DIM}; background: #0f1c2a; border-color: {BORDER_SOFT}; }}
QPushButton:focus {{ border: 1px solid {AMBER}; }}
QPushButton[role="primary"] {{
    background: {AMBER}; color: #1b1407; border: 1px solid {AMBER}; font-weight: 700;
}}
QPushButton[role="primary"]:hover {{ background: #ffd27a; }}
QPushButton[role="ghost"] {{
    background: transparent; color: #c6d6e6; border: 1px solid {BORDER};
}}
QPushButton[role="ghost"]:hover {{ background: #142334; }}
QPushButton[role="nav"] {{
    background: transparent; color: {MUTED}; border: none; border-radius: 0px;
    padding: 10px 14px; font-size: 13px; font-weight: 650;
}}
QPushButton[role="nav"]:hover {{ color: {TEXT}; }}
QPushButton[role="nav"][active="true"] {{
    color: {TEXT}; border-bottom: 2px solid {AMBER}; padding-bottom: 8px;
}}
QPushButton[role="chip"] {{
    background: #101e2e; color: #cddaea; border: 1px solid {BORDER};
    border-radius: 14px; padding: 6px 11px; font-size: 11px; font-weight: 500;
    text-align: left;
}}
QPushButton[role="chip"]:hover {{ border-color: {AMBER_DIM}; color: {TEXT}; background: #17283a; }}
QPushButton[role="link"] {{
    background: transparent; color: {AMBER}; border: none; padding: 2px 0px;
    font-size: 11px; font-weight: 600; text-align: left;
}}
QPushButton[role="link"]:hover {{ color: #ffe0a3; text-decoration: underline; }}
QPushButton[role="row"] {{
    background: transparent; border: 1px solid transparent; border-radius: 8px;
    padding: 5px 8px; text-align: left; font-weight: 500;
}}
QPushButton[role="row"]:hover {{ background: #122234; }}
QPushButton[role="row"][selected="true"] {{
    background: #17283a; border: 1px solid {AMBER_DIM};
}}
QPushButton[role="row"][highlight="true"] {{
    background: {AMBER_BG}; border: 1px solid {AMBER};
}}
QPushButton[role="seg"] {{
    background: #101d2c; border: 1px solid {BORDER}; border-radius: 8px; padding: 6px 10px;
    font-size: 11px; color: #b9cbdd;
}}
QPushButton[role="seg"][active="true"] {{
    background: {AMBER}; color: #1b1407; border-color: {AMBER}; font-weight: 700;
}}
QPushButton[role="danger"] {{ background: #271b1d; border-color: #6a2d33; color: #ffb3b3; }}
QPushButton[role="toggle"]:checked {{
    background: {AMBER_BG}; color: {AMBER}; border-color: {AMBER_DIM}; font-weight: 700;
}}

QComboBox {{
    background: {GRAPHITE}; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 9px; padding: 6px 26px 6px 10px; font-size: 12px;
    min-height: 20px;
}}
QComboBox:hover {{ border-color: #34506a; }}
QComboBox:focus {{ border-color: {AMBER}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{
    image: none; border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 5px solid {MUTED}; margin-right: 8px;
}}
QComboBox QAbstractItemView {{
    background: #101e2e; color: {TEXT}; border: 1px solid {BORDER};
    selection-background-color: #24384f; outline: none; padding: 4px;
}}
QLineEdit, QDoubleSpinBox, QSpinBox {{
    background: #0c1826; color: {TEXT}; border: 1px solid {BORDER};
    border-radius: 9px; padding: 7px 9px; font-size: 12px;
    min-height: 20px;
}}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus {{ border-color: {AMBER}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button, QSpinBox::down-button {{ width: 14px; border: none; background: transparent; }}
QCheckBox {{ color: #c4d4e4; font-size: 12px; spacing: 7px; }}
QCheckBox::indicator {{
    width: 15px; height: 15px; border-radius: 4px; border: 1px solid #3a526b; background: #0c1826;
}}
QCheckBox::indicator:checked {{ background: {AMBER}; border-color: {AMBER}; }}

QSlider::groove:horizontal {{ height: 4px; background: #243548; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {AMBER}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0; border-radius: 7px;
    background: {AMBER}; border: 2px solid #1b1407;
}}
QSlider::groove:vertical {{ width: 4px; background: #243548; border-radius: 2px; }}
QSlider::sub-page:vertical {{ background: {AMBER}; border-radius: 2px; }}
QSlider::handle:vertical {{
    width: 14px; height: 14px; margin: 0 -6px; border-radius: 7px;
    background: {AMBER}; border: 2px solid #1b1407;
}}

QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #223449; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: #304964; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #223449; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}

QToolTip {{
    background: #132235; color: {TEXT}; border: 1px solid #334b65; padding: 5px 7px;
}}
QMenu {{ background: #101e2e; border: 1px solid {BORDER}; padding: 5px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 5px; color: {TEXT}; }}
QMenu::item:selected {{ background: #22364c; }}
QListWidget {{ background: #0c1826; border: 1px solid {BORDER}; border-radius: 8px; padding: 4px; }}
QListWidget::item {{ padding: 5px 6px; border-radius: 4px; }}
QListWidget::item:selected {{ background: #24384f; color: {TEXT}; }}
"""


def apply_theme(app) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(INK_NAVY))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor("#0c1826"))
    palette.setColor(QPalette.AlternateBase, QColor(PANEL))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor(GRAPHITE))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.Highlight, QColor(AMBER))
    palette.setColor(QPalette.HighlightedText, QColor("#1b1407"))
    palette.setColor(QPalette.ToolTipBase, QColor("#132235"))
    palette.setColor(QPalette.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.PlaceholderText, QColor(DIM))
    app.setPalette(palette)
    font = QFont("Inter" if _font_available("Inter") else "DejaVu Sans", 11)
    app.setFont(font)
    app.setStyleSheet(QSS)


def _font_available(family: str) -> bool:
    from PySide6.QtGui import QFontDatabase

    return family in QFontDatabase.families()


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
