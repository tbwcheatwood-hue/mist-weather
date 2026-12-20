"""Collapsible AI Weather Desk pane. The guide explains; the data answers."""
from __future__ import annotations

import html
import re

from PySide6.QtCore import QPoint, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..ai.base import validate_endpoint_url
from ..contracts import AIStreamChunk, default_ai_base_url, normalize_ai_provider
from .theme import (
    ACCENT,
    ACCENT_WASH,
    ACTIVE_BORDER,
    AMBER,
    BORDER_HAIRLINE,
    LIVE_GREEN,
    LIVE_RED,
    MUTED,
    PANEL_ALT,
    RED,
    SEVERE_AMBER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    role,
    tone,
)
from .widgets import Card, HLine, Pill

MORNING_QUESTION = "Morning brief"
STORM_THREAT_QUESTION = "Storm threat check"
DRY_QUESTION = "Best dry window today"
COMPARE_QUESTION = "Compare saved cities"

QUICK_ACTIONS = [
    ("Morning Brief", MORNING_QUESTION),
    ("Storm Threat Check", STORM_THREAT_QUESTION),
    ("Best Dry Window Today", DRY_QUESTION),
    ("Compare Saved Cities", COMPARE_QUESTION),
]
# 2x2 quick-action grid shown above the composer.
DESK_QUICK_ACTIONS = [
    ("Generate Morning Brief", MORNING_QUESTION),
    ("Storm Threat Check", STORM_THREAT_QUESTION),
    ("Run Dry-Window Presets", DRY_QUESTION),
    ("Radar Cross-Section", "Radar cross-section for the nearest storm cell"),
]
QUICK_QUESTIONS = QUICK_ACTIONS + [
    ("Why is there a gap?", "Why is there a gap here?"),
    ("Official alerts", "Are there any official warnings for this location?"),
    ("Weekly severe weather summary", "Give me the weekly severe weather summary"),
]

PROVIDER_LABELS = {
    "ollama": "OLLAMA",
    "lm_studio": "LM STUDIO",
    "llama_server": "LLAMA-SERVER",
    "vllm": "VLLM",
    "openai_compatible": "OPENAI-COMPATIBLE",
}

KIND_TITLES = {
    "dry_window": "DRY WINDOW",
    "gap": "RADAR GAP",
    "alerts": "OFFICIAL ALERTS · MODEL BYPASSED",
    "general": "WEATHER SUMMARY",
    "morning_brief": "MORNING BRIEF",
    "storm_threat": "STORM THREAT CHECK",
    "compare_locations": "SAVED CITY COMPARISON",
}

_SAFE_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")


def _open_safe_link(url: str) -> None:
    if isinstance(url, str) and url.startswith(("http://", "https://")):
        QDesktopServices.openUrl(QUrl(url))


def _markdown_inline(escaped: str) -> str:
    def link_repl(match: re.Match) -> str:
        label, url = match.group(1), match.group(2)
        if not url.startswith(("http://", "https://")):
            return match.group(0)
        return f'<a href="{url}" style="color: {AMBER};">{label}</a>'

    text = _SAFE_LINK_RE.sub(link_repl, escaped)
    text = re.sub(r"`([^`]+)`", r'<code style="background:#13263a; color:#a5f3ea; padding:1px 4px;">\1</code>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__([^_]+)__", r"<b>\1</b>", text)
    return text


def render_markdown(text: str) -> str:
    """Small, safe markdown-to-rich-text transform for QLabel.

    Raw HTML is escaped first. Only headings, lists, bold, inline code and
    http(s) markdown links are rendered; no arbitrary HTML or links execute.
    """
    source = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    code_lines: list[str] = []
    in_code = False
    for line in source.split("\n"):
        if line.strip().startswith("```"):
            if in_code:
                lines.append("<pre style='background:#0b1a2a; padding:6px;'>" + html.escape("\n".join(code_lines)) + "</pre>")
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue
        escaped = html.escape(line)
        if line.startswith("### "):
            lines.append(f"<span style='font-size:12px; font-weight:700; color:{ACCENT}; letter-spacing:0.6px;'>" + _markdown_inline(html.escape(line[4:])) + "</span>")
        elif line.startswith("## "):
            lines.append(f"<span style='font-size:13px; font-weight:700; color:{ACCENT}; letter-spacing:0.6px;'>" + _markdown_inline(html.escape(line[3:])) + "</span>")
        elif line.startswith("# "):
            lines.append(f"<span style='font-size:14px; font-weight:800; color:{ACCENT}; letter-spacing:0.8px;'>" + _markdown_inline(html.escape(line[2:])) + "</span>")
        elif re.match(r"^\s*[-*]\s+", line):
            lines.append("&nbsp;&nbsp;• " + _markdown_inline(re.sub(r"^\s*[-*]\s+", "", escaped)))
        elif re.match(r"^\s*\d+\.\s+", line):
            lines.append(_markdown_inline(escaped))
        elif not line.strip():
            lines.append("<br>")
        else:
            lines.append(_markdown_inline(escaped))
    if in_code and code_lines:
        lines.append("<pre style='background:#0b1a2a; padding:6px;'>" + html.escape("\n".join(code_lines)) + "</pre>")
    return "<br>".join(lines)



class AnswerCard(QFrame):
    def __init__(self, answer, state, parent=None):
        super().__init__(parent)
        self.setObjectName("cardGlass")
        self.setStyleSheet(
            f"QFrame#cardGlass {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, "
            f"stop:0 #121d2c, stop:1 #0d1521); border: 1px solid {BORDER_HAIRLINE}; "
            f"border-left: 2px solid {ACCENT}; border-radius: 10px; }}"
        )
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.answer = answer
        self.state = state
        lay = QVBoxLayout(self)
        lay.setContentsMargins(13, 11, 13, 12)
        lay.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(6)
        kind = QLabel(KIND_TITLES.get(answer.kind, "WEATHER DESK"))
        kind.setObjectName("sectionTitle")
        top.addWidget(kind)
        top.addStretch(1)
        src = answer.answer_source
        if src == "ollama":
            badge = Pill("OLLAMA · VALIDATED", "live")
        elif src == "lm_studio":
            badge = Pill("LM STUDIO · VALIDATED", "live")
        elif src in {"llama_server", "vllm", "openai_compatible"}:
            badge = Pill(f"{PROVIDER_LABELS.get(src, src.upper())} · VALIDATED", "live")
        elif src == "deterministic_fallback":
            badge = Pill("DETERMINISTIC FALLBACK", "amber")
        else:
            badge = Pill("DETERMINISTIC", "muted")
        badge.setToolTip(
            "Calculated in code from validated data; no language model was used."
            if src == "deterministic" else
            "A local model wrote the wording. Every number and citation passed validation."
            if src in {"ollama", "lm_studio"} else
            answer.fallback_reason or "The local model answer was rejected; deterministic answer shown."
        )
        top.addWidget(badge)
        lay.addLayout(top)

        head = QLabel(answer.headline)
        head.setWordWrap(True)
        head.setTextFormat(Qt.PlainText)
        head.setStyleSheet(
            f"font-size: 14px; font-weight: 750; color: {('#ffb3b3' if answer.kind == 'alerts' else TEXT_PRIMARY)};"
        )
        head.setMinimumWidth(0)
        head.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(head)

        body = QLabel()
        body.setWordWrap(True)
        body.setTextFormat(Qt.RichText)
        body.setText(render_markdown(answer.text))
        body.setOpenExternalLinks(False)
        body.linkActivated.connect(_open_safe_link)
        body.setStyleSheet("font-size: 12px; color: #d6e2ee; line-height: 140%;")
        body.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        body.setMinimumWidth(0)
        body.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(body)

        if answer.fallback_reason:
            note = QLabel("Model answer not used: " + answer.fallback_reason)
            note.setWordWrap(True)
            note.setTextFormat(Qt.PlainText)
            note.setStyleSheet("font-size: 10px; color: #e3bd7f;")
            lay.addWidget(note)

        if answer.citations:
            lay.addWidget(HLine())
            cap = QLabel("SOURCES & ACTIONS")
            cap.setObjectName("sectionTitle")
            lay.addWidget(cap)
            for citation in answer.citations:
                if citation.action == "open_url":
                    text = f"Open source  ·  {citation.label}"
                elif citation.action == "show_periods":
                    text = f"Show in Today  ·  {citation.label}"
                elif citation.action == "select_period":
                    text = f"Jump to period  ·  {citation.label}"
                elif citation.action == "select_scan":
                    text = f"Return to scan  ·  {citation.label}"
                else:
                    text = citation.label
                btn = QPushButton(text)
                btn.setProperty("role", "link")
                btn.setCursor(Qt.PointingHandCursor)
                btn.setToolTip(citation.url or citation.target or citation.label)
                btn.setAccessibleName(text)
                btn.clicked.connect(lambda _=False, c=citation: self._open_citation(c))
                lay.addWidget(btn)

        if answer.tool_trace:
            trace = QLabel("Read-only tools: " + " → ".join(answer.tool_trace))
            trace.setObjectName("small")
            trace.setWordWrap(True)
            lay.addWidget(trace)
        if answer.elapsed_ms:
            meta = QLabel(f"{answer.elapsed_ms} ms")
            meta.setObjectName("small")
            lay.addWidget(meta)

    def _open_citation(self, citation) -> None:
        if citation.action == "open_url":
            if citation.url:
                _open_safe_link(citation.url)
            return
        if citation.action == "show_periods":
            keys = [k for k in (citation.target or "").split(",") if k]
            self.state.highlight_period_keys.update(keys)
            if keys:
                self.state.focus_period(keys[0], highlight=True)
            self.state.set_workspace("today")
            return
        if citation.action == "select_period":
            self.state.focus_period(citation.target, highlight=True)
            self.state.set_workspace("today")
            return
        if citation.action == "select_scan":
            self.state.set_cursor_frame(citation.target, keep_selection=True)
            self.state.set_workspace("storm")
            return


class AIPane(QFrame):
    collapseRequested = Signal()

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.setObjectName("aiPane")
        self.setMinimumWidth(280)
        self.setMaximumWidth(410)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self._settings_open = False
        self._models_loaded = False
        self._answer_cards: list[AnswerCard] = []
        self._conversation_widgets: list[QWidget] = []
        self._stream_card: QFrame | None = None
        self._stream_label: QLabel | None = None
        self._stream_text = ""
        self._stream_note = ""
        self._stream_closed = False
        self._cancel_requested = False
        self._busy = False
        self._models_request = 0
        self._last_default_base = default_ai_base_url("ollama")
        self._dots_step = 0
        self._stream_dots_label: QLabel | None = None
        self._model_menu: QMenu | None = None
        self._dot_timer = QTimer(self)
        self._dot_timer.setInterval(340)
        self._dot_timer.timeout.connect(self._animate_stream_dots)
        self._build()
        state.aiBusy.connect(self._on_busy)
        state.aiAnswer.connect(self._on_answer)
        state.aiError.connect(self._on_error)
        state.aiTestResult.connect(self._on_test_result)
        state.aiConfigChanged.connect(self._refresh_config_labels)
        if hasattr(state, "aiStreamChunk"):
            try:
                state.aiStreamChunk.connect(self._on_stream_signal)
            except Exception:  # noqa: BLE001 - optional streaming hook
                pass
        self._refresh_config_labels()

    # ---- UI construction ---------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 10)
        root.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        badge = QLabel("AI")
        badge.setAlignment(Qt.AlignCenter)
        badge.setFixedSize(28, 28)
        badge.setStyleSheet(
            f"background: {ACCENT_WASH}; color: {ACCENT}; border: 1px solid {ACTIVE_BORDER}; "
            "border-radius: 7px; font-size: 10px; font-weight: 800; letter-spacing: 0.4px;"
        )
        head.addWidget(badge)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        title = QLabel("MIST AI DESK")
        title.setStyleSheet(
            f"font-size: 13px; font-weight: 800; letter-spacing: 1.2px; color: {TEXT_PRIMARY};"
        )
        titles.addWidget(title)
        status_row = QHBoxLayout()
        status_row.setSpacing(4)
        self.connection_dot = QLabel("●")
        self.connection_dot.setStyleSheet(f"color: {MUTED}; font-size: 10px;")
        self.connection_dot.setToolTip("Model connection status")
        status_row.addWidget(self.connection_dot)
        self.connection_label = QLabel("OFFLINE · DETERMINISTIC DATA")
        self.connection_label.setObjectName("mono")
        self.connection_label.setMinimumWidth(0)
        self.connection_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        status_row.addWidget(self.connection_label, 1)
        titles.addLayout(status_row)
        head.addLayout(titles, 1)
        self.model_btn = QPushButton("MODEL ▾")
        self.model_btn.setProperty("role", "ghost")
        self.model_btn.setFixedHeight(24)
        self.model_btn.setToolTip("Choose a loaded local model")
        self.model_btn.clicked.connect(self._show_model_menu)
        head.addWidget(self.model_btn)
        collapse_btn = QPushButton("▾")
        collapse_btn.setProperty("role", "ghost")
        collapse_btn.setFixedSize(24, 24)
        collapse_btn.setToolTip("Collapse the AI Weather Desk (A)")
        collapse_btn.setAccessibleName("Collapse AI Weather Desk")
        collapse_btn.clicked.connect(self.collapseRequested.emit)
        head.addWidget(collapse_btn)
        root.addLayout(head)

        self.model_pill = Pill("NO MODEL", "muted")

        # Model selector + connection indicator bar.
        self.model_bar = QFrame()
        self.model_bar.setObjectName("cardAlt")
        mb = QHBoxLayout(self.model_bar)
        mb.setContentsMargins(8, 4, 8, 4)
        mb.setSpacing(6)
        mb.addWidget(self.model_pill)
        self.quick_model_combo = QComboBox()
        self.quick_model_combo.setEditable(True)
        self.quick_model_combo.setInsertPolicy(QComboBox.NoInsert)
        self.quick_model_combo.setMinimumContentsLength(8)
        self.quick_model_combo.lineEdit().setPlaceholderText("Select model…")
        self.quick_model_combo.setToolTip("Choose a loaded model. Edit the endpoint in Guide settings.")
        self.quick_model_combo.activated.connect(self._on_quick_model_chosen)
        self.quick_model_combo.lineEdit().editingFinished.connect(self._on_quick_model_chosen)
        mb.addWidget(self.quick_model_combo, 1)
        self.open_models_btn = QPushButton("Models")
        self.open_models_btn.setProperty("role", "ghost")
        self.open_models_btn.setFixedHeight(24)
        self.open_models_btn.setToolTip("Open model settings and fetch available models")
        self.open_models_btn.clicked.connect(self._open_settings_from_bar)
        mb.addWidget(self.open_models_btn)
        root.addWidget(self.model_bar)

        settings_btn = QPushButton("Guide settings  ·  Ollama / LM Studio")
        settings_btn.setProperty("role", "ghost")
        settings_btn.setCheckable(True)
        settings_btn.setToolTip("Choose an optional local model. Deterministic answers work without one.")
        settings_btn.clicked.connect(self._toggle_settings)
        root.addWidget(settings_btn)
        self._settings_btn = settings_btn
        self.settings_btn = settings_btn

        self.settings_panel = self._build_settings_panel()
        self.settings_panel.setVisible(False)
        root.addWidget(self.settings_panel)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.content = QWidget()
        self.content.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.content.setMinimumWidth(0)
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 2, 2, 2)
        self.content_layout.setSpacing(10)

        # Empty state
        self.empty = QFrame()
        self.empty.setObjectName("cardAlt")
        empty_lay = QVBoxLayout(self.empty)
        empty_lay.setContentsMargins(14, 14, 14, 14)
        empty_lay.setSpacing(8)
        e1 = QLabel("Ask the forecast or the storm")
        e1.setStyleSheet("font-size: 14px; font-weight: 700;")
        empty_lay.addWidget(e1)
        e2 = QLabel(
            "MIST calculates the answer in code and attaches its sources. "
            "A local model can rephrase it only after every number and citation passes validation. "
            "Official warnings always bypass the model."
        )
        e2.setObjectName("muted")
        e2.setWordWrap(True)
        empty_lay.addWidget(e2)
        for label, question in QUICK_QUESTIONS:
            btn = QPushButton(f"{label}  →")
            btn.setProperty("role", "chip")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(question)
            btn.clicked.connect(lambda _=False, q=question: self.submit_question(q))
            empty_lay.addWidget(btn)
        self.content_layout.addWidget(self.empty)
        self.content_layout.addStretch(1)
        self.scroll.setWidget(self.content)
        root.addWidget(self.scroll, 1)

        # Busy row
        self.busy_row = QWidget()
        busy_lay = QHBoxLayout(self.busy_row)
        busy_lay.setContentsMargins(0, 0, 0, 0)
        busy_lay.setSpacing(8)
        self.busy_label = QLabel("Reading validated data…")
        self.busy_label.setObjectName("muted")
        busy_lay.addWidget(self.busy_label, 1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setProperty("role", "ghost")
        self.cancel_btn.setToolTip("Stop the local model request. Deterministic data stays available.")
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        busy_lay.addWidget(self.cancel_btn)
        self.busy_row.setVisible(False)
        root.addWidget(self.busy_row)

        # 2x2 quick-action chip grid above the composer.
        self.quick_buttons: dict[str, QPushButton] = {}
        self.quick_grid_widget = QWidget()
        quick_grid = QGridLayout(self.quick_grid_widget)
        quick_grid.setContentsMargins(0, 0, 0, 0)
        quick_grid.setHorizontalSpacing(6)
        quick_grid.setVerticalSpacing(6)
        desk_buttons: list[QPushButton] = []
        for idx, (label, question) in enumerate(DESK_QUICK_ACTIONS):
            btn = QPushButton(label)
            btn.setProperty("role", "chip")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(question)
            btn.setAccessibleName(label)
            btn.setMinimumWidth(0)
            btn.clicked.connect(lambda _=False, q=question: self.submit_question(q))
            quick_grid.addWidget(btn, idx // 2, idx % 2)
            desk_buttons.append(btn)
        quick_grid.setColumnStretch(0, 1)
        quick_grid.setColumnStretch(1, 1)
        self._quick_grid = quick_grid
        self._quick_desk_buttons = desk_buttons
        self._quick_cols = 2
        # Canonical action keys (and legacy aliases used by earlier tests).
        self.quick_buttons = {
            "Morning Brief": desk_buttons[0],
            "Generate Morning Brief": desk_buttons[0],
            "Storm Threat Check": desk_buttons[1],
            "Best Dry Window Today": desk_buttons[2],
            "Run Dry-Window Presets": desk_buttons[2],
            "Compare Saved Cities": desk_buttons[3],
            "Radar Cross-Section": desk_buttons[3],
        }
        root.addWidget(self.quick_grid_widget)

        # Recessed composer with bright teal Send / crimson Stop.
        composer = QFrame()
        composer.setObjectName("composerBar")
        composer.setStyleSheet(
            f"QFrame#composerBar {{ background: #0b131f; border: 1px solid {BORDER_HAIRLINE}; "
            f"border-radius: 10px; }}"
        )
        input_row = QHBoxLayout(composer)
        input_row.setContentsMargins(6, 5, 6, 5)
        input_row.setSpacing(6)
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Ask Mist AI about current weather or radar cell…")
        self.input_edit.setAccessibleName("Question for the MIST Weather Desk")
        self.input_edit.setStyleSheet(
            "QLineEdit { background: transparent; border: none; padding: 5px 4px; "
            "font-size: 12px; color: #e6eff8; }"
        )
        self.input_edit.returnPressed.connect(self._submit_current)
        input_row.addWidget(self.input_edit, 1)
        self.send_btn = QPushButton("Send")
        self.send_btn.setProperty("role", "primary")
        self.send_btn.setAccessibleName("Send question")
        self.send_btn.setFixedHeight(30)
        self.send_btn.setMinimumWidth(64)
        self.send_btn.setToolTip("Send the question to the AI Weather Desk")
        self.send_btn.clicked.connect(self._on_send_clicked)
        input_row.addWidget(self.send_btn)
        root.addWidget(composer)

        foot = QLabel(
            "Read-only: no shell, browsing, private files or alert changes. "
            "MIST supplements official warning channels; it does not replace them."
        )
        foot.setObjectName("small")
        foot.setWordWrap(True)
        root.addWidget(foot)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reflow_quick_actions()

    def _reflow_quick_actions(self) -> None:
        """Use one column for the quick actions when the AI rail is narrow."""
        grid = getattr(self, "_quick_grid", None)
        btns = getattr(self, "_quick_desk_buttons", None)
        if grid is None or not btns:
            return
        cols = 1 if int(self.width()) < 350 else 2
        if cols == getattr(self, "_quick_cols", 2):
            return
        self._quick_cols = cols
        for btn in btns:
            grid.removeWidget(btn)
        for c in range(2):
            grid.setColumnStretch(c, 0)
        for i, btn in enumerate(btns):
            grid.addWidget(btn, i // cols, i % cols)
            btn.show()
        grid.setColumnStretch(0, 1)
        if cols == 2:
            grid.setColumnStretch(1, 1)

    def _build_settings_panel(self) -> QFrame:
        panel = Card(alt=True)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 11, 12, 11)
        lay.setSpacing(7)

        self.ai_check = QCheckBox("Use a local model for explanation")
        self.ai_check.setToolTip("Off by default. When off, every answer is deterministic with sources.")
        lay.addWidget(self.ai_check)

        prov_row = QHBoxLayout()
        prov_lbl = QLabel("Provider")
        prov_lbl.setObjectName("muted")
        prov_lbl.setFixedWidth(66)
        prov_row.addWidget(prov_lbl)
        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Ollama (loopback/LAN)", "ollama")
        self.provider_combo.addItem("LM Studio (OpenAI-compatible)", "lm_studio")
        self.provider_combo.addItem("llama-server (OpenAI-compatible)", "llama_server")
        self.provider_combo.addItem("vLLM (OpenAI-compatible)", "vllm")
        self.provider_combo.addItem("OpenAI-compatible (generic)", "openai_compatible")
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        prov_row.addWidget(self.provider_combo, 1)
        lay.addLayout(prov_row)

        url_row = QHBoxLayout()
        url_lbl = QLabel("Base URL")
        url_lbl.setObjectName("muted")
        url_lbl.setFixedWidth(66)
        url_row.addWidget(url_lbl)
        self.base_url_edit = QLineEdit()
        self.base_url_edit.setPlaceholderText(default_ai_base_url("ollama"))
        self.base_url_edit.setToolTip("Loopback, private LAN, Tailscale or .local endpoint. Public cloud hosts are rejected.")
        url_row.addWidget(self.base_url_edit, 1)
        lay.addLayout(url_row)

        timeout_row = QHBoxLayout()
        timeout_lbl = QLabel("Timeout")
        timeout_lbl.setObjectName("muted")
        timeout_lbl.setFixedWidth(66)
        timeout_row.addWidget(timeout_lbl)
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(5, 300)
        self.timeout_spin.setSingleStep(5)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setValue(30)
        self.timeout_spin.setToolTip("Model request timeout in seconds")
        timeout_row.addWidget(self.timeout_spin)
        timeout_row.addStretch(1)
        lay.addLayout(timeout_row)

        model_row = QHBoxLayout()
        model_lbl = QLabel("Model")
        model_lbl.setObjectName("muted")
        model_lbl.setFixedWidth(66)
        model_row.addWidget(model_lbl)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.NoInsert)
        self.model_combo.setMinimumContentsLength(14)
        self.model_combo.lineEdit().setPlaceholderText("Choose or type a local model name")
        model_row.addWidget(self.model_combo, 1)
        lay.addLayout(model_row)

        note = QLabel(
            "Allowed endpoints: loopback, private LAN (RFC1918), Tailscale (100.64.0.0/10 or *.ts.net) "
            "and mDNS (*.local). Public cloud hosts are rejected. MIST never falls back to a cloud model or downloads one."
        )
        note.setObjectName("small")
        note.setWordWrap(True)
        lay.addWidget(note)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.refresh_models_btn = QPushButton("Refresh models")
        self.refresh_models_btn.setProperty("role", "ghost")
        self.refresh_models_btn.clicked.connect(lambda: self._load_models(force=True))
        btn_row.addWidget(self.refresh_models_btn)
        self.test_btn = QPushButton("Test")
        self.test_btn.setProperty("role", "ghost")
        self.test_btn.setToolTip("Test the selected local provider and model")
        self.test_btn.clicked.connect(self._test_connection)
        btn_row.addWidget(self.test_btn)
        self.save_btn = QPushButton("Save")
        self.save_btn.setProperty("role", "primary")
        self.save_btn.clicked.connect(self._save_config)
        btn_row.addWidget(self.save_btn)
        lay.addLayout(btn_row)

        self.test_label = QLabel("")
        self.test_label.setObjectName("small")
        self.test_label.setWordWrap(True)
        lay.addWidget(self.test_label)
        return panel

    # ---- settings -----------------------------------------------------
    def _toggle_settings(self, checked: bool) -> None:
        self._settings_open = bool(checked)
        self.settings_panel.setVisible(self._settings_open)
        self._settings_btn.blockSignals(True)
        self._settings_btn.setChecked(self._settings_open)
        self._settings_btn.blockSignals(False)
        self._settings_btn.setText("Guide settings  ·  close" if self._settings_open else "Guide settings  ·  Ollama / LM Studio")
        if self._settings_open:
            self._load_saved_config()
            self._load_models(force=False)

    def _open_settings_from_bar(self) -> None:
        if not self._settings_open:
            self._toggle_settings(True)
        self._load_models(force=True)

    def _state_base_url(self) -> str:
        url = getattr(self.state, "ai_base_url", "") or ""
        if not url:
            cfg = getattr(self.state, "config", None)
            url = getattr(cfg, "ai_base_url", "") or ""
        return str(url)

    def _load_saved_config(self) -> None:
        self.ai_check.setChecked(bool(getattr(self.state, "ai_enabled", False)))
        provider = normalize_ai_provider(getattr(self.state, "ai_provider", "ollama"))
        idx = self.provider_combo.findData(provider)
        self.provider_combo.blockSignals(True)
        self.provider_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.provider_combo.blockSignals(False)
        self._last_default_base = default_ai_base_url(provider)
        self.base_url_edit.setText(self._state_base_url())
        self.base_url_edit.setPlaceholderText(self._last_default_base)
        timeout = getattr(self.state, "ai_timeout", None) or getattr(getattr(self.state, "config", None), "ai_timeout", 30.0)
        try:
            self.timeout_spin.setValue(max(5, min(300, int(float(timeout)))))
        except (TypeError, ValueError):
            self.timeout_spin.setValue(30)
        if getattr(self.state, "ai_model", ""):
            self._set_model_text(self.state.ai_model)
        self._sync_settings_enabled()

    def _set_model_text(self, text: str) -> None:
        i = self.model_combo.findText(text)
        if i >= 0:
            self.model_combo.setCurrentIndex(i)
        else:
            self.model_combo.setEditText(text)

    def _sync_settings_enabled(self) -> None:
        enabled = self.ai_check.isChecked()
        self.provider_combo.setEnabled(enabled)
        self.base_url_edit.setEnabled(enabled)
        self.timeout_spin.setEnabled(enabled)
        self.model_combo.setEnabled(enabled)
        self.refresh_models_btn.setEnabled(enabled)
        self.test_btn.setEnabled(enabled)

    def _on_provider_changed(self, _index: int) -> None:
        self._models_loaded = False
        provider = self.provider_combo.currentData() or "ollama"
        current = self.base_url_edit.text().strip()
        new_default = default_ai_base_url(provider)
        if not current or current == self._last_default_base:
            self.base_url_edit.setText(new_default)
        self._last_default_base = new_default
        self.base_url_edit.setPlaceholderText(new_default)
        self.test_label.setText("")
        if self.settings_panel.isVisible():
            self._load_models(force=True)

    def _resolved_base_url(self) -> tuple[str | None, str]:
        provider = self.provider_combo.currentData() or "ollama"
        raw = self.base_url_edit.text().strip() or default_ai_base_url(provider)
        try:
            return validate_endpoint_url(raw), ""
        except ValueError as exc:
            return None, str(exc)

    def _apply_ai_config(self, enabled: bool, provider: str, model: str, base_url: str, timeout: float | None = None) -> None:
        setter = getattr(self.state, "set_ai_config", None)
        if setter is None:
            return
        try:
            setter(bool(enabled), provider, model, base_url=base_url)
        except TypeError:
            try:
                setter(bool(enabled), provider, model)
            except Exception:  # noqa: BLE001
                return
        for attr, value in (("ai_base_url", base_url), ("ai_timeout", timeout)):
            if value is not None:
                try:
                    setattr(self.state, attr, value)
                except Exception:  # noqa: BLE001
                    pass
        cfg = getattr(self.state, "config", None)
        if cfg is not None:
            try:
                cfg.ai_enabled = bool(enabled)
                cfg.ai_provider = provider
                cfg.ai_model = model
                cfg.ai_base_url = base_url
                if timeout is not None:
                    cfg.ai_timeout = float(timeout)
                from ..config import save_config  # lazy: config.py lands in parallel
                save_config(cfg)
            except Exception:  # noqa: BLE001
                pass

    def _load_models(self, *, force: bool) -> None:
        if not self.ai_check.isChecked() or (self._models_loaded and not force):
            return
        provider = self.provider_combo.currentData() or "ollama"
        base_url, error = self._resolved_base_url()
        if base_url is None:
            self._models_loaded = True
            self.test_label.setStyleSheet(f"color: {AMBER};")
            self.test_label.setText(error)
            return
        current_text = self.model_combo.currentText().strip()
        self._models_request += 1
        request_id = self._models_request
        self.test_label.setStyleSheet(f"color: {MUTED};")
        self.test_label.setText("Checking local model list…")

        def done(*args):
            if request_id != self._models_request or not self.ai_check.isChecked():
                return
            models = args[0] if args and isinstance(args[0], list) else []
            try:
                self._models_loaded = True
                self.model_combo.blockSignals(True)
                self.model_combo.clear()
                for name in models:
                    self.model_combo.addItem(name)
                self.model_combo.setEditText(current_text or (models[0] if models else ""))
                self.model_combo.blockSignals(False)
                self.quick_model_combo.blockSignals(True)
                self.quick_model_combo.clear()
                for name in models:
                    self.quick_model_combo.addItem(name)
                self.quick_model_combo.setEditText(current_text or (models[0] if models else ""))
                self.quick_model_combo.blockSignals(False)
                if models:
                    self.test_label.setStyleSheet("color: #9fc0de;")
                    self.test_label.setText(f"{len(models)} local model(s) found. Choose one, then Save.")
                    self._set_connection(True, f"Connected · {len(models)} model(s) available")
                else:
                    msg = args[1] if len(args) > 1 else ""
                    self.test_label.setStyleSheet(f"color: {AMBER};")
                    self.test_label.setText("No model list available" + (f" ({msg})" if msg else "") + ". Start the local server or type a model name.")
                    self._set_connection(False, "No models reported" + (f" · {msg}" if msg else ""))
            except RuntimeError:
                # The pane or one of its widgets was deleted while the worker ran.
                return

        try:
            self.state.list_ai_models(provider, done, base_url=base_url)
        except TypeError:
            self.state.list_ai_models(provider, done)

    def _test_connection(self) -> None:
        if not self.ai_check.isChecked():
            return
        provider = self.provider_combo.currentData() or "ollama"
        base_url, error = self._resolved_base_url()
        if base_url is None:
            self.test_label.setStyleSheet(f"color: {AMBER};")
            self.test_label.setText(error)
            self._set_connection(False, "Invalid endpoint")
            return
        self.test_label.setStyleSheet(f"color: {MUTED};")
        self.test_label.setText("Testing local connection…")
        try:
            self.state.test_ai_connection(provider, self.model_combo.currentText().strip(), base_url=base_url)
        except TypeError:
            self.state.test_ai_connection(provider, self.model_combo.currentText().strip())

    def _set_connection(self, ok: bool | None, text: str) -> None:
        if ok is True:
            color = "#7eddb7"
        elif ok is False:
            color = AMBER
        else:
            color = MUTED
        self.connection_dot.setStyleSheet(f"color: {color}; font-size: 10px;")
        self.connection_label.setText(text)
        self.connection_label.setToolTip(text)

    def _on_test_result(self, ok: bool, message: str) -> None:
        self.test_label.setStyleSheet("color: #7eddb7;" if ok else f"color: {AMBER};")
        self.test_label.setText(message)
        self._set_connection(bool(ok), message)

    def _save_config(self) -> None:
        enabled = self.ai_check.isChecked()
        provider = self.provider_combo.currentData() or "ollama"
        model = self.model_combo.currentText().strip()
        if enabled and not model:
            self.test_label.setStyleSheet(f"color: {AMBER};")
            self.test_label.setText("Choose or type a model name before turning the local model on.")
            return
        base_url, error = self._resolved_base_url()
        if base_url is None:
            self.test_label.setStyleSheet(f"color: {AMBER};")
            self.test_label.setText(error)
            return
        timeout = float(self.timeout_spin.value())
        self._apply_ai_config(enabled, provider, model, base_url, timeout)
        self.test_label.setStyleSheet("color: #9fc0de;")
        self.test_label.setText("Saved. Answers stay deterministic when the model is off.")
        self._refresh_config_labels()

    def _on_quick_model_chosen(self, *_args) -> None:
        model = self.quick_model_combo.currentText().strip()
        if not model or model == getattr(self.state, "ai_model", ""):
            return
        provider = normalize_ai_provider(getattr(self.state, "ai_provider", "ollama"))
        base = self._state_base_url() or default_ai_base_url(provider)
        timeout = getattr(self.state, "ai_timeout", None)
        self._apply_ai_config(bool(getattr(self.state, "ai_enabled", False)), provider, model, base, timeout)
        self._refresh_config_labels()

    def _refresh_config_labels(self) -> None:
        enabled = bool(getattr(self.state, "ai_enabled", False))
        provider = normalize_ai_provider(getattr(self.state, "ai_provider", "ollama"))
        prov = PROVIDER_LABELS.get(provider, provider.upper())
        model = getattr(self.state, "ai_model", "") or ""
        short = model if len(model) <= 20 else model[:18] + "…"
        if enabled:
            self.model_pill.set_state(f"{prov} · {short or 'NO MODEL'}", "live")
            self.model_pill.setToolTip(f"Local model explanation on: {provider} / {model}")
            self._set_connection(True, f"ONLINE · {short or 'SELECT MODEL'}")
        else:
            self.model_pill.set_state("NO MODEL · DATA ANSWERS", "muted")
            self.model_pill.setToolTip("Local model is off. Every answer is calculated deterministically with sources.")
            self._set_connection(None, "OFFLINE · DETERMINISTIC DATA")
        if model and self.quick_model_combo.currentText().strip() != model:
            self.quick_model_combo.blockSignals(True)
            self.quick_model_combo.setEditText(model)
            self.quick_model_combo.blockSignals(False)

    # ---- asking -------------------------------------------------------
    def _show_model_menu(self) -> None:
        menu = QMenu(self)
        models = [self.quick_model_combo.itemText(i) for i in range(self.quick_model_combo.count())]
        models = [m for m in models if m.strip()]
        if models:
            for name in models[:12]:
                action = menu.addAction(name)
                action.triggered.connect(lambda _=False, n=name: self._choose_model_from_menu(n))
        else:
            action = menu.addAction("No local models loaded")
            action.setEnabled(False)
        menu.addSeparator()
        settings_action = menu.addAction("Model settings…")
        settings_action.triggered.connect(self._open_settings_from_bar)
        self._model_menu = menu
        try:
            menu.popup(self.model_btn.mapToGlobal(QPoint(0, self.model_btn.height())))
        except RuntimeError:
            pass

    def _choose_model_from_menu(self, name: str) -> None:
        if not name:
            return
        self.quick_model_combo.setEditText(name)
        self._on_quick_model_chosen()
        self._refresh_config_labels()

    def _on_send_clicked(self) -> None:
        if self._busy:
            self._on_cancel_clicked()
            return
        self._submit_current()

    def _submit_current(self) -> None:
        text = self.input_edit.text().strip()
        if not text:
            return
        self.input_edit.clear()
        self.submit_question(text)

    def submit_question(self, question: str) -> None:
        question = (question or "").strip()
        if not question or self._busy:
            return
        self._cancel_requested = False
        self._stream_closed = False
        self._stream_note = ""
        self._add_question(question)
        self.empty.setVisible(False)
        self.busy_label.setText("Calculating from validated data…" if not self.state.ai_enabled else "Asking the local model; validating every number…")
        cancel_label = getattr(self, "cancel_btn", None)
        if cancel_label is not None:
            cancel_label.setText("Stop")
        self.state.ask(question)

    def _on_cancel_clicked(self) -> None:
        self._cancel_requested = True
        self._stream_closed = True
        self._clear_stream_card()
        self._stream_note = "Stopped — deterministic data remains available."
        self.busy_label.setText("Stopped — showing deterministic answer/sources…")
        self.send_btn.setText("Send")
        role(self.send_btn, "primary")
        cancel = getattr(self.state, "cancel_ai", None)
        if callable(cancel):
            cancel()

    def _add_question(self, question: str) -> None:
        wrapper = QFrame()
        wrapper.setStyleSheet("background: transparent; border: none;")
        outer = QHBoxLayout(wrapper)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addStretch(1)
        bubble = QFrame()
        bubble.setObjectName("userBubble")
        bubble.setStyleSheet(
            f"QFrame#userBubble {{ background: #14263b; border: 1px solid {BORDER_HAIRLINE}; "
            "border-radius: 12px; }"
        )
        lay = QHBoxLayout(bubble)
        lay.setContentsMargins(12, 8, 12, 8)
        lbl = QLabel(question)
        lbl.setWordWrap(True)
        lbl.setTextFormat(Qt.PlainText)
        lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {TEXT_PRIMARY};")
        lay.addWidget(lbl)
        outer.addWidget(bubble)
        self._insert_content(wrapper)

    def _insert_content(self, widget: QWidget) -> None:
        # Insert before the trailing stretch.
        count = self.content_layout.count()
        self.content_layout.insertWidget(max(0, count - 1), widget)
        self._conversation_widgets.append(widget)
        QTimer.singleShot(40, self._scroll_bottom)

    def clear_conversation(self) -> None:
        """Clear shown exchanges. Used when the selected place changes."""
        for widget in list(self._conversation_widgets):
            widget.setParent(None)
            widget.deleteLater()
        self._conversation_widgets.clear()
        self._answer_cards.clear()
        self._dot_timer.stop()
        self._stream_card = None
        self._stream_label = None
        self._stream_dots_label = None
        self._stream_text = ""
        self._stream_note = ""
        self._stream_closed = self._busy
        self.empty.setVisible(True)

    def _scroll_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.busy_row.setVisible(busy)
        self.send_btn.setEnabled(True)
        if not busy:
            self._cancel_requested = False
            self.send_btn.setText("Send")
            role(self.send_btn, "primary")
            self.send_btn.setToolTip("Send the question to the AI Weather Desk")
            self._dot_timer.stop()
        if busy:
            self._cancel_requested = False
            self._stream_closed = False
            self._stream_note = ""
            self._clear_stream_card()
            self.empty.setVisible(False)
            self.cancel_btn.setText("Stop")
            self.send_btn.setText("Stop")
            role(self.send_btn, "danger")
            self.send_btn.setToolTip("Stop the local model request")

    def _on_answer(self, answer) -> None:
        self._clear_stream_card()
        self._stream_closed = True
        self._on_busy(False)
        card = AnswerCard(answer, self.state)
        self._answer_cards.append(card)
        self._insert_content(card)
        # Keep only the last ten exchanges visible.
        while len(self._answer_cards) > 10:
            old = self._answer_cards.pop(0)
            old.setParent(None)
            old.deleteLater()

    # ---- streaming ----------------------------------------------------
    def _on_stream_signal(self, chunk) -> None:
        self.append_stream_chunk(chunk)

    def _ensure_stream_card(self) -> None:
        if self._stream_card is not None:
            return
        card = QFrame()
        card.setObjectName("cardGlass")
        card.setStyleSheet(
            f"QFrame#cardGlass {{ background: #101a28; border: 1px solid {BORDER_HAIRLINE}; "
            f"border-left: 2px solid {ACCENT}; border-radius: 10px; }}"
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(13, 11, 13, 12)
        lay.setSpacing(6)
        cap_row = QHBoxLayout()
        cap_row.setContentsMargins(0, 0, 0, 0)
        cap_row.setSpacing(6)
        cap = QLabel("MIST AI DESK · STREAMING")
        cap.setObjectName("sectionTitle")
        cap_row.addWidget(cap)
        cap_row.addStretch(1)
        self._stream_dots_label = QLabel("●")
        self._stream_dots_label.setStyleSheet(f"color: {ACCENT}; font-size: 10px;")
        cap_row.addWidget(self._stream_dots_label)
        lay.addLayout(cap_row)
        self._dots_step = 0
        self._dot_timer.start()
        self._stream_label = QLabel()
        self._stream_label.setWordWrap(True)
        self._stream_label.setTextFormat(Qt.RichText)
        self._stream_label.setOpenExternalLinks(False)
        self._stream_label.linkActivated.connect(_open_safe_link)
        self._stream_label.setStyleSheet("font-size: 12px; color: #dbe6f1;")
        self._stream_label.setMinimumWidth(0)
        self._stream_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(self._stream_label)
        self._stream_card = card
        self._stream_text = ""
        self._insert_content(card)

    def _animate_stream_dots(self) -> None:
        if self._stream_dots_label is None:
            self._dot_timer.stop()
            return
        self._dots_step = (self._dots_step + 1) % 3
        try:
            self._stream_dots_label.setText("●" * (self._dots_step + 1))
        except RuntimeError:
            self._dot_timer.stop()

    def _clear_stream_card(self) -> None:
        self._dot_timer.stop()
        if self._stream_card is not None:
            try:
                self._conversation_widgets.remove(self._stream_card)
            except ValueError:
                pass
            self._stream_card.setParent(None)
            self._stream_card.deleteLater()
        self._stream_card = None
        self._stream_label = None
        self._stream_dots_label = None
        self._stream_text = ""

    def append_stream_chunk(self, chunk) -> None:
        """Apply one AIStreamChunk on the UI thread (also used by tests)."""
        if isinstance(chunk, str):
            chunk = AIStreamChunk(kind="token", text=chunk)
        kind = getattr(chunk, "kind", "token") or "token"
        text = getattr(chunk, "text", "") or ""
        error = getattr(chunk, "error", "") or ""
        if kind == "token":
            if not text or self._stream_closed:
                return
            self.empty.setVisible(False)
            self._ensure_stream_card()
            self._stream_text += text
            if self._stream_label is not None:
                self._stream_label.setText(render_markdown(self._stream_text))
            if not self._busy:
                self.busy_label.setText("Streaming model answer; validating every number…")
            QTimer.singleShot(20, self._scroll_bottom)
        elif kind in {"reset", "error"}:
            self._clear_stream_card()
            if self._stream_closed:
                return
            self._stream_closed = True
            self._stream_note = error or text or "Model answer not used; showing deterministic answer with sources."
            self.busy_label.setText("Stopped — showing deterministic answer/sources…" if self._cancel_requested
                                    else "Model answer not used; showing deterministic answer with sources…")
            note = QLabel(self._stream_note)
            note.setWordWrap(True)
            note.setTextFormat(Qt.PlainText)
            note.setObjectName("small")
            note.setStyleSheet(f"color: {AMBER};")
            self._insert_content(note)
        elif kind == "done":
            # The final validated AnswerCard arrives through aiAnswer; keep the
            # streamed preview until that card replaces it.
            pass

    def _on_error(self, message: str) -> None:
        self._clear_stream_card()
        self._stream_closed = True
        self._on_busy(False)
        frame = QFrame()
        frame.setObjectName("cardAlt")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(12, 10, 12, 10)
        title = QLabel("Weather Desk could not answer")
        title.setStyleSheet("font-weight: 700; color: #ffb3b3;")
        lay.addWidget(title)
        body = QLabel(message)
        body.setWordWrap(True)
        body.setObjectName("muted")
        lay.addWidget(body)
        self._insert_content(frame)
