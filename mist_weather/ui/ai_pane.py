"""Collapsible AI Weather Desk pane. The guide explains; the data answers."""
from __future__ import annotations

from PySide6.QtCore import QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import AMBER, MUTED, PANEL_ALT, RED, role, tone
from .widgets import Card, HLine, Pill

QUICK_QUESTIONS = [
    ("Driest two-hour window", "What's the driest two-hour window this afternoon?"),
    ("Why is there a gap?", "Why is there a gap here?"),
    ("Official alerts", "Are there any official warnings for this location?"),
]

KIND_TITLES = {
    "dry_window": "DRY WINDOW",
    "gap": "RADAR GAP",
    "alerts": "OFFICIAL ALERTS · MODEL BYPASSED",
    "general": "WEATHER SUMMARY",
}


class AnswerCard(QFrame):
    def __init__(self, answer, state, parent=None):
        super().__init__(parent)
        self.setObjectName("cardAlt")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMinimumWidth(0)
        self.answer = answer
        self.state = state
        lay = QVBoxLayout(self)
        lay.setContentsMargins(13, 12, 13, 12)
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
        head.setStyleSheet(f"font-size: 15px; font-weight: 750; color: {AMBER if answer.kind != 'alerts' else '#ffd0d0'};")
        head.setMinimumWidth(0)
        head.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay.addWidget(head)

        body = QLabel(answer.text)
        body.setWordWrap(True)
        body.setTextFormat(Qt.PlainText)
        body.setStyleSheet("font-size: 12px; color: #dbe6f1; line-height: 150%;")
        body.setTextInteractionFlags(Qt.TextSelectableByMouse)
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
                QDesktopServices.openUrl(QUrl(citation.url))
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
        self.setMinimumWidth(330)
        self.setMaximumWidth(410)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self._settings_open = False
        self._models_loaded = False
        self._answer_cards: list[AnswerCard] = []
        self._conversation_widgets: list[QWidget] = []
        self._build()
        state.aiBusy.connect(self._on_busy)
        state.aiAnswer.connect(self._on_answer)
        state.aiError.connect(self._on_error)
        state.aiTestResult.connect(self._on_test_result)
        state.aiConfigChanged.connect(self._refresh_config_labels)
        self._refresh_config_labels()

    # ---- UI construction ---------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 12)
        root.setSpacing(9)

        head = QHBoxLayout()
        head.setSpacing(8)
        mark = QLabel("✦")
        mark.setStyleSheet(f"color: {AMBER}; font-size: 18px;")
        head.addWidget(mark)
        title = QLabel("AI Weather Desk")
        title.setStyleSheet("font-size: 16px; font-weight: 750; color: #f3f7fb;")
        head.addWidget(title)
        head.addStretch(1)
        self.model_pill = Pill("NO MODEL", "muted")
        head.addWidget(self.model_pill)
        hide_btn = QPushButton("Hide")
        hide_btn.setProperty("role", "ghost")
        hide_btn.setFixedHeight(26)
        hide_btn.setToolTip("Collapse the AI Weather Desk (A)")
        hide_btn.clicked.connect(self.collapseRequested.emit)
        head.addWidget(hide_btn)
        root.addLayout(head)

        sub = QLabel("The guide explains; the data answers. Local and opt-in.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        root.addWidget(sub)

        settings_btn = QPushButton("Guide settings  ·  Ollama / LM Studio")
        settings_btn.setProperty("role", "ghost")
        settings_btn.setCheckable(True)
        settings_btn.setToolTip("Choose an optional local model. Deterministic answers work without one.")
        settings_btn.clicked.connect(self._toggle_settings)
        root.addWidget(settings_btn)
        self._settings_btn = settings_btn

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
        self.cancel_btn.setToolTip("Cancel the local model request. Deterministic data stays available.")
        self.cancel_btn.clicked.connect(self.state.cancel_ai)
        busy_lay.addWidget(self.cancel_btn)
        self.busy_row.setVisible(False)
        root.addWidget(self.busy_row)

        # Input row
        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("Ask about this forecast or the storm…")
        self.input_edit.setAccessibleName("Question for the MIST Weather Desk")
        self.input_edit.returnPressed.connect(self._submit_current)
        input_row.addWidget(self.input_edit, 1)
        self.send_btn = QPushButton("Ask")
        self.send_btn.setProperty("role", "primary")
        self.send_btn.setAccessibleName("Send question")
        self.send_btn.clicked.connect(self._submit_current)
        input_row.addWidget(self.send_btn)
        root.addLayout(input_row)

        foot = QLabel(
            "Read-only: no shell, browsing, private files or alert changes. "
            "MIST supplements official warning channels; it does not replace them."
        )
        foot.setObjectName("small")
        foot.setWordWrap(True)
        root.addWidget(foot)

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
        self.provider_combo.addItem("Ollama (local)", "ollama")
        self.provider_combo.addItem("LM Studio (local)", "lm_studio")
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        prov_row.addWidget(self.provider_combo, 1)
        lay.addLayout(prov_row)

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

        note = QLabel("Only literal loopback addresses are allowed. MIST never falls back to a cloud model or downloads one.")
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
        self._settings_btn.setText("Guide settings  ·  close" if self._settings_open else "Guide settings  ·  Ollama / LM Studio")
        if self._settings_open:
            self._load_saved_config()
            self._load_models(force=False)

    def _load_saved_config(self) -> None:
        self.ai_check.setChecked(self.state.ai_enabled)
        idx = self.provider_combo.findData(self.state.ai_provider)
        self.provider_combo.setCurrentIndex(idx if idx >= 0 else 0)
        if self.state.ai_model:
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
        self.model_combo.setEnabled(enabled)
        self.refresh_models_btn.setEnabled(enabled)
        self.test_btn.setEnabled(enabled)

    def _on_provider_changed(self, _index: int) -> None:
        self._models_loaded = False
        self.test_label.setText("")
        if self.settings_panel.isVisible():
            self._load_models(force=True)

    def _load_models(self, *, force: bool) -> None:
        if not self.ai_check.isChecked() or (self._models_loaded and not force):
            return
        provider = self.provider_combo.currentData() or "ollama"
        current_text = self.model_combo.currentText().strip()
        self.test_label.setStyleSheet(f"color: {MUTED};")
        self.test_label.setText("Checking local model list…")

        def done(*args):
            models = args[0] if args and isinstance(args[0], list) else []
            self._models_loaded = True
            self.model_combo.blockSignals(True)
            self.model_combo.clear()
            for name in models:
                self.model_combo.addItem(name)
            self.model_combo.setEditText(current_text or (models[0] if models else ""))
            self.model_combo.blockSignals(False)
            if models:
                self.test_label.setStyleSheet("color: #9fc0de;")
                self.test_label.setText(f"{len(models)} local model(s) found. Choose one, then Save.")
            else:
                msg = args[1] if len(args) > 1 else ""
                self.test_label.setStyleSheet(f"color: {AMBER};")
                self.test_label.setText("No model list available" + (f" ({msg})" if msg else "") + ". Start the local server or type a model name.")

        self.state.list_ai_models(provider, done)

    def _test_connection(self) -> None:
        if not self.ai_check.isChecked():
            return
        provider = self.provider_combo.currentData() or "ollama"
        self.test_label.setStyleSheet(f"color: {MUTED};")
        self.test_label.setText("Testing local connection…")
        self.state.test_ai_connection(provider, self.model_combo.currentText().strip())

    def _on_test_result(self, ok: bool, message: str) -> None:
        self.test_label.setStyleSheet("color: #7eddb7;" if ok else f"color: {AMBER};")
        self.test_label.setText(message)

    def _save_config(self) -> None:
        enabled = self.ai_check.isChecked()
        provider = self.provider_combo.currentData() or "ollama"
        model = self.model_combo.currentText().strip()
        if enabled and not model:
            self.test_label.setStyleSheet(f"color: {AMBER};")
            self.test_label.setText("Choose or type a model name before turning the local model on.")
            return
        self.state.set_ai_config(enabled, provider, model)
        self.test_label.setStyleSheet("color: #9fc0de;")
        self.test_label.setText("Saved. Answers stay deterministic when the model is off.")
        self._refresh_config_labels()

    def _refresh_config_labels(self) -> None:
        if self.state.ai_enabled:
            prov = "OLLAMA" if self.state.ai_provider == "ollama" else "LM STUDIO"
            model = self.state.ai_model
            short = model if len(model) <= 20 else model[:18] + "…"
            self.model_pill.set_state(f"{prov} · {short}", "live")
            self.model_pill.setToolTip(f"Local model explanation on: {self.state.ai_provider} / {model}")
        else:
            self.model_pill.set_state("NO MODEL · DATA ANSWERS", "muted")
            self.model_pill.setToolTip("Local model is off. Every answer is calculated deterministically with sources.")

    # ---- asking -------------------------------------------------------
    def _submit_current(self) -> None:
        text = self.input_edit.text().strip()
        if not text:
            return
        self.input_edit.clear()
        self.submit_question(text)

    def submit_question(self, question: str) -> None:
        question = (question or "").strip()
        if not question or self.busy_row.isVisible():
            return
        self._add_question(question)
        self.empty.setVisible(False)
        self.busy_label.setText("Calculating from validated data…" if not self.state.ai_enabled else "Asking the local model; validating every number…")
        self.state.ask(question)

    def _add_question(self, question: str) -> None:
        bubble = QFrame()
        bubble.setObjectName("card")
        bubble.setStyleSheet("QFrame#card { background: #122235; border: 1px solid #243a53; border-radius: 12px; }")
        lay = QHBoxLayout(bubble)
        lay.setContentsMargins(12, 9, 12, 9)
        lbl = QLabel(question)
        lbl.setWordWrap(True)
        lbl.setTextFormat(Qt.PlainText)
        lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #eaf2fa;")
        lay.addWidget(lbl)
        self._insert_content(bubble)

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
        self.empty.setVisible(True)

    def _scroll_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_busy(self, busy: bool) -> None:
        self.busy_row.setVisible(busy)
        self.send_btn.setEnabled(not busy)
        if busy:
            self.empty.setVisible(False)

    def _on_answer(self, answer) -> None:
        card = AnswerCard(answer, self.state)
        self._answer_cards.append(card)
        self._insert_content(card)
        # Keep only the last ten exchanges visible.
        while len(self._answer_cards) > 10:
            old = self._answer_cards.pop(0)
            old.setParent(None)
            old.deleteLater()

    def _on_error(self, message: str) -> None:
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
