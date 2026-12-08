"""
Live Playground: send one query through RouteCache and see how it was handled.

This is the only page that WRITES. Sending a request is a real request: it is logged, shows up in every analytics page,
can cost money (a model call) and can add an answer to the cache. So nothing here is sent automatically: not on opening
the page, not on the auto-refresh, not on a settings change. Only the Send button (or Ctrl+Enter) sends, once per press,
and the button is disabled while a request is in flight so a double click cannot send twice.

Data:
  POST /v1/chat/completions   the request itself; the reply carries the `x_routecache` block (zone, similarity, verifier,
                              route, cost, per-stage latency) that this page shows.

Conversation: the backend cache looks only at the last user message, so by default every send is a single turn
(Settings > "Playground single turn"). With that switched off, earlier turns are sent along as context, and "New
conversation" starts over.

The functions that check input, build the request and turn a reply into display data never touch a widget and are tested alone.
"""
from __future__ import annotations

import logging
import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QTextEdit, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSplitter,
                               QVBoxLayout, QWidget)

from frontend import theme
from frontend.api_client import ApiError, BackendTimeout, BackendUnreachable, ChatResult
from frontend.common import conflict_sentence, facts_html, zone_line
from frontend.formatting import NA, fmt_local, fmt_ms, fmt_money
from frontend.pages.base import Page, PageContext
from frontend.widgets import TableCard, scroll_page

log = logging.getLogger("routecache.dashboard.playground_page")

MAX_CONTENT_CHARS = 20_000                                   # the backend's per-message limit
MAX_MESSAGES = 100                                           # ... and its limit on messages per request
CHAT_TIMEOUT_S = 90                                          # the client's chat timeout (api_client.RouteCacheClient.chat_timeout)
CACHE_MODES = ((False, "Use the cache normally"), (True, "Bypass the cache"))
MODEL_MODES = ((None, "Let the router choose"), ("small", "Force the small model"), ("large", "Force the large model"))
CACHE_LABELS = {"hit": "Cache hit, served directly", "verified_hit": "Cache hit, verified first", "miss": "Cache miss",
                "unavailable": "Cache unavailable", "disabled": "Cache disabled"}
DECISION_LABELS = {"serve": "Serve from cache", "serve_after_verify": "Serve after the verifier approved",
                   "route_small": "Send to the small model", "route_large": "Send to the large model"}
WARNING = ("Sending is a real request: it is logged, appears in the analytics, may cost money and may add an answer to the cache.")
SESSION_HEADERS = ["Time", "Query", "Result", "Zone", "Similarity", "Route", "Cost", "Latency"]


# ── building the request ─────────────────────────────────────────────
def validate_input(query: str, system: str, temperature: float) -> str | None:
    """A plain-English problem with the input, or None when it can be sent. Mirrors the limits the client and backend enforce."""
    if not (query or "").strip():
        return "Enter a question first."
    if len(query) > MAX_CONTENT_CHARS:
        return f"The question is too long ({len(query):,} characters; the limit is {MAX_CONTENT_CHARS:,})."
    if len(system or "") > MAX_CONTENT_CHARS:
        return f"The system message is too long ({len(system):,} characters; the limit is {MAX_CONTENT_CHARS:,})."
    if not 0.0 <= temperature <= 2.0:
        return "Temperature must be between 0 and 2."
    return None


def build_messages(history: list[dict], query: str, single_turn: bool) -> list[dict]:
    """
    The messages to send. Single turn: just the question. Otherwise the earlier turns plus the question, with the oldest
    turns dropped (in pairs, so the list still starts with a user message) if the backend's limit would be exceeded.
    """
    if single_turn:
        return [{"role": "user", "content": query}]
    keep = list(history)
    while len(keep) > MAX_MESSAGES - 2:                      # room for the new question and an optional system message
        keep = keep[2:]
    return [*keep, {"role": "user", "content": query}]


def remember(history: list[dict], query: str, answer: str) -> list[dict]:
    """The conversation after a successful turn (a new list; the old one is not changed)."""
    return [*history, {"role": "user", "content": query}, {"role": "assistant", "content": answer}]


def error_text(exc: BaseException) -> str:
    """What to tell the person when a send fails. A timeout says the request may still have been processed."""
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, BackendUnreachable):
        return "Cannot reach the backend."
    if isinstance(exc, BackendTimeout):
        return (f"No reply within {CHAT_TIMEOUT_S} seconds. The backend may still have processed the request, so look for it in the "
                "Request Explorer before sending it again.")
    if isinstance(exc, ApiError):
        return exc.user_message()
    return f"Unexpected error: {type(exc).__name__}: {exc}"


# ── showing the reply ────────────────────────────────────────────────
def outcome_line(res: ChatResult, sent: dict) -> str:
    """One sentence on what happened to the request, from the reply's own routing block. It does not judge the answer."""
    route = {"small-model": "small model", "large-model": "large model"}.get(res.route, "model")
    if sent.get("force"):
        return f"You forced the {sent['force']} model, which skips the cache and the router, so the {route} answered."
    lead = "You asked to bypass the cache. " if sent.get("bypass") else ""
    if res.decision == "serve_after_verify":
        return lead + "Served from the cache after the verifier approved the stored answer."
    if res.decision == "serve":
        extra = ", although the similarity fell in the verify zone" if res.zone == "VERIFY" else ""
        return lead + f"Served directly from the cache without running the verifier{extra}."
    if (res.meta or {}).get("candidate_conflict"):
        return lead + conflict_sentence(res.meta["candidate_conflict"], res.similarity)
    if str(res.verifier_verdict or "").upper() == "UNSAFE":
        return lead + f"The verifier rejected the cached candidate, so the {route} answered."
    if res.zone == "MISS" or res.similarity is None:
        return lead + f"No close enough cache entry, so the {route} answered."
    return lead + f"The {route} answered."


def result_view(res: ChatResult, sent: dict | None = None) -> dict:
    """A reply as plain sections for the result card. A value the reply did not carry is a dash, never 0."""
    sent = sent or {}
    m, lat = res.meta or {}, (res.meta or {}).get("latency_ms") or {}
    prov = m.get("entry_provenance") or {}
    ver = res.verifier_verdict
    word = {"SAFE": "Approved", "UNSAFE": "Rejected"}.get(str(ver).upper(), str(ver))
    verifier = NA if ver is None else word + ("" if res.verifier_score is None else f" · {res.verifier_score:.2f}")
    has_cost = "cost_usd" in m
    facts = [("Request ID", res.request_id or NA), ("Result", CACHE_LABELS.get(res.cache_status, res.cache_status)),
             ("Decision", DECISION_LABELS.get(res.decision, res.decision or NA)), ("Route", {"small-model": "Small model", "large-model": "Large model", "cache": "Cache"}.get(res.route, res.route or NA)),
             ("Cache zone", zone_line(res.zone, res.thresholds)), ("Similarity", NA if res.similarity is None else f"{res.similarity:.4f}"), ("Verifier", verifier),
             ("Router score", NA if res.router_score is None else f"{res.router_score:.3f}"), ("Risk flags", ", ".join(res.risk_flags) if res.risk_flags else "none"),
             ("Cost", fmt_money(res.cost_usd) if has_cost else NA), ("Baseline cost", fmt_money(res.baseline_cost_usd) if "baseline_cost_usd" in m else NA),
             ("Saved", fmt_money(res.saved_usd) if has_cost and "baseline_cost_usd" in m else NA)]
    if m.get("candidate_conflict"):
        facts.append(("Cache candidate", "Not reused: " + str(m["candidate_conflict"]).replace("_", " ")))
    if prov:
        facts.append(("Answer stored", f"{prov.get('tier') or NA} model, {fmt_local(prov.get('created_at'))}"))
    rows = [("Embedding", lat.get("embed")), ("Cache lookup (embedding + search)", lat.get("lookup")), ("Risk checks", lat.get("risk")), ("Verifier", lat.get("verify")),
            ("Router", lat.get("route")), ("Model call", lat.get("model")), ("Total, measured by the backend", lat.get("total")),
            ("Round trip seen here (includes network)", res.client_latency_ms)]
    return {"answer": res.answer, "outcome": outcome_line(res, sent), "facts": facts, "latency": [(k, fmt_ms(v)) for k, v in rows],
            "finish": res.finish_reason}


def session_row(query: str, res: ChatResult, when: str) -> list[str]:
    """One line of the 'sent this session' table."""
    q = " ".join((query or "").split())
    return [when, q if len(q) <= 60 else q[:59].rstrip() + "…", CACHE_LABELS.get(res.cache_status, res.cache_status), res.zone or NA,
            NA if res.similarity is None else f"{res.similarity:.3f}", {"small-model": "Small", "large-model": "Large", "cache": "Cache"}.get(res.route, res.route or NA),
            fmt_money(res.cost_usd) if "cost_usd" in (res.meta or {}) else NA, fmt_ms(res.client_latency_ms)]


def session_note(sent: list[dict]) -> str:
    """'3 requests sent from this window · cost $0.0001 · saved $0.0002'."""
    if not sent:
        return ""
    cost, saved = sum(s["cost"] for s in sent), sum(s["saved"] for s in sent)
    return f"{len(sent):,} request{'' if len(sent) == 1 else 's'} sent from this window  ·  cost {fmt_money(cost)}  ·  saved {fmt_money(saved)}"


# ── page ─────────────────────────────────────────────────────────────
class PlaygroundPage(Page):
    key = "playground"
    title = "Live Playground"

    def __init__(self, ctx: PageContext):
        super().__init__(ctx)
        self.history: list[dict] = []                        # earlier turns, used only when single-turn mode is off
        self.sent: list[dict] = []                           # one record per request sent from this window
        self._sending = False

        # ── input ───────────────────────────────────────────────────
        self.query = QPlainTextEdit()
        self.query.setPlaceholderText("Type a question to send through RouteCache…   (Ctrl+Enter sends)")
        self.query.setMinimumHeight(110)
        self.query.textChanged.connect(self._update_counter)
        self.counter = QLabel(f"0 / {MAX_CONTENT_CHARS:,}")
        self.counter.setProperty("role", "faint")
        self.system = QPlainTextEdit()
        self.system.setPlaceholderText("System message (optional)")
        self.system.setFixedHeight(60)
        self.cache_box, self.model_box = QComboBox(), QComboBox()
        for box, modes in ((self.cache_box, CACHE_MODES), (self.model_box, MODEL_MODES)):
            for _value, label in modes:
                box.addItem(label)
        self.temp = QDoubleSpinBox()
        self.temp.setRange(0.0, 2.0)
        self.temp.setDecimals(1)
        self.temp.setSingleStep(0.1)
        self.temp.setToolTip("Temperature: 0 gives the most repeatable answers")
        self.send_btn = QPushButton("Send request")
        self.send_btn.setProperty("primary", True)
        self.send_btn.clicked.connect(self._send)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self._clear)
        self.new_btn = QPushButton("New conversation")
        self.new_btn.clicked.connect(self._new_conversation)
        self.warning = QLabel(WARNING)
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(f"color: {theme.PALETTE['warn']};")
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.convo = QLabel("")
        self.convo.setWordWrap(True)
        self.convo.setProperty("role", "faint")
        for combo_shortcut in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(combo_shortcut), self, activated=self._send)

        box = QFrame()
        box.setProperty("card", True)
        col = QVBoxLayout(box)
        col.setContentsMargins(14, 12, 14, 12)
        col.setSpacing(8)
        col.addWidget(self._heading("Question"))
        col.addWidget(self.query)
        col.addWidget(self.counter, 0, Qt.AlignRight)
        col.addWidget(self._heading("System message"))
        col.addWidget(self.system)
        opts = QHBoxLayout()
        for w in (self.cache_box, self.model_box, QLabel("Temperature"), self.temp):
            opts.addWidget(w, 1 if isinstance(w, QComboBox) else 0)
        col.addLayout(opts)
        buttons = QHBoxLayout()
        for w in (self.send_btn, self.clear_btn, self.new_btn):
            buttons.addWidget(w)
        buttons.addStretch(1)
        col.addLayout(buttons)
        for w in (self.warning, self.status, self.convo):
            col.addWidget(w)
        col.addStretch(1)

        # ── result ──────────────────────────────────────────────────
        self.r_title = QLabel("No request sent yet.")
        self.r_title.setProperty("role", "h2")
        self.r_title.setWordWrap(True)
        self.r_outcome = QLabel("")
        self.r_outcome.setWordWrap(True)
        self.answer = QTextEdit()          # shows the model's markdown (bold, lists, code) instead of raw asterisks
        self.answer.setReadOnly(True)
        self.answer.setMinimumHeight(150)
        self.r_facts, self.r_latency = QLabel(""), QLabel("")
        for lab in (self.r_facts, self.r_latency):
            lab.setTextFormat(Qt.RichText)
            lab.setWordWrap(True)              # lets the result pane shrink instead of growing a horizontal scroll bar
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.r_parts = [self.r_outcome, self._heading("Answer"), self.answer, self._heading("How it was handled"), self.r_facts,
                        self._heading("Time"), self.r_latency]
        inner = QWidget()
        rcol = QVBoxLayout(inner)
        rcol.setContentsMargins(14, 12, 14, 12)
        rcol.setSpacing(6)
        rcol.addWidget(self.r_title)
        for w in self.r_parts:
            rcol.addWidget(w)
        rcol.addStretch(1)
        right = QFrame()
        right.setProperty("card", True)
        rwrap = QVBoxLayout(right)
        rwrap.setContentsMargins(0, 0, 0, 0)
        rwrap.addWidget(scroll_page(inner))
        self._show_result(None)

        self.session_card = TableCard("Sent from this window", "Requests sent from the Playground since the app opened", SESSION_HEADERS,
                                      right_aligned=(4, 6, 7), min_height=200)
        self.session_card.show_empty("Nothing sent yet.")
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(box)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes([9, 11])            # the result needs more room than the form
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(split, 3)
        self.body_layout.addWidget(self.session_card, 2)
        self._apply_mode()

    @staticmethod
    def _heading(text: str) -> QLabel:
        lab = QLabel(text.upper())
        lab.setProperty("role", "faint")
        return lab

    # ── this page never loads or refreshes by itself ────────────────
    def fetch(self, client, settings):
        return None

    def refresh(self, force: bool = False) -> None:
        """The auto-refresh calls this every few seconds; here it must do nothing, because the only thing this page can do is send."""

    def on_activated(self) -> None:
        self._apply_mode()

    def on_settings_changed(self) -> None:
        self._apply_mode()

    # ── input handling ──────────────────────────────────────────────
    @property
    def single_turn(self) -> bool:
        return bool(self.ctx.settings.playground_single_turn)

    def _update_counter(self) -> None:
        n = len(self.query.toPlainText())
        self.counter.setText(f"{n:,} / {MAX_CONTENT_CHARS:,}")
        self.counter.setStyleSheet(f"color: {theme.PALETTE['bad']};" if n > MAX_CONTENT_CHARS else "")

    def _apply_mode(self) -> None:
        """Single-turn or conversation, from Settings. Only the labels change; nothing is sent."""
        self.new_btn.setVisible(not self.single_turn)
        if self.single_turn:
            self.convo.setText("Each request is sent on its own: the cache looks only at the last message anyway.")
        else:
            n = len(self.history)
            self.convo.setText(f"Conversation: {n} earlier message{'' if n == 1 else 's'} will be sent with the next request. "
                               "The cache still looks only at your latest message.")

    def _set_status(self, text: str, bad: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"color: {theme.PALETTE['bad']};" if bad else "")

    def _clear(self) -> None:
        self.query.clear()
        self._set_status("")

    def _new_conversation(self) -> None:
        self.history = []
        self._apply_mode()

    # ── sending ─────────────────────────────────────────────────────
    def _send(self) -> None:
        """The only place a request is sent: once per press, and never while one is already in flight."""
        if self._sending:
            return
        query, system, temperature = self.query.toPlainText().strip(), self.system.toPlainText().strip(), self.temp.value()
        problem = validate_input(query, system, temperature)
        if problem:
            self._set_status(problem, bad=True)
            return
        bypass = CACHE_MODES[self.cache_box.currentIndex()][0]
        force = MODEL_MODES[self.model_box.currentIndex()][0]
        messages = build_messages(self.history, query, self.single_turn)
        sent = {"query": query, "bypass": bypass, "force": force}
        self._sending = True
        self.send_btn.setEnabled(False)
        self._set_status("Sending… a model call can take several seconds.")
        client = self.ctx.client
        self.ctx.runner.run(lambda: client.chat(messages=messages, system=system or None, temperature=temperature, bypass_cache=bypass,
                                                force_model=force),
                            lambda res: self._on_result(res, sent), self._on_error, key="playground:send")

    def _on_result(self, res: ChatResult, sent: dict, when: str | None = None) -> None:
        self._sending = False
        self.send_btn.setEnabled(True)
        self._set_status("")
        has_cost = "cost_usd" in (res.meta or {})
        self.sent.append({"row": session_row(sent["query"], res, when or time.strftime("%H:%M:%S")),
                          "cost": res.cost_usd if has_cost else 0.0, "saved": res.saved_usd if has_cost else 0.0})
        if not self.single_turn:
            self.history = remember(self.history, sent["query"], res.answer)
            self._apply_mode()
        for step in (lambda: self._show_result(result_view(res, sent)), self._draw_session):
            try:
                step()
            except Exception as e:                           # a display bug must not hide the fact that the request was sent
                log.exception("playground display failed")
                self._set_status(f"The request was sent, but part of the result could not be displayed ({type(e).__name__}: {e}).", bad=True)

    def _on_error(self, exc: BaseException, tb: str) -> None:
        self._sending = False
        self.send_btn.setEnabled(True)
        if not isinstance(exc, (ValueError, ApiError)):
            log.error("playground send failed:\n%s", tb)
        self._set_status(error_text(exc), bad=True)

    # ── drawing ─────────────────────────────────────────────────────
    def _show_result(self, v: dict | None) -> None:
        """Fill the result card from result_view() output; None shows the empty hint."""
        self.r_title.setText("No request sent yet." if v is None else "Result")
        for w in self.r_parts:
            w.setVisible(v is not None)
        if v is not None:
            self.r_outcome.setText(v["outcome"])
            self._set_answer(v["answer"])
            self.r_facts.setText(facts_html(v["facts"]))
            self.r_latency.setText(facts_html(v["latency"]))

    def _set_answer(self, text: str) -> None:
        try:
            self.answer.setMarkdown(text)
        except Exception:                      # never lose the answer because rendering failed
            self.answer.setPlainText(text)

    def _draw_session(self) -> None:
        self.session_card.set_note(session_note(self.sent))
        self.session_card.set_rows([s["row"] for s in reversed(self.sent)])     # newest first