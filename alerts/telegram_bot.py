"""Inbound Telegram: the "Taking it" / "Skip" buttons and the /status /last /today /pause /resume commands.

THIS MODULE CAN NOT PLACE, CHANGE OR CANCEL AN ORDER, by construction and by test:
  * It imports only the Telegram client, the alert store and `Journal.record_decision`. It does not import - directly
    or through anything it imports - `data.delta_trader`, which is the only code in the project that talks to an exchange
    order endpoint. tests/test_telegram_bot.py proves that with a subprocess import check, and again by making every
    trader method fail loudly while hostile button payloads are fed through the handler.
  * A button tap writes one row to the `decisions` table. /pause and /resume flip one flag. Nothing else is writable.

Security:
  * Only updates from the configured TELEGRAM_CHAT_ID are acted on. Everything else is ignored without a reply
    (a reply would confirm to a stranger that the bot exists) and without logging its content.
  * Callback data is matched against one strict pattern; anything else is refused.
  * The first poll after the worker has never run discards the backlog, so a stale /pause or an old button cannot
    act the moment the worker starts.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional, Protocol

import pandas as pd

from alerts.store import AlertStore
from alerts.telegram_api import TelegramApi, TelegramError
from paper.journal import Journal

log = logging.getLogger(__name__)

CALLBACK = re.compile(r"^d:(take|skip):([0-9]{1,9})\Z")       # d:take:12 / d:skip:12 - the ONLY callback accepted. ASCII digits only
                                                              # ([0-9], not \d: \d also matches e.g. Arabic-Indic digits) and \Z, not $ (which allows a trailing newline)
COMMANDS = ("/status", "/last", "/today", "/pause", "/resume")
HELP = ("Commands: /status, /last, /today, /pause, /resume\n"
        "Buttons on a confirmed alert only record your answer; nothing here ever places an order.")
BACKOFF_SECONDS = 300


def decision_buttons(trade_id: int, app_url: str = "") -> list[list[dict]]:
    """The keyboard for a CONFIRMED alert. 'Open app' appears only when a real https URL is configured (Telegram refuses localhost)."""
    rows = [[{"text": "\u2705 Taking it", "callback_data": f"d:take:{int(trade_id)}"},
             {"text": "\u23ed Skip", "callback_data": f"d:skip:{int(trade_id)}"}]]
    if app_url:
        rows.append([{"text": "\U0001f4ca Open app", "url": app_url}])
    return rows


class BotHost(Protocol):
    """What the bot needs from the worker. All read-only except set_paused, which only flips the alerts flag."""
    def status_text(self) -> str: ...
    def last_text(self) -> str: ...
    def today_text(self) -> str: ...
    def set_paused(self, paused: bool) -> str: ...


class TelegramBot:
    def __init__(self, api: TelegramApi, store: AlertStore, journal: Journal, host: BotHost,
                 clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz="UTC")):
        self.api, self.store, self.journal, self.host, self._clock = api, store, journal, host, clock
        self.disabled = False
        self.ignored = 0
        self._warned: set[str] = set()

    # ------------------------------------------------------------------ polling
    def poll(self) -> int:
        """Handle whatever is waiting. Never raises, never blocks (getUpdates with timeout 0). Returns updates handled."""
        if self.disabled:
            return 0
        until = self.store.get("tg_backoff_until")
        if until and self._clock() < pd.Timestamp(until):
            return 0
        raw = self.store.get("tg_offset")
        try:
            updates = self.api.get_updates(int(raw) if raw else None)
        except TelegramError as exc:
            self._on_error(exc)
            return 0
        except Exception:                                          # noqa: BLE001 - a bot problem must never reach the worker loop
            return 0
        if not updates:
            return 0
        self.store.set("tg_offset", str(max(int(u["update_id"]) for u in updates) + 1))
        if raw is None:                                            # very first poll ever: drop the backlog, act on nothing old
            log.info("telegram bot: discarded %d old update(s) on first start", len(updates))
            return 0
        handled = 0
        for u in updates:
            try:
                handled += int(self.handle_update(u))
            except Exception as exc:                               # noqa: BLE001 - one bad update must not stop the rest
                log.warning("telegram bot: could not handle an update (%s)", type(exc).__name__)
        return handled

    def _on_error(self, exc: TelegramError) -> None:
        if exc.status == 409:                                      # a webhook is set, or another process is polling this bot
            self.store.set("tg_backoff_until", (self._clock() + pd.Timedelta(seconds=BACKOFF_SECONDS)).isoformat())
            self._warn_once("409", "telegram bot: another client is polling this bot (or a webhook is set); pausing the "
                                   "button/command poller for 5 minutes. Alerts are not affected.")
        elif exc.status in (401, 403):
            self.disabled = True
            self._warn_once("auth", f"telegram bot: the token was refused (status {exc.status}); buttons and commands are off. Alerts are not affected.")

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log.warning(msg)

    # ------------------------------------------------------------------ one update
    def authorised(self, chat_id: Any) -> bool:
        return str(chat_id) == str(self.api.chat_id)

    def handle_update(self, u: dict) -> bool:
        """True if this update was acted on. Anything from another chat is ignored silently."""
        cb = u.get("callback_query")
        if cb:
            chat = ((cb.get("message") or {}).get("chat") or {}).get("id")
            if not self.authorised(chat):
                self.ignored += 1
                return False
            return self._callback(cb)
        msg = u.get("message")
        if msg:
            if not self.authorised((msg.get("chat") or {}).get("id")):
                self.ignored += 1
                return False
            return self._command(str(msg.get("text") or ""))
        return False

    # ------------------------------------------------------------------ buttons
    def _callback(self, cb: dict) -> bool:
        data = str(cb.get("data") or "")
        m = CALLBACK.match(data)
        cid = str(cb.get("id") or "")
        if not m:                                                  # includes every hostile / unexpected payload
            self._answer(cid, "Unknown button.")
            return False
        decision, trade_id = m.group(1), int(m.group(2))
        if not self.journal.record_decision(trade_id, decision, self._clock()):
            self._answer(cid, "That alert is no longer in the journal.")
            return False
        self._answer(cid, "Noted: you are taking it. Nothing was ordered; place it yourself in the app."
                          if decision == "take" else "Noted: skipped.")
        msg = cb.get("message") or {}
        try:
            self.api.remove_buttons((msg.get("chat") or {}).get("id"), int(msg.get("message_id")))
        except Exception:                                          # noqa: BLE001 - cosmetic only
            pass
        return True

    def _answer(self, callback_id: str, text: str) -> None:
        try:
            if callback_id:
                self.api.answer_callback(callback_id, text)
        except Exception:                                          # noqa: BLE001
            pass

    # ------------------------------------------------------------------ commands
    def _command(self, text: str) -> bool:
        parts = text.strip().split()
        if not parts or not parts[0].startswith("/"):
            return False                                           # chatter is ignored, not answered
        cmd = parts[0].split("@")[0].lower()
        if cmd == "/status":
            reply = self.host.status_text()
        elif cmd == "/last":
            reply = self.host.last_text()
        elif cmd == "/today":
            reply = self.host.today_text()
        elif cmd == "/pause":
            reply = self.host.set_paused(True)
        elif cmd == "/resume":
            reply = self.host.set_paused(False)
        else:
            reply = HELP
        try:
            self.api.send_message(reply)
        except Exception as exc:                                   # noqa: BLE001
            log.warning("telegram bot: reply failed (%s)", type(exc).__name__)
        return cmd in COMMANDS
