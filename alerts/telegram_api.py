"""Thin Telegram Bot API client: send text, send a photo, receive updates, answer button taps.

Rules this module holds to (they are tested):
  * The bot token lives only inside this object. It is never logged, never returned, never put in an exception message
    (requests' own exceptions contain the full URL, and the URL contains the token) and never in `repr`.
  * No automatic retries here. The outbox owns retrying, so a dead network can never stall the worker's poll loop.
  * Everything goes through an injectable `requests`-style session, so tests run with no network.
  * Nothing here knows about trading. It cannot import, call or reach any order code.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Optional

import requests

log = logging.getLogger(__name__)
API = "https://api.telegram.org"
CAPTION_LIMIT = 1024            # Telegram's hard limit for a photo caption
TEXT_LIMIT = 4096               # ...and for a text message


class TelegramError(Exception):
    """A failed Telegram call. `status` is the HTTP status (None for transport errors). Never contains the token or URL."""

    def __init__(self, what: str, status: Optional[int] = None, detail: str = ""):
        self.status, self.detail = status, detail
        super().__init__(f"telegram {what} failed (status={status}{', ' + detail if detail else ''})")

    @property
    def permanent(self) -> bool:
        """A 4xx other than 429 will fail again if repeated unchanged (bad photo, bad markup): fall back, don't retry."""
        return self.status is not None and 400 <= self.status < 500 and self.status != 429


def credentials() -> tuple[str, str]:
    """(token, chat_id) from the environment, read at call time. Empty strings when unset."""
    return os.getenv("TELEGRAM_BOT_TOKEN", ""), os.getenv("TELEGRAM_CHAT_ID", "")


def inline_keyboard(rows: list[list[dict]] | None) -> Optional[str]:
    """JSON for Telegram's reply_markup, or None. Each button is {"text", "callback_data"} or {"text", "url"}."""
    return json.dumps({"inline_keyboard": rows}) if rows else None


class TelegramApi:
    def __init__(self, token: str, chat_id: str, session: Optional[requests.Session] = None, timeout: float = 15.0):
        if not (token and chat_id):
            raise ValueError("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set")
        self._token, self.chat_id, self._timeout = token, str(chat_id), timeout
        self._http = session or requests.Session()

    @classmethod
    def from_env(cls, session: Optional[requests.Session] = None) -> "TelegramApi":
        return cls(*credentials(), session=session)

    def __repr__(self) -> str:                                  # never expose the token
        return f"TelegramApi(chat_id={self.chat_id!r}, token=<hidden>)"

    # ------------------------------------------------------------------ transport
    def _call(self, method: str, data: dict[str, Any], files: Optional[dict] = None) -> Any:
        url = f"{API}/bot{self._token}/{method}"
        try:
            resp = self._http.post(url, data=data, files=files, timeout=self._timeout)
        except requests.RequestException as exc:
            raise TelegramError(method) from None               # `from None`: the chained exception would carry the URL
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if resp.status_code >= 400 or not body.get("ok", False):
            raise TelegramError(method, resp.status_code, str(body.get("description", ""))[:120])
        return body.get("result")

    # ------------------------------------------------------------------ sending
    def send_message(self, text: str, buttons: list[list[dict]] | None = None) -> int:
        data = {"chat_id": self.chat_id, "text": text[:TEXT_LIMIT], "disable_web_page_preview": "true"}
        if (kb := inline_keyboard(buttons)):
            data["reply_markup"] = kb
        return int((self._call("sendMessage", data) or {}).get("message_id", 0))

    def send_photo(self, png: bytes, caption: str = "", buttons: list[list[dict]] | None = None) -> int:
        data = {"chat_id": self.chat_id, "caption": caption[:CAPTION_LIMIT]}
        if (kb := inline_keyboard(buttons)):
            data["reply_markup"] = kb
        return int((self._call("sendPhoto", data, files={"photo": ("chart.png", png, "image/png")}) or {}).get("message_id", 0))

    # ------------------------------------------------------------------ receiving
    def get_updates(self, offset: Optional[int] = None) -> list[dict]:
        """Non-blocking (timeout=0): returns whatever is waiting right now. `offset` acknowledges earlier updates."""
        data: dict[str, Any] = {"timeout": 0, "allowed_updates": json.dumps(["message", "callback_query"])}
        if offset is not None:
            data["offset"] = offset
        return self._call("getUpdates", data) or []

    def answer_callback(self, callback_id: str, text: str = "") -> None:
        self._call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text[:200]})

    def remove_buttons(self, chat_id: Any, message_id: int) -> None:
        """Take the keyboard off a message after a tap, so one alert cannot be answered twice by accident."""
        self._call("editMessageReplyMarkup", {"chat_id": chat_id, "message_id": message_id,
                                              "reply_markup": json.dumps({"inline_keyboard": []})})


def send_rich(api: TelegramApi, text: str, image: Optional[bytes] = None, buttons: list[list[dict]] | None = None) -> None:
    """One delivery of a single-message alert: photo + caption + buttons when the text fits a caption, else text + buttons.
    A permanent photo failure (e.g. Telegram rejecting the image) falls back to plain text, so a chart problem can
    never cost you the alert."""
    if image and len(text) <= CAPTION_LIMIT:
        try:
            api.send_photo(image, text, buttons)
            return
        except TelegramError as exc:
            if not exc.permanent:
                raise
            log.warning("sendPhoto rejected (status %s); sending the alert as text", exc.status)
    api.send_message(text, buttons)
