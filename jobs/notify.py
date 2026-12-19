"""Optional Telegram delivery for the morning report (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)."""
from __future__ import annotations

import logging

import requests

import config
from data.retry import call_with_retry

log = logging.getLogger(__name__)
MAX_LEN = 4000          # Telegram's hard limit is 4096 characters per message


def split_message(text: str, limit: int = MAX_LEN) -> list[str]:
    """Split on line boundaries so tables / bullet lists are not cut mid-line."""
    parts, cur = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:                      # pathological single long line
            if cur:
                parts.append(cur); cur = ""
            parts.append(line[:limit]); line = line[limit:]
        if len(cur) + len(line) > limit:
            parts.append(cur); cur = ""
        cur += line
    if cur:
        parts.append(cur)
    return parts


def telegram_configured() -> bool:
    return bool(config.TELEGRAM_BOT_TOKEN and config.TELEGRAM_CHAT_ID)


def send_telegram(text: str, token: str | None = None, chat_id: str | None = None) -> int:
    """Send `text`; returns the number of messages sent. Error text is sanitised because requests' exception
    messages contain the URL, and the URL contains the bot token."""
    token, chat_id = token or config.TELEGRAM_BOT_TOKEN, chat_id or config.TELEGRAM_CHAT_ID
    if not (token and chat_id):
        raise ValueError("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set")
    url = f"https://api.telegram.org/bot{token}/sendMessage"

    def _post(chunk: str) -> None:
        try:
            r = requests.post(url, json={"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True}, timeout=15)
            r.raise_for_status()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise ConnectionError(f"telegram request failed ({type(exc).__name__}, status={status})") from None

    chunks = split_message(text)
    for c in chunks:
        call_with_retry(_post, c)
    log.info("Telegram: sent %d message(s)", len(chunks))
    return len(chunks)
