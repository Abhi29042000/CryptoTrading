"""Alert delivery: terminal (+sound), desktop notification, Telegram. Every channel is optional and failure-tolerant:
a broken channel is logged and never stops the worker or the other channels."""
from __future__ import annotations

import inspect
import logging
import os
import subprocess
import sys
from typing import Callable, Optional

from alerts import telegram_api
from data.delta_settings import Alerts

log = logging.getLogger(__name__)
# Priority per tier. A tradeable setup and anything about the worker's health may interrupt you; an informational
# tier may not. "alert" is the pre-tier name of the confirmed tier and is kept so old rows still behave.
#   confirmed      two rising high beeps  - act now
#   setup_forming  one short soft beep    - heads-up, nothing to do yet
#   invalidated    two falling beeps      - cancel anything resting
#   stale/failure  three low beeps        - the worker cannot be trusted
#   paused/digest  one low beep
#   not_confirmed / not_tradeable / heartbeat / recovered: no sound (terminal and Telegram only)
TONES: dict[str, list[tuple[int, int]]] = {
    "alert": [(1000, 250), (1400, 250)], "confirmed": [(1000, 250), (1400, 250)],
    "setup_forming": [(800, 120)],
    "invalidated": [(1200, 250), (700, 350)],
    "api_failure": [(500, 250), (500, 250), (500, 250)], "stale": [(500, 250), (500, 250), (500, 250)],
    "paused": [(600, 200)], "digest": [(600, 200)],
}
SOUND = set(TONES)
DESKTOP = SOUND | {"recovered", "started"}
LOUD = SOUND                                      # backwards-compatible alias
TITLES = {"alert": "CONFIRMED setup", "confirmed": "CONFIRMED setup", "setup_forming": "Setup forming",
          "not_confirmed": "Not confirmed", "not_tradeable": "No trade", "invalidated": "Setup INVALIDATED",
          "api_failure": "DATA/API FAILURE", "stale": "STALE DATA", "recovered": "Recovered", "paused": "Alerts paused",
          "heartbeat": "Heartbeat", "digest": "Daily digest", "started": "Worker started"}


def _safe_print(text: str) -> None:
    """print() that survives consoles which cannot encode e.g. the rupee sign (Windows cp1252): unsupported characters become '?'."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(enc, errors="replace").decode(enc, errors="replace"))


def _beep(kind: str = "alert") -> None:
    """The tone for this tier (see TONES). Other platforms have only the terminal bell."""
    if sys.platform.startswith("win"):
        import winsound
        for freq, ms in TONES.get(kind, TONES["alert"]):
            winsound.Beep(freq, ms)
    else:
        sys.stdout.write("\a")
        sys.stdout.flush()


def _desktop(title: str, text: str) -> None:
    """Native notification without extra dependencies (plyer is used if installed)."""
    try:
        from plyer import notification            # optional
        notification.notify(title=title, message=text[:250], timeout=10)
        return
    except ImportError:
        pass
    text = text.replace("\r", " ").replace("\n", " ")[:250]
    if sys.platform.startswith("win"):
        esc = lambda x: x.replace("'", "''")
        ps = ("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; "
              "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; "
              f"$n.ShowBalloonTip(10000, '{esc(title)}', '{esc(text)}', 'Info'); Start-Sleep -Seconds 6; $n.Dispose()")
        subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif sys.platform == "darwin":
        subprocess.run(["osascript", "-e", f'display notification "{text.replace(chr(34), chr(39))}" with title "{title}"'], timeout=10, check=False)
    else:
        subprocess.run(["notify-send", title, text], timeout=10, check=False)


def _telegram(text: str) -> None:
    from jobs.notify import send_telegram
    send_telegram(text)


def _telegram_rich(text: str, image: Optional[bytes] = None, buttons: Optional[list] = None) -> None:
    telegram_api.send_rich(telegram_api.TelegramApi.from_env(), text, image, buttons)


def _telegram_photo(text: str, image: bytes) -> None:
    """The photo for a message too long to be its caption (sent as its own message; the text carries the buttons)."""
    telegram_api.TelegramApi.from_env().send_photo(image, text.splitlines()[0] if text else "")


class Notifier:
    """send(kind, text) -> {channel: bool}. Callables are injectable so tests never beep, pop up or hit the network."""

    def __init__(self, cfg: Alerts, out: Callable[[str], None] = _safe_print, beep: Callable[..., None] = _beep,
                 desktop: Callable[[str, str], None] = _desktop, telegram: Callable[[str], None] = _telegram,
                 telegram_configured: Optional[bool] = None, telegram_rich: Callable[..., None] = _telegram_rich,
                 telegram_photo: Callable[[str, bytes], None] = _telegram_photo):
        self.cfg, self._out, self._beep, self._desktop, self._telegram = cfg, out, beep, desktop, telegram
        self._telegram_rich, self._telegram_photo = telegram_rich, telegram_photo
        try:                                                   # injected test beeps take no argument; the real one takes the tier
            self._beep_takes_kind = len(inspect.signature(beep).parameters) > 0
        except (TypeError, ValueError):
            self._beep_takes_kind = False
        self.telegram_ready = (bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))
                               if telegram_configured is None else telegram_configured)

    @property
    def wants_images(self) -> bool:
        """Only Telegram displays charts: do not render one unless a Telegram chat is configured and switched on."""
        return bool(self.cfg.telegram and self.telegram_ready)

    @staticmethod
    def _split_photo(text: str, extra: Optional[dict]) -> bool:
        """True when the alert has a chart that is too long to be the message's caption: the photo then goes as its own
        message, on its own channel, so a failed photo never makes the retry re-send the (already delivered) text."""
        return bool(extra and extra.get("image")) and len(text) > telegram_api.CAPTION_LIMIT

    def enabled_channels(self, kind: str = "", text: str = "", extra: Optional[dict] = None) -> set[str]:
        """Delivery channels that should carry `kind` right now - what the outbox must see succeed before it stops
        retrying. Kind-aware, because a tier that is deliberately silent on the desktop (an informational one, a
        heartbeat) must not look like a failed desktop delivery forever. 'sound' is part of the terminal channel,
        never a channel of its own."""
        ch = set()
        if self.cfg.terminal:
            ch.add("terminal")
        if self.cfg.desktop and (not kind or kind in DESKTOP):
            ch.add("desktop")
        if self.cfg.telegram and self.telegram_ready:
            ch.add("telegram")
            if self._split_photo(text, extra):
                ch.add("telegram_photo")
        return ch

    def send(self, kind: str, text: str, only: set[str] | frozenset[str] | None = None,
             extra: Optional[dict] = None) -> dict[str, bool]:
        """Deliver to every enabled channel, or only to `only` (the outbox retrying the channels that failed).
        `extra` = {"image": PNG bytes | None, "buttons": inline keyboard rows | None}; only Telegram uses it."""
        res: dict[str, bool] = {}
        title = f"TradeDesk {kind}"
        want = lambda ch: only is None or ch in only
        if self.cfg.terminal and want("terminal"):
            res["terminal"] = self._try("terminal", lambda: self._out(f"\n=== {title} ===\n{text}\n"))
            if self.cfg.sound and kind in SOUND:
                beep = (lambda: self._beep(kind)) if self._beep_takes_kind else self._beep
                res["sound"] = self._try("sound", beep)
        if self.cfg.desktop and kind in DESKTOP and want("desktop"):
            res["desktop"] = self._try("desktop", lambda: self._desktop(f"TradeDesk: {TITLES.get(kind, kind)}", text))
        if self.cfg.telegram and self.telegram_ready:
            image = (extra or {}).get("image")
            buttons = (extra or {}).get("buttons")
            split = self._split_photo(text, extra)
            if want("telegram"):
                if (image and not split) or buttons:
                    res["telegram"] = self._try("telegram", lambda: self._telegram_rich(text, None if split else image, buttons))
                else:
                    res["telegram"] = self._try("telegram", lambda: self._telegram(text))
            if split and want("telegram_photo"):
                res["telegram_photo"] = self._try("telegram_photo", lambda: self._telegram_photo(text, image))
        return res

    @staticmethod
    def _try(name: str, fn: Callable[[], None]) -> bool:
        try:
            fn()
            return True
        except Exception as exc:  # noqa: BLE001 - one broken channel must not stop the worker
            log.warning("alert channel %s failed: %s", name, type(exc).__name__)     # never log the message (may hold tokens in errors)
            return False
