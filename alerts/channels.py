"""Alert delivery: terminal (+sound), desktop notification, Telegram. Every channel is optional and failure-tolerant:
a broken channel is logged and never stops the worker or the other channels."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import Callable, Optional

from data.delta_settings import Alerts

log = logging.getLogger(__name__)
LOUD = {"alert", "invalidated", "api_failure", "stale"}


def _safe_print(text: str) -> None:
    """print() that survives consoles which cannot encode e.g. the rupee sign (Windows cp1252): unsupported characters become '?'."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(enc, errors="replace").decode(enc, errors="replace"))


def _beep() -> None:
    if sys.platform.startswith("win"):
        import winsound
        winsound.Beep(1000, 250)
        winsound.Beep(1400, 250)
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


class Notifier:
    """send(kind, text) -> {channel: bool}. Callables are injectable so tests never beep, pop up or hit the network."""

    def __init__(self, cfg: Alerts, out: Callable[[str], None] = _safe_print, beep: Callable[[], None] = _beep,
                 desktop: Callable[[str, str], None] = _desktop, telegram: Callable[[str], None] = _telegram,
                 telegram_configured: Optional[bool] = None):
        self.cfg, self._out, self._beep, self._desktop, self._telegram = cfg, out, beep, desktop, telegram
        self.telegram_ready = (bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))
                               if telegram_configured is None else telegram_configured)

    def send(self, kind: str, text: str) -> dict[str, bool]:
        res: dict[str, bool] = {}
        title = f"TradeDesk {kind}"
        if self.cfg.terminal:
            res["terminal"] = self._try("terminal", lambda: self._out(f"\n=== {title} ===\n{text}\n"))
            if self.cfg.sound and kind in LOUD:
                res["sound"] = self._try("sound", self._beep)
        if self.cfg.desktop and kind in LOUD | {"recovered"}:
            res["desktop"] = self._try("desktop", lambda: self._desktop(title, text))
        if self.cfg.telegram and self.telegram_ready:
            res["telegram"] = self._try("telegram", lambda: self._telegram(text))
        return res

    @staticmethod
    def _try(name: str, fn: Callable[[], None]) -> bool:
        try:
            fn()
            return True
        except Exception as exc:  # noqa: BLE001 - one broken channel must not stop the worker
            log.warning("alert channel %s failed: %s", name, type(exc).__name__)     # never log the message (may hold tokens in errors)
            return False
