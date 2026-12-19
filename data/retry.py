"""Retry with exponential backoff for flaky network calls (Kite, NSE, Telegram)."""
from __future__ import annotations

import functools
import logging
import random
import time
from typing import Callable, TypeVar

log = logging.getLogger(__name__)
T = TypeVar("T")

# Errors that retrying cannot fix (expired token, bad request, programming errors).
NON_RETRYABLE = {"TokenException", "PermissionException", "InputException",
                 "ValueError", "KeyError", "TypeError", "AttributeError"}

_sleep: Callable[[float], None] = time.sleep   # patched in tests


def is_retryable(exc: BaseException) -> bool:
    return not any(c.__name__ in NON_RETRYABLE for c in type(exc).__mro__)


def call_with_retry(fn: Callable[..., T], *args, attempts: int = 4, base_delay: float = 1.0, factor: float = 2.0,
                    max_delay: float = 30.0, jitter: bool = True, **kwargs) -> T:
    """Call fn(*args, **kwargs); on a retryable error wait base*factor^n (+ jitter) and try again."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - classification happens in is_retryable
            if attempt == attempts or not is_retryable(exc):
                raise
            delay = min(max_delay, base_delay * factor ** (attempt - 1))
            if jitter:
                delay *= random.uniform(0.8, 1.2)
            log.warning("%s failed (%s: %s); retry %d/%d in %.1fs", getattr(fn, "__name__", "call"),
                        type(exc).__name__, exc, attempt, attempts - 1, delay)
            _sleep(delay)
    raise AssertionError("unreachable")


def retry(attempts: int = 4, base_delay: float = 1.0, factor: float = 2.0, max_delay: float = 30.0):
    """Decorator form of call_with_retry."""
    def deco(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*a, **kw) -> T:
            return call_with_retry(fn, *a, attempts=attempts, base_delay=base_delay, factor=factor,
                                   max_delay=max_delay, **kw)
        return wrapper
    return deco
