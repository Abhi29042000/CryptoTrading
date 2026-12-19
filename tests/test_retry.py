import pytest

from data import retry
from tests.fakes import TokenException


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(retry, "_sleep", waits.append)
    return waits


def test_retries_then_succeeds_with_exponential_backoff(no_sleep):
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("boom")
        return "ok"

    assert retry.call_with_retry(flaky, attempts=4, base_delay=1.0, jitter=False) == "ok"
    assert calls["n"] == 3
    assert no_sleep == [1.0, 2.0]


def test_gives_up_after_max_attempts():
    def always():
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        retry.call_with_retry(always, attempts=3, jitter=False)


def test_non_retryable_errors_fail_immediately(no_sleep):
    calls = {"n": 0}

    def expired():
        calls["n"] += 1
        raise TokenException("expired")

    with pytest.raises(TokenException):
        retry.call_with_retry(expired, attempts=5)
    assert calls["n"] == 1 and no_sleep == []


def test_delay_is_capped(no_sleep):
    def always():
        raise ConnectionError

    with pytest.raises(ConnectionError):
        retry.call_with_retry(always, attempts=6, base_delay=10, max_delay=15, jitter=False)
    assert max(no_sleep) == 15
