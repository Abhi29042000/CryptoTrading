"""The Telegram client: the token never leaks, errors are classified, and a bad photo never costs you the alert."""
import json
import logging

import pytest
import requests

from alerts import telegram_api as tg
from alerts.telegram_api import TelegramApi, TelegramError, send_rich

TOKEN = "123456:SECRET-TOKEN-VALUE"


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b = status, {"ok": status < 400, "result": {"message_id": 9}} if body is None else body

    def json(self):
        return self._b


class Session:
    def __init__(self, *responses, raises=None):
        self.responses, self.raises, self.calls = list(responses), raises, []

    def post(self, url, data=None, files=None, timeout=None):
        self.calls.append((url, data, files))
        if self.raises:
            raise self.raises
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def api(*r, **kw):
    return TelegramApi(TOKEN, "42", session=Session(*r, **kw))


def test_the_token_never_appears_in_repr_or_errors(caplog):
    a = api(raises=requests.ConnectionError(f"HTTPSConnectionPool: .../bot{TOKEN}/sendMessage"))
    assert TOKEN not in repr(a) and "hidden" in repr(a)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(TelegramError) as ei:
            a.send_message("hi")
    assert TOKEN not in str(ei.value) and ei.value.__cause__ is None and ei.value.__suppress_context__ is True   # `from None`: no chained URL
    assert TOKEN not in caplog.text


def test_http_errors_carry_status_and_a_short_description_only():
    a = api(Resp(400, {"ok": False, "description": "Bad Request: wrong file"}))
    with pytest.raises(TelegramError) as ei:
        a.send_photo(b"x", "cap")
    assert ei.value.status == 400 and ei.value.permanent and "wrong file" in str(ei.value) and TOKEN not in str(ei.value)
    assert not TelegramError("x", 429).permanent and not TelegramError("x", 500).permanent and not TelegramError("x").permanent


def test_caption_and_text_are_clamped_to_telegrams_limits():
    s = Session(Resp())
    a = TelegramApi(TOKEN, "42", session=s)
    a.send_photo(b"png", "c" * 5000)
    a.send_message("t" * 9000)
    assert len(s.calls[0][1]["caption"]) == tg.CAPTION_LIMIT and len(s.calls[1][1]["text"]) == tg.TEXT_LIMIT


def test_buttons_are_sent_as_an_inline_keyboard():
    s = Session(Resp())
    TelegramApi(TOKEN, "42", session=s).send_message("x", [[{"text": "Skip", "callback_data": "d:skip:1"}]])
    assert json.loads(s.calls[0][1]["reply_markup"]) == {"inline_keyboard": [[{"text": "Skip", "callback_data": "d:skip:1"}]]}


def test_a_photo_that_fits_goes_as_photo_with_caption_and_buttons():
    s = Session(Resp())
    send_rich(TelegramApi(TOKEN, "42", session=s), "short text", b"png", [[{"text": "ok", "callback_data": "x"}]])
    assert len(s.calls) == 1 and s.calls[0][0].endswith("/sendPhoto") and "reply_markup" in s.calls[0][1]


def test_a_rejected_photo_falls_back_to_text_instead_of_losing_the_alert():
    s = Session(Resp(400, {"ok": False, "description": "bad image"}), Resp())
    send_rich(TelegramApi(TOKEN, "42", session=s), "the alert", b"png", [[{"text": "ok", "callback_data": "x"}]])
    assert [c[0].rsplit("/", 1)[1] for c in s.calls] == ["sendPhoto", "sendMessage"]
    assert s.calls[1][1]["text"] == "the alert" and "reply_markup" in s.calls[1][1]


def test_a_transient_photo_failure_is_raised_for_the_outbox_to_retry():
    s = Session(Resp(500, {"ok": False}))
    with pytest.raises(TelegramError):
        send_rich(TelegramApi(TOKEN, "42", session=s), "the alert", b"png")
    assert len(s.calls) == 1                                               # no inline retry, no duplicate text


def test_a_message_too_long_for_a_caption_goes_as_text_with_the_buttons():
    s = Session(Resp())
    send_rich(TelegramApi(TOKEN, "42", session=s), "x" * (tg.CAPTION_LIMIT + 1), b"png", [[{"text": "ok", "callback_data": "x"}]])
    assert len(s.calls) == 1 and s.calls[0][0].endswith("/sendMessage") and "reply_markup" in s.calls[0][1]


def test_get_updates_does_not_block_and_acknowledges_with_the_offset():
    s = Session(Resp(200, {"ok": True, "result": [{"update_id": 5}]}))
    out = TelegramApi(TOKEN, "42", session=s).get_updates(offset=6)
    assert out == [{"update_id": 5}] and s.calls[0][1]["timeout"] == 0 and s.calls[0][1]["offset"] == 6


def test_missing_credentials_refuse_to_build_a_client():
    with pytest.raises(ValueError):
        TelegramApi("", "42")
