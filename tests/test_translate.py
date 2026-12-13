"""Translation tests — MyMemory mocked, no network in tests."""
import json
import urllib.error

from translate import lang_code, translate_text


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_success(req, timeout=15):
    return FakeResponse({"responseData": {"translatedText": "Hola"},
                         "responseStatus": 200})


def test_lang_code_mapping():
    assert lang_code("spanish") == "es"
    assert lang_code("English") == "en"
    assert lang_code("zh-CN") == "zh-CN"
    assert lang_code("es") == "es"


def test_translate_success():
    result = translate_text("hello", "spanish", urlopen=fake_success)
    assert result["translated"] == "Hola"
    assert result["error"] == ""
    assert result["original"] == "hello"


def test_translate_quota_warning_is_error_not_translation():
    def fake_quota(req, timeout=15):
        return FakeResponse({
            "responseData": {"translatedText": "MYMEMORY WARNING: YOU USED ALL "
                                               "AVAILABLE FREE TRANSLATIONS FOR TODAY"},
            "responseStatus": 200})

    result = translate_text("hello", "spanish", urlopen=fake_quota)
    assert result["translated"] is None
    assert "quota" in result["error"].lower()
    # The warning text must never leak out as if it were a translation.
    assert "MYMEMORY WARNING" not in str(result["translated"])


def test_translate_network_failure_is_honest():
    def fake_down(req, timeout=15):
        raise urllib.error.URLError("no route to host")

    result = translate_text("hello", "spanish", urlopen=fake_down)
    assert result["translated"] is None
    assert "unreachable" in result["error"]


def test_translate_http_error_is_honest():
    def fake_500(req, timeout=15):
        raise urllib.error.HTTPError(req.full_url, 500, "Server Error", {}, None)

    result = translate_text("hello", "spanish", urlopen=fake_500)
    assert result["translated"] is None
    assert "500" in result["error"]


def test_translate_empty_reply_is_error():
    def fake_empty(req, timeout=15):
        return FakeResponse({"responseData": {"translatedText": ""},
                             "responseStatus": 200})

    result = translate_text("hello", "spanish", urlopen=fake_empty)
    assert result["translated"] is None
    assert result["error"] != ""
