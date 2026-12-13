"""Voice tests — mic layer mocked, no real microphone needed."""
from voice import INSTALL_HELP, detect_engine, listen_once


class FakeRecognizer:
    def __init__(self, text="take a photo", error=None):
        self._text = text
        self._error = error

    def listen(self, timeout=5):
        if self._error:
            raise RuntimeError(self._error)
        return self._text


def test_listen_with_mock_recognizer_returns_text():
    result = listen_once(recognizer=FakeRecognizer("take a photo"))
    assert result["text"] == "take a photo"
    assert result["error"] == ""
    assert result["fallback"] == ""


def test_listen_failure_falls_back_to_typed():
    result = listen_once(recognizer=FakeRecognizer(error="mic unplugged"))
    assert result["text"] is None
    assert result["fallback"] == "typed"
    assert "mic unplugged" in result["error"]


def test_listen_with_no_engine_reports_install_help():
    result = listen_once(engine="none")
    assert result["text"] is None
    assert result["fallback"] == "typed"
    assert "No speech engine" in result["error"]
    assert "pip install" in INSTALL_HELP


def test_detect_engine_returns_a_known_value():
    assert detect_engine() in ("whisper", "speechrecognition", "none")
