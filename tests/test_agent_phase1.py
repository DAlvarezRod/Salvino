"""Agent Phase 1 tests — ask/translate/look/listen end to end."""
import json

from agent import Agent
from camera import Camera


def make_agent(tmp_path, **kwargs):
    return Agent(camera=Camera(data_file=tmp_path / "captures.json"), **kwargs)


class WikiOK:
    def ask(self, question):
        return {"answer": "Photosynthesis is a system of biological processes.",
                "detail": "Photosynthesis is a system of biological processes. "
                          "It converts light into energy.",
                "source": "Wikipedia — Photosynthesis",
                "source_url": "https://en.wikipedia.org/wiki/Photosynthesis",
                "provider": "wikipedia", "found": True, "error": ""}


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_translate_urlopen(req, timeout=15):
    return FakeResponse({"responseData": {"translatedText": "Hola"},
                         "responseStatus": 200})


def test_ask_real_answer_shows_hud_plus_detail(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    text, _ = agent.handle("ask what is photosynthesis")
    assert "Photosynthesis is a system" in text
    assert "DETAIL:" in text
    assert "en.wikipedia.org/wiki/Photosynthesis" in text


def test_translate_real_answer(tmp_path):
    agent = make_agent(tmp_path, urlopen=fake_translate_urlopen)
    text, _ = agent.handle("translate hello to spanish")
    assert "Hola" in text
    assert "DETAIL:" in text


def test_translate_from_form(tmp_path):
    agent = make_agent(tmp_path, urlopen=fake_translate_urlopen)
    text, _ = agent.handle("translate hola from spanish to english")
    assert "Hola" in text  # mocked engine; parsing of the from-form is what is tested


def test_look_real_image_file(tmp_path):
    from PIL import Image
    path = tmp_path / "scene.png"
    Image.new("RGB", (50, 40), (0, 0, 255)).save(path)
    agent = make_agent(tmp_path)
    text, _ = agent.handle(f"look {path}")
    assert "PNG 50x40" in text
    assert "not a VLM" in text  # phrase wraps across lines in the card


def test_look_missing_file_is_honest(tmp_path):
    agent = make_agent(tmp_path)
    text, _ = agent.handle("look /tmp/does-not-exist-salvino.png")
    assert "not found" in text.lower()


class MockMic:
    def listen(self, timeout=5):
        return "photo"


def test_listen_executes_heard_command(tmp_path):
    agent = make_agent(tmp_path, voice_recognizer=MockMic())
    text, _ = agent.handle("listen")
    assert "IMG_" in text
    assert 'Heard' in text
    assert "photo" in text


class BrokenMic:
    def listen(self, timeout=5):
        raise RuntimeError("mic unplugged")


def test_listen_failure_shows_install_help(tmp_path):
    agent = make_agent(tmp_path, voice_recognizer=BrokenMic())
    text, _ = agent.handle("listen")
    assert "Voice unavailable" in text
    assert "pip install" in text
