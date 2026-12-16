"""Phase 11 voice tests — synthetic frames, fake models, no mic,
no network, no audio files. Audio is never stored by design."""
import struct
from pathlib import Path

import pytest

import make_cert
import voice
from voice import (EnergyVAD, ThresholdWakeDetector, contains_wake_phrase,
                   extract_spoken_text, frame_rms, process_voice_text,
                   record_until_silence, resolve_wake_config,
                   run_voice_loop, speak, strip_wake_phrase,
                   transcribe_pcm)

ROOT = Path(__file__).parent.parent


def frame(amplitude=0, samples=voice.FRAME_SAMPLES):
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


LOUD = frame(8000)
QUIET = frame(0)


class FakeAgent:
    def __init__(self):
        self.seen = []

    def handle(self, text):
        self.seen.append(text)
        return ("+------------------------------------------+\n"
                "| ◉ Salvino | DATE                       |\n"
                "+------------------------------------------+\n"
                "| Mañana es miércoles.                   |\n"
                "+------------------------------------------+\n\n"
                "DETAIL:\nMañana es miércoles 16.\n"
                "(deterministic routing — no model decided this.)\n"
                "Source: https://example.com"), False


# -- VAD endpointing ---------------------------------------------------------

def test_frame_rms():
    assert frame_rms(QUIET) == 0
    assert frame_rms(LOUD) == pytest.approx(8000)
    assert frame_rms([0, 1000, -1000]) > 0


def test_vad_endpoints_after_speech_then_silence():
    vad = EnergyVAD(threshold=500, silence_frames=3)
    states = [vad.feed(f) for f in [QUIET, LOUD, LOUD, QUIET, QUIET, QUIET]]
    assert states[0] == "silence"
    assert states[1] == "speech"
    assert states[-1] == "endpoint"


def test_vad_timeout_caps_long_utterance():
    vad = EnergyVAD(threshold=500, silence_frames=99, max_frames=4)
    states = [vad.feed(LOUD) for _ in range(4)]
    assert states[-1] == "timeout"


def test_record_until_silence_trims_and_endpoints():
    frames = [QUIET] * 10 + [LOUD] * 4 + [QUIET] * 10
    pcm, reason = record_until_silence(
        iter(frames), vad=EnergyVAD(silence_frames=3))
    assert reason == "endpoint"
    assert 0 < len(pcm) < len(b"".join(frames))


# -- wake detector -------------------------------------------------------------

class FakeModel:
    def __init__(self, scores):
        self.scores = list(scores)

    def predict(self, frame_bytes):
        return {"hey_jarvis": self.scores.pop(0) if self.scores else 0.0}


def test_wake_detector_threshold_and_refractory():
    det = ThresholdWakeDetector(FakeModel([0.1, 0.9, 0.95, 0.95, 0.1]),
                                threshold=0.5, refractory_frames=2)
    fired = [det.feed(LOUD) for _ in range(5)]
    # 2 refractory frames suppressed, then it can fire again
    assert fired == [False, True, False, False, True]


def test_wake_detector_accepts_plain_float_and_callable():
    det = ThresholdWakeDetector(lambda f: 0.99, threshold=0.5)
    assert det.feed(LOUD) is True


def test_resolve_wake_config_custom_placeholder_transcript():
    custom = resolve_wake_config(
        {"SALVINO_WAKE_MODEL": "models/hey_salvino.onnx"},
        exists=lambda p: True, openwakeword_installed=True)
    assert custom["mode"] == "custom" and not custom["placeholder"]

    placeholder = resolve_wake_config(
        {}, exists=lambda p: False, openwakeword_installed=True)
    assert placeholder["mode"] == "placeholder"
    assert placeholder["model"] == "hey_jarvis"
    assert placeholder["placeholder"] is True

    transcript = resolve_wake_config(
        {}, exists=lambda p: False, openwakeword_installed=False)
    assert transcript["mode"] == "transcript"


def test_resolve_wake_config_missing_custom_file_warns_and_falls_back():
    cfg = resolve_wake_config(
        {"SALVINO_WAKE_MODEL": "nope.onnx"},
        exists=lambda p: False, openwakeword_installed=True)
    assert cfg["mode"] == "placeholder"
    assert "missing file" in cfg["warning"]


# -- transcript wake fallback ---------------------------------------------------

def test_wake_phrase_en_es_and_strip():
    assert contains_wake_phrase("Hey Salvino, what day is it?")
    assert contains_wake_phrase("oye salvino ¿qué hora es?")
    assert not contains_wake_phrase("talking about salvino glasses")
    assert strip_wake_phrase("hey Salvino, que dia es mañana?") == \
        "que dia es mañana?"


def test_transcript_loop_ignores_non_wake_and_answers_wake():
    agent = FakeAgent()
    spoken = []
    utterances = iter(["random chatter",
                       "hey Salvino que dia es mañana",
                       "hey Salvino stop listening"])
    # Each utterance: loud frames then silence for the VAD.
    frames = []
    for _ in range(3):
        frames += [LOUD] * 3 + [QUIET] * 10
    result = run_voice_loop(
        agent, frames=iter(frames),
        transcriber=lambda pcm: next(utterances),
        speaker=spoken.append, print_fn=lambda *a: None,
        config={"mode": "transcript", "model": None,
                "label": "hey Salvino", "placeholder": False,
                "warning": ""})
    assert agent.seen == ["que dia es mañana"]
    assert spoken and "miércoles" in spoken[0]
    assert result["stopped_by"] == "stop-command"


def test_detector_loop_wakes_then_records_command():
    agent = FakeAgent()
    det = ThresholdWakeDetector(FakeModel([0.0, 0.9]),
                                threshold=0.5, label="hey Jarvis",
                                placeholder=True)
    frames = [QUIET, LOUD] + [LOUD] * 3 + [QUIET] * 10
    result = run_voice_loop(
        agent, frames=iter(frames), detector=det,
        transcriber=lambda pcm: "que dia es mañana",
        speaker=lambda t: None, print_fn=lambda *a: None,
        max_turns=1,
        config={"mode": "placeholder", "model": "hey_jarvis",
                "label": "hey Jarvis", "placeholder": True,
                "warning": ""})
    assert agent.seen == ["que dia es mañana"]
    assert result["turns"] == 1


# -- process / speak / transcribe ------------------------------------------------

def test_process_voice_text_mute_unmute_stop():
    agent = FakeAgent()
    assert process_voice_text("mute", agent,
                              print_fn=lambda *a: None)["action"] == "mute"
    assert process_voice_text("que dia es", agent, muted=True,
                              print_fn=lambda *a: None)["action"] == "ignored"
    assert process_voice_text("unmute", agent, muted=True,
                              print_fn=lambda *a: None)["action"] == "unmute"
    assert process_voice_text("stop listening", agent,
                              print_fn=lambda *a: None)["action"] == "stop"
    assert agent.seen == []


def test_extract_spoken_text_skips_source_and_labels():
    hud = FakeAgent().handle("x")[0]
    spoken = extract_spoken_text(hud)
    assert "miércoles" in spoken
    assert "example.com" not in spoken
    assert "deterministic" not in spoken


def test_speak_injected_and_honest_without_tts(monkeypatch):
    heard = []
    assert speak("hola", speaker=heard.append)["spoken"] is True
    assert heard == ["hola"]
    import builtins
    real_import = builtins.__import__

    def no_pyttsx3(name, *a, **k):
        if name == "pyttsx3":
            raise ImportError("nope")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pyttsx3)
    printed = []
    result = speak("hola", print_fn=printed.append)
    assert result["spoken"] is False
    assert "not spoken" in printed[0]


def test_transcribe_injected_and_empty():
    assert transcribe_pcm(b"\x00\x00",
                          transcriber=lambda pcm: " hola ")["text"] == "hola"
    assert transcribe_pcm(b"")["error"]


# -- phone page + cert script -----------------------------------------------------

def test_phone_page_has_live_mic_and_spoken_replies():
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert "SpeechRecognition" in page
    assert "speechSynthesis" in page
    assert "es-CO" in page and "en-US" in page
    assert "isSecureContext" in page
    assert "make_cert.py" in page
    assert 'id="mic" type="button" disabled' not in page


def test_make_cert_arg_parsing_and_sans():
    args = make_cert.parse_args(
        ["--host", "192.168.1.145", "--host", "salvino.local",
         "--days", "365", "--force"])
    assert args.host == ["192.168.1.145", "salvino.local"]
    assert args.days == 365 and args.force is True
    assert make_cert.san_names(args.host) == [
        "localhost", "127.0.0.1", "192.168.1.145", "salvino.local"]
    instructions = make_cert.openssl_instructions(args.host)
    assert "openssl req" in instructions
    assert "IP:192.168.1.145" in instructions
    assert "--ssl-certfile" in instructions


def test_make_cert_generates_when_cryptography_available(tmp_path):
    pytest.importorskip("cryptography")
    result = make_cert.make_cert(["192.168.1.145"],
                                 out_dir=str(tmp_path))
    assert Path(result["key"]).exists()
    assert Path(result["cert"]).exists()
    with pytest.raises(FileExistsError):
        make_cert.make_cert([], out_dir=str(tmp_path))


def test_requirements_voice_separate_from_base():
    voice_reqs = (ROOT / "requirements-voice.txt").read_text()
    for pkg in ("openwakeword", "sounddevice", "faster-whisper",
                "pyttsx3"):
        assert pkg in voice_reqs
    base = (ROOT / "requirements.txt").read_text()
    assert "openwakeword" not in base
