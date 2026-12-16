"""Voice input/output for Salvino — Phases 1 + 11.

Concept: on real glasses the mic array is always listening for
the wake word *on-device*, and only after "hey Salvino" does audio
go to speech-to-text. Phase 1 simulates that in the terminal with
a ``listen`` command, which tries, in order:

1. Whisper (``openai-whisper``) — if installed.
2. SpeechRecognition + a microphone — if installed.
3. Neither installed — an honest message with install steps,
   and a fall back to typed input. Never a fake transcription.

All speech engines are injected (``engine`` / ``recognizer``
arguments) so tests can mock the mic layer — no test needs a
real microphone.

Return shape for :func:`listen_once`::

    {
        "text":   str | None,   # transcribed speech, or None
        "engine": str,          # "whisper" / "speechrecognition" / "none"
        "error":  str,          # "" on success
        "fallback": str,        # "" or "typed" when falling back to typing
    }
"""

from __future__ import annotations

INSTALL_HELP = (
    "Voice not installed. Install the Phase 11 voice extras:\n"
    "  pip install -r requirements-voice.txt\n"
    "  (openwakeword, sounddevice, faster-whisper, pyttsx3)\n"
    "Until then, type your command instead of speaking it."
)


def detect_engine() -> str:
    """Which speech engine is available: whisper / speechrecognition / none."""
    try:
        import whisper  # noqa: F401
        return "whisper"
    except ImportError:
        pass
    try:
        import speech_recognition  # noqa: F401
        return "speechrecognition"
    except ImportError:
        pass
    return "none"


def transcribe_with_whisper(audio_path: str, model_name: str = "tiny") -> dict:
    """Transcribe *audio_path* with Whisper. Raises ImportError
    when openai-whisper is not installed."""
    import whisper  # noqa: PLC0415  (imported lazily — optional dep)

    model = whisper.load_model(model_name)
    result = model.transcribe(audio_path)
    return {"text": (result.get("text") or "").strip(),
            "engine": "whisper", "error": "", "fallback": ""}


def listen_once(engine: str | None = None, recognizer=None,
                timeout: int = 5) -> dict:
    """Listen once on the microphone and return the transcription.

    *engine* / *recognizer* are injectable for tests. With no
    engine installed, returns ``error`` + ``fallback="typed"``
    instead of pretending to hear anything.
    """
    engine = engine or detect_engine()
    if recognizer is not None and engine == "none":
        # Test seam / custom recognizer: no installed engine needed.
        engine = "mock"
    if engine == "none":
        return {"text": None, "engine": "none",
                "error": "No speech engine installed.",
                "fallback": "typed"}
    try:
        if recognizer is not None:
            # Test seam / custom recognizer: must return a string.
            text = recognizer.listen(timeout=timeout)
            return {"text": (text or "").strip(), "engine": engine,
                    "error": "", "fallback": ""}
        import speech_recognition as sr  # noqa: PLC0415
        rec = sr.Recognizer()
        with sr.Microphone() as source:
            rec.adjust_for_ambient_noise(source, duration=0.5)
            audio = rec.listen(source, timeout=timeout)
        text = rec.recognize_google(audio)
        return {"text": text.strip(), "engine": "speechrecognition",
                "error": "", "fallback": ""}
    except Exception as exc:  # mic missing, timeout, API error, ...
        return {"text": None, "engine": engine,
                "error": f"Could not listen: {exc}.",
                "fallback": "typed"}


# ---------------------------------------------------------------------------
# Phase 11 — voice properly: wake word, VAD endpointing, spoken replies
# ---------------------------------------------------------------------------
# Honest architecture. openWakeWord ships pretrained models such as
# "hey_jarvis", "alexa" and "hey_mycroft" — there is NO pretrained
# "hey Salvino" model. So the detector is pluggable:
#
#   1. SALVINO_WAKE_MODEL=<path to .onnx/.tflite>  -> custom model
#      (the real "hey Salvino", once David trains one — see
#      REPORT_PHASE11.md for the synthetic-data training path).
#   2. No custom model but openwakeword installed -> the pretrained
#      "hey_jarvis" model as a clearly-labelled PLACEHOLDER. Saying
#      "hey Jarvis" wakes Salvino; the UI says so, never pretends
#      it heard "hey Salvino".
#   3. Neither -> transcript fallback: utterances are transcribed
#      and checked for the "hey Salvino" phrase. Works today with
#      zero training, costs more CPU/latency — labelled as such.
#
# Audio is processed in memory only and never written to disk.
# Every hardware/model seam is injectable so tests mock the mic,
# the wake model, the transcriber and the speaker.

import math
import os
import re
import struct
from pathlib import Path

SAMPLE_RATE = 16000          # openWakeWord + Whisper both want 16 kHz
FRAME_SAMPLES = 1280         # 80 ms — openWakeWord's frame size
PLACEHOLDER_WAKE_MODEL = "hey_jarvis"
WAKE_PHRASES = ("hey salvino", "oye salvino", "hola salvino")
STOP_PHRASES = ("stop listening", "salvino stop", "deja de escuchar",
                "para de escuchar", "stop voice")
MUTE_PHRASES = ("mute", "silencio", "cállate", "callate")
UNMUTE_PHRASES = ("unmute", "activa el micrófono", "activa el microfono",
                  "escúchame", "escuchame")

VOICE_INSTALL_HELP = (
    "Voice extras not installed. On the PC run:\n"
    "  pip install -r requirements-voice.txt\n"
    "That installs openwakeword, sounddevice, faster-whisper "
    "and pyttsx3. The base Salvino install stays light without it."
)


def _pcm_samples(frame) -> list[int]:
    """Normalise a frame to a list of int16 samples.

    Accepts raw little-endian int16 bytes (what sounddevice and
    openWakeWord use) or any sequence of numbers (tests)."""
    if isinstance(frame, (bytes, bytearray)):
        usable = len(frame) - (len(frame) % 2)
        return list(struct.unpack(f"<{usable // 2}h", frame[:usable]))
    return [int(max(-32768, min(32767, s))) for s in frame]


def frame_rms(frame) -> float:
    """Root-mean-square energy of one frame (0..32767)."""
    samples = _pcm_samples(frame)
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


class EnergyVAD:
    """Energy voice-activity detector with silence endpointing.

    Feed frames; ``feed`` returns "speech" while talking,
    "endpoint" once trailing silence says the utterance is over,
    "silence" before speech starts, "timeout" at the hard cap.
    Pure logic — synthetic frames in tests, mic frames live."""

    def __init__(self, threshold: float = 500.0,
                 silence_frames: int = 8,      # 8 x 80 ms = 640 ms
                 max_frames: int = 375,        # 30 s hard cap
                 min_speech_frames: int = 2):
        self.threshold = threshold
        self.silence_frames = silence_frames
        self.max_frames = max_frames
        self.min_speech_frames = min_speech_frames
        self.reset()

    def reset(self) -> None:
        self.frames_seen = 0
        self.speech_frames = 0
        self.trailing_silence = 0
        self.started = False
        self.done = False

    def feed(self, frame) -> str:
        if self.done:
            return "endpoint"
        self.frames_seen += 1
        loud = frame_rms(frame) >= self.threshold
        if loud:
            self.started = True
            self.speech_frames += 1
            self.trailing_silence = 0
        elif self.started:
            self.trailing_silence += 1
        if self.frames_seen >= self.max_frames:
            self.done = True
            return "timeout"
        if (self.started
                and self.speech_frames >= self.min_speech_frames
                and self.trailing_silence >= self.silence_frames):
            self.done = True
            return "endpoint"
        return "speech" if self.started else "silence"


def record_until_silence(frames, vad: EnergyVAD | None = None):
    """Collect frames from *frames* until the VAD endpoints.

    Returns ``(pcm_bytes, reason)`` where reason is "endpoint",
    "timeout" or "exhausted" (iterator ended — tests / mic closed).
    Leading silence is trimmed to a small pre-roll so Whisper
    doesn't get seconds of nothing."""
    vad = vad or EnergyVAD()
    collected: list[bytes] = []
    pre_roll: list[bytes] = []
    reason = "exhausted"
    for frame in frames:
        raw = bytes(frame) if isinstance(frame, (bytes, bytearray)) \
            else struct.pack(f"<{len(frame)}h", *_pcm_samples(frame))
        state = vad.feed(raw)
        if not vad.started:
            pre_roll = (pre_roll + [raw])[-3:]
            continue
        if not collected:
            collected.extend(pre_roll)
        collected.append(raw)
        if state in ("endpoint", "timeout"):
            reason = state
            break
    return b"".join(collected), reason


class ThresholdWakeDetector:
    """Wake decision over a score-producing model.

    *model* is anything with ``predict(frame) -> score`` (float,
    or dict of name->score like openWakeWord) or a plain callable.
    A wake fires once when the score crosses *threshold*, then a
    refractory window suppresses re-fires on the same utterance."""

    def __init__(self, model, threshold: float = 0.5,
                 refractory_frames: int = 25,   # ~2 s at 80 ms
                 label: str = "hey Salvino", placeholder: bool = False):
        self.model = model
        self.threshold = threshold
        self.refractory_frames = refractory_frames
        self.label = label
        self.placeholder = placeholder
        self._cooldown = 0
        self.last_score = 0.0

    def _score(self, frame) -> float:
        predict = getattr(self.model, "predict", self.model)
        result = predict(frame)
        if isinstance(result, dict):
            return max((float(v) for v in result.values()), default=0.0)
        return float(result)

    def feed(self, frame) -> bool:
        """True exactly on the frame the wake word fires."""
        if self._cooldown > 0:
            self._cooldown -= 1
            return False
        self.last_score = self._score(frame)
        if self.last_score >= self.threshold:
            self._cooldown = self.refractory_frames
            return True
        return False

    def reset(self) -> None:
        self._cooldown = 0
        self.last_score = 0.0


def _openwakeword_available() -> bool:
    try:
        import openwakeword  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_wake_config(env=None, *, exists=None,
                        openwakeword_installed=None) -> dict:
    """Decide how wake detection runs. Pure + injectable for tests.

    Returns {mode: custom|placeholder|transcript, model, label,
    placeholder, warning}. A SALVINO_WAKE_MODEL that points at a
    missing file is a loud warning + honest fallback, never a
    silent claim that the custom model is running."""
    env = os.environ if env is None else env
    exists = exists or (lambda p: Path(p).is_file())
    if openwakeword_installed is None:
        openwakeword_installed = _openwakeword_available()
    custom = (env.get("SALVINO_WAKE_MODEL") or "").strip()
    warning = ""
    if custom and exists(custom):
        if openwakeword_installed:
            return {"mode": "custom", "model": custom,
                    "label": "hey Salvino", "placeholder": False,
                    "warning": ""}
        warning = (f"SALVINO_WAKE_MODEL is set ({custom}) but the "
                   "openwakeword package is not installed — "
                   "pip install -r requirements-voice.txt.")
    elif custom:
        warning = (f"SALVINO_WAKE_MODEL points at a missing file: "
                   f"{custom} — not using it.")
    if openwakeword_installed:
        return {"mode": "placeholder", "model": PLACEHOLDER_WAKE_MODEL,
                "label": "hey Jarvis", "placeholder": True,
                "warning": warning}
    return {"mode": "transcript", "model": None,
            "label": "hey Salvino", "placeholder": False,
            "warning": warning}


def load_wake_detector(config: dict | None = None):
    """Build a ThresholdWakeDetector from openWakeWord, or None
    when the mode is transcript fallback. Lazy imports only."""
    config = config or resolve_wake_config()
    if config["mode"] == "transcript":
        return None
    from openwakeword.model import Model  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415  (openwakeword dependency)

    model = Model(wakeword_models=[config["model"]],
                  inference_framework="onnx")

    class _Adapter:
        def predict(self, frame):
            samples = np.frombuffer(bytes(frame), dtype=np.int16)
            return model.predict(samples)

    threshold = float(os.environ.get("SALVINO_WAKE_THRESHOLD", "0.5"))
    return ThresholdWakeDetector(
        _Adapter(), threshold=threshold, label=config["label"],
        placeholder=config["placeholder"])


def _normalise(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[¡!¿?.,;:]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_wake_phrase(text: str) -> bool:
    """Transcript-fallback wake check (EN + ES variants)."""
    norm = _normalise(text)
    return any(phrase in norm for phrase in WAKE_PHRASES)


def strip_wake_phrase(text: str) -> str:
    """Remove the wake phrase, leaving the actual command."""
    result = text or ""
    for phrase in WAKE_PHRASES:
        result = re.sub(re.escape(phrase), "", result,
                        flags=re.IGNORECASE)
    return re.sub(r"^[\s,.:;¡!¿?]+", "", result).strip()


def _phrase_in(text: str, phrases) -> bool:
    norm = _normalise(text)
    return any(p in norm for p in phrases)


# -- transcription -----------------------------------------------------------

_whisper_model = None


def transcribe_pcm(pcm: bytes, *, transcriber=None,
                   sample_rate: int = SAMPLE_RATE) -> dict:
    """Transcribe raw int16 mono PCM. faster-whisper (local) first,
    SpeechRecognition (Google cloud — labelled) as fallback, else
    an honest error. Audio stays in memory; nothing is stored."""
    if transcriber is not None:
        text = transcriber(pcm)
        return {"text": (text or "").strip(), "engine": "injected",
                "error": ""}
    if not pcm:
        return {"text": None, "engine": "none",
                "error": "No audio captured."}
    try:
        import numpy as np  # noqa: PLC0415
        from faster_whisper import WhisperModel  # noqa: PLC0415
        global _whisper_model
        if _whisper_model is None:
            name = os.environ.get("SALVINO_WHISPER_MODEL", "small")
            _whisper_model = WhisperModel(name, device="cpu",
                                          compute_type="int8")
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        audio /= 32768.0
        segments, _info = _whisper_model.transcribe(audio)
        text = " ".join(seg.text for seg in segments).strip()
        return {"text": text, "engine": "faster-whisper", "error": ""}
    except ImportError:
        pass
    except Exception as exc:
        return {"text": None, "engine": "faster-whisper",
                "error": f"Transcription failed: {exc}"}
    try:
        import speech_recognition as sr  # noqa: PLC0415
        rec = sr.Recognizer()
        audio = sr.AudioData(pcm, sample_rate, 2)
        try:
            text = rec.recognize_google(audio, language="es-CO")
        except Exception:
            text = rec.recognize_google(audio, language="en-US")
        return {"text": text.strip(),
                "engine": "speechrecognition-google", "error": ""}
    except ImportError:
        return {"text": None, "engine": "none",
                "error": "No transcription engine installed. "
                         + VOICE_INSTALL_HELP}
    except Exception as exc:
        return {"text": None, "engine": "speechrecognition-google",
                "error": f"Could not transcribe: {exc}"}


# -- speech output -------------------------------------------------------------

def extract_spoken_text(hud_text: str) -> str:
    """What Salvino should SAY for a rendered HUD card: the card
    body, or the DETAIL text when the body was truncated. Source
    URLs and routing labels are for eyes, not ears."""
    if not hud_text or hud_text == "__CLEAR__":
        return ""
    card_part, _, detail = hud_text.partition("\nDETAIL:")
    body_lines = []
    for line in card_part.splitlines():
        line = line.strip()
        if line.startswith("|") and line.endswith("|"):
            inner = line[1:-1].strip()
            if inner and "|" not in inner:
                body_lines.append(inner)
    body = " ".join(body_lines).strip()
    if body and not body.endswith("..."):
        return body
    spoken = []
    for line in detail.splitlines():
        line = line.strip()
        if not line or line.startswith("Source:"):
            continue
        if line.startswith("(") and line.endswith(")"):
            continue  # routing / honesty label — visual only
        spoken.append(line)
    text = " ".join(spoken).strip() or body
    return text[:600]


def speak(text: str, *, speaker=None, print_fn=print) -> dict:
    """Speak *text* via pyttsx3 when installed; otherwise print it
    and say honestly that it was not spoken."""
    text = (text or "").strip()
    if not text:
        return {"spoken": False, "engine": "none", "error": "empty"}
    if speaker is not None:
        speaker(text)
        return {"spoken": True, "engine": "injected", "error": ""}
    try:
        import pyttsx3  # noqa: PLC0415
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        return {"spoken": True, "engine": "pyttsx3", "error": ""}
    except ImportError:
        print_fn(f"[not spoken — pyttsx3 not installed] {text}")
        return {"spoken": False, "engine": "none",
                "error": "pyttsx3 not installed"}
    except Exception as exc:
        print_fn(f"[not spoken — TTS failed: {exc}] {text}")
        return {"spoken": False, "engine": "pyttsx3",
                "error": str(exc)}


# -- the continuous loop -------------------------------------------------------

def mic_frames():
    """Yield 80 ms int16 PCM frames from the default microphone
    via sounddevice. Raises ImportError with install help when
    sounddevice is missing — never a fake mic."""
    try:
        import sounddevice as sd  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(VOICE_INSTALL_HELP) from exc
    import queue
    frames: queue.Queue = queue.Queue()

    def _callback(indata, _frames, _time, _status):
        frames.put(bytes(indata))

    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=FRAME_SAMPLES,
                           dtype="int16", channels=1,
                           callback=_callback):
        while True:
            yield frames.get()


def process_voice_text(text: str, agent, *, speaker=None,
                       print_fn=print, muted: bool = False) -> dict:
    """One transcribed command -> Agent pipeline -> spoken reply.

    Handles stop/mute/unmute before the brain. Returns
    {action: answer|stop|mute|unmute|ignored, text, hud, spoken}.
    """
    if _phrase_in(text, STOP_PHRASES):
        print_fn("● Voice mode stopped. Audio was never stored.")
        return {"action": "stop", "text": text, "hud": "",
                "spoken": False}
    if muted:
        if _phrase_in(text, UNMUTE_PHRASES):
            print_fn("● Unmuted — listening again.")
            return {"action": "unmute", "text": text, "hud": "",
                    "spoken": False}
        return {"action": "ignored", "text": text, "hud": "",
                "spoken": False}
    if _phrase_in(text, MUTE_PHRASES) and len(_normalise(text).split()) <= 3:
        print_fn("● Muted. Say the wake word + 'unmute' to resume, "
                 "or Ctrl+C to stop.")
        return {"action": "mute", "text": text, "hud": "",
                "spoken": False}
    hud_text, should_exit = agent.handle(text)
    if hud_text != "__CLEAR__":
        print_fn(hud_text)
    spoken = speak(extract_spoken_text(hud_text), speaker=speaker,
                   print_fn=print_fn)
    return {"action": "stop" if should_exit else "answer",
            "text": text, "hud": hud_text,
            "spoken": spoken["spoken"]}


def run_voice_loop(agent, *, frames=None, detector=None,
                   transcriber=None, speaker=None, print_fn=print,
                   max_turns: int | None = None,
                   config: dict | None = None) -> dict:
    """Continuous listening: wake -> record -> transcribe -> answer.

    All seams injectable (frames iterator, wake detector,
    transcriber, speaker) so tests run with synthetic audio.
    Returns {turns, stopped_by}."""
    config = config or resolve_wake_config()
    if config["warning"]:
        print_fn(f"⚠ {config['warning']}")
    if detector is None and config["mode"] != "transcript":
        try:
            detector = load_wake_detector(config)
        except Exception as exc:
            print_fn(f"⚠ Wake model failed to load ({exc}) — "
                     "falling back to transcript wake phrase.")
            config = {**config, "mode": "transcript",
                      "label": "hey Salvino", "placeholder": False}
    if frames is None:
        try:
            frames = mic_frames()
        except ImportError as exc:
            print_fn(str(exc))
            return {"turns": 0, "stopped_by": "no-microphone-engine"}
    frames = iter(frames)
    if config["mode"] == "placeholder":
        print_fn("◉ Listening… PLACEHOLDER wake word: say "
                 f"\"{config['label']}\" (pretrained openWakeWord "
                 "model — no \"hey Salvino\" model exists yet; "
                 "train one and set SALVINO_WAKE_MODEL).")
    elif config["mode"] == "custom":
        print_fn("◉ Listening… say \"hey Salvino\" "
                 "(custom openWakeWord model).")
    else:
        print_fn("◉ Listening… say \"hey Salvino\" "
                 "(transcript wake phrase — install "
                 "requirements-voice.txt for on-device wake word).")
    print_fn("  Listening indicator stays on; audio is never "
             "stored. Say 'stop listening' or Ctrl+C to end.")
    turns = 0
    muted = False
    stopped_by = "exhausted"
    try:
        while max_turns is None or turns < max_turns:
            if detector is not None:
                woke = False
                for frame in frames:
                    if detector.feed(frame):
                        woke = True
                        break
                if not woke:
                    break
                print_fn(f"◉ Wake word heard ({config['label']}) — "
                         "recording…")
                pcm, _reason = record_until_silence(frames)
                heard = transcribe_pcm(pcm, transcriber=transcriber)
                text = strip_wake_phrase(heard["text"] or "")
                if not text:
                    print_fn("  (heard the wake word, no command — "
                             "listening again)")
                    continue
            else:
                pcm, _reason = record_until_silence(frames)
                if not pcm:
                    break
                heard = transcribe_pcm(pcm, transcriber=transcriber)
                raw = heard["text"] or ""
                if muted:
                    # Only an unmute phrase gets through while muted.
                    if _phrase_in(raw, UNMUTE_PHRASES):
                        muted = False
                        print_fn("● Unmuted — listening again.")
                    continue
                if not contains_wake_phrase(raw):
                    continue  # not addressed to Salvino — ignored
                print_fn("◉ Wake phrase heard — recording…")
                text = strip_wake_phrase(raw)
                if not text:
                    # Wake word alone: next utterance is the command.
                    pcm, _reason = record_until_silence(frames)
                    heard = transcribe_pcm(pcm, transcriber=transcriber)
                    text = strip_wake_phrase(heard["text"] or "")
                    if not text:
                        continue
            print_fn(f"> {text}")
            result = process_voice_text(
                text, agent, speaker=speaker, print_fn=print_fn,
                muted=muted)
            turns += 1
            if result["action"] == "mute":
                muted = True
            elif result["action"] == "unmute":
                muted = False
            elif result["action"] == "stop":
                stopped_by = "stop-command"
                break
    except KeyboardInterrupt:
        print_fn("\n● Voice mode stopped (Ctrl+C). "
                 "Audio was never stored.")
        stopped_by = "keyboard"
    return {"turns": turns, "stopped_by": stopped_by}
