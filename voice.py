"""Voice input for Salvino — Phase 1.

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
    "Voice not installed. Install one engine, then try again:\n"
    "  pip install openai-whisper   (best, runs locally)\n"
    "  or: pip install SpeechRecognition PyAudio\n"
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
