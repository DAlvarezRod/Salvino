"""Phone split-compute client — Phase 2 stub.

Concept (from the glasses design): the frames are sensors —
camera, mics, speakers, wake-word — and the *phone* is the
brain. Heavy work (LLM, VLM, translation) runs on the paired
phone (or its cloud), not in the frames, because the frames
have no battery or cooling budget for it.

This module is the *interface* for that split. In Phase 2 it
is a local stub: ``ask_remote()`` / ``translate_remote()``
call the same local providers Salvino already uses, so the
agent works end-to-end today. In Phase 3 the same two methods
will POST to a small server on the paired phone instead — the
call sites in ``agent.py`` do not change, only this class does.

TODO (Phase 3):
- Run a tiny HTTP server on the phone (FastAPI/Flask) exposing
  POST /ask and POST /translate with the same JSON shapes.
- Here, POST to ``http://<phone>:8000/ask`` when
  ``SALVINO_PHONE_URL`` is set; fall back to local providers
  when it is not (or when the phone is unreachable).
- Add auth: a shared token in env, never hardcoded.
- Never send camera frames to the phone without the capture
  LED on, and never log the user's questions on the phone.
"""

from __future__ import annotations

import os


class PhoneClient:
    """Split-compute client. Local today, phone server in Phase 3."""

    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or os.environ.get("SALVINO_PHONE_URL", "")).rstrip("/")
        self.mode = "phone" if self.base_url else "local"

    def available(self) -> bool:
        """True when a phone URL is configured (Phase 3)."""
        return bool(self.base_url)

    def ask_remote(self, question: str, history: list[dict] | None = None) -> dict:
        """Ask via the phone brain — local provider in Phase 2.

        Returns the same dict shape as ``llm.ask_question``.
        """
        if self.base_url:
            # Phase 3: POST {base_url}/ask — not implemented yet.
            # Fall through to local rather than failing the user.
            pass
        from llm import ask_question
        return ask_question(question, history=history)

    def translate_remote(self, text: str, lang: str, source_lang: str = "en") -> dict:
        """Translate via the phone brain — local provider in Phase 2.

        Returns the same dict shape as ``translate.translate_text``.
        """
        if self.base_url:
            # Phase 3: POST {base_url}/translate — not implemented yet.
            pass
        from translate import translate_text
        return translate_text(text, lang, source_lang=source_lang)
