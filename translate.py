"""Real translation for Salvino — Phase 1.

Engine: MyMemory free API (https://api.mymemory.translated.net/get),
called with stdlib ``urllib`` only — no key needed for the anonymous
tier. MyMemory requires an explicit 2-letter source language
(``auto`` is rejected), so the caller supplies one; the default is
English, and :func:`translate_text` accepts an explicit
``source_lang`` when the user writes ``from <lang>``.

Honesty rules:
- The free tier has a daily quota per IP. When MyMemory answers
  with its quota warning, we return an ``error`` saying the quota
  is exhausted — never the warning text disguised as a translation.
- Network failure returns ``error`` too, never a fake translation.
- An optional ``MYMEMORY_EMAIL`` env var is passed as the ``de``
  parameter, which raises the quota; no email is ever invented.

Return shape (kept stable for ``agent.py``)::

    {
        "original": str, "language": str, "source_lang": str,
        "translated": str | None, "source": "MyMemory",
        "error": str,   # "" on success
    }
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

MYMEMORY_URL = "https://api.mymemory.translated.net/get"

# Language name (or code) -> MyMemory code. Codes pass through as-is.
LANG_CODES = {
    "english": "en", "spanish": "es", "french": "fr", "german": "de",
    "italian": "it", "portuguese": "pt", "dutch": "nl",
    "japanese": "ja", "chinese": "zh-CN", "korean": "ko",
    "russian": "ru", "arabic": "ar", "hindi": "hi",
    "swedish": "sv", "norwegian": "no", "danish": "da",
    "finnish": "fi", "polish": "pl", "turkish": "tr",
    "greek": "el", "hebrew": "he", "thai": "th", "vietnamese": "vi",
}

_QUOTA_MARKERS = ("YOU USED ALL AVAILABLE FREE TRANSLATIONS",
                  "QUERY LENGTH LIMIT EXCEEDED")

# Known-bad outputs MyMemory has returned in the wild. Phase 1:
# "hello" -> "testvalue" is a real MateCat entry in MyMemory's
# own translation memory — a placeholder someone stored as a
# translation. Any output in this set is rejected, never shown.
BAD_OUTPUTS = {"testvalue", "test value", "test", "null", "undefined",
               "n/a", "todo", "xxx", "lorem ipsum"}

# Curated offline phrasebook EN <-> ES — Phase 2. Hand-written
# here, real translations, for the 50 most common phrases. This
# is checked BEFORE MyMemory, so a common phrase never depends
# on the network or on MyMemory's quota / bad memory entries.
# Keys are lower-case, punctuation stripped.
PHRASEBOOK_EN_ES: dict[str, str] = {
    "hello": "hola", "hi": "hola", "good morning": "buenos días",
    "good afternoon": "buenas tardes", "good evening": "buenas noches",
    "good night": "buenas noches", "goodbye": "adiós", "bye": "adiós",
    "thank you": "gracias", "thanks": "gracias",
    "please": "por favor", "sorry": "lo siento",
    "excuse me": "perdón", "yes": "sí", "no": "no",
    "how are you": "¿cómo estás?", "how are you?": "¿cómo estás?",
    "what is your name": "¿cómo te llamas?",
    "my name is david": "me llamo David",
    "i love you": "te quiero", "i am tired": "estoy cansado",
    "i am hungry": "tengo hambre", "i am thirsty": "tengo sed",
    "where is the bathroom": "¿dónde está el baño?",
    "how much does it cost": "¿cuánto cuesta?",
    "i don't understand": "no entiendo",
    "do you speak english": "¿hablas inglés?",
    "i speak a little spanish": "hablo un poco de español",
    "good luck": "buena suerte", "congratulations": "felicitaciones",
    "welcome": "bienvenido", "help": "ayuda",
    "i need help": "necesito ayuda", "what time is it": "¿qué hora es?",
    "today": "hoy", "tomorrow": "mañana", "yesterday": "ayer",
    "friend": "amigo", "family": "familia", "love": "amor",
    "water": "agua", "food": "comida", "house": "casa",
    "school": "escuela", "book": "libro", "song": "canción",
    "morning": "mañana", "night": "noche", "day": "día",
    "beautiful": "hermoso", "happy": "feliz", "sad": "triste",
    "see you later": "hasta luego", "see you tomorrow": "hasta mañana",
}
PHRASEBOOK_ES_EN: dict[str, str] = {}
for _en, _es in PHRASEBOOK_EN_ES.items():
    # First entry wins: "hola" -> "hello", not "hi" (both map to hola).
    PHRASEBOOK_ES_EN.setdefault(_es, _en)


def _clean_phrase(text: str) -> str:
    return text.strip().lower().strip("?.!").strip()


def local_translate(text: str, lang: str, source_lang: str = "en") -> str | None:
    """Offline translation: phrasebook, then argos-translate.

    Returns the translation or None. No network, no key.
    argos-translate is tried only if installed; the phrasebook
    is always available.
    """
    target = lang_code(lang)
    source = lang_code(source_lang)
    key = _clean_phrase(text)
    if source == "en" and target == "es":
        hit = PHRASEBOOK_EN_ES.get(key)
        if hit:
            return hit
    if source == "es" and target == "en":
        hit = PHRASEBOOK_ES_EN.get(key)
        if hit:
            return hit
        # Strip the opening ¿ / trailing ? for the reverse lookup.
        hit = PHRASEBOOK_ES_EN.get(key.strip("¿?"))
        if hit:
            return hit
    # argos-translate (offline, on-device) if installed.
    try:
        import argos_translate  # type: ignore
        from argos_translate import translate as _at  # type: ignore
        installed = _at.get_installed_languages()
        src = next((l for l in installed if l.code == source), None)
        if src is not None:
            tgt = next((l for l in src.translations if l.to_lang.code == target), None)
            if tgt is not None:
                return tgt.translate(text)
    except Exception:
        pass
    return None


def _is_bad_output(text: str) -> bool:
    return text.strip().lower() in BAD_OUTPUTS


def lang_code(name: str) -> str:
    """Resolve a language name or code to a MyMemory code."""
    raw = name.strip()
    if raw in LANG_CODES.values():
        return raw  # already a code — keep its case ("zh-CN", not "zh-cn")
    lowered = raw.lower()
    if lowered in LANG_CODES:
        return LANG_CODES[lowered]
    return lowered


def _is_quota_warning(text: str) -> bool:
    return any(m in text.upper() for m in _QUOTA_MARKERS)


def translate_text(text: str, lang: str, source_lang: str = "en",
                   urlopen=None) -> dict:
    """Translate *text* to *lang* via MyMemory.

    ``urlopen`` is injectable for tests. Returns the dict shape
    above; ``translated`` is None and ``error`` is set whenever
    no real translation came back.

    Phase 2 order: (1) offline phrasebook / argos-translate,
    (2) MyMemory. A MyMemory reply that is a known-bad output
    (e.g. "testvalue") or a quota warning is rejected — Salvino
    falls back to the offline path, and if that has nothing,
    says honestly it cannot translate right now. "testvalue"
    is never presented as a translation.
    """
    target = lang_code(lang)
    source = lang_code(source_lang)
    # (1) Offline first — common phrases never need the network.
    # Skipped when a urlopen is explicitly injected: tests pass a
    # fake urlopen to exercise the MyMemory path, and the offline
    # answer would mask it. In production urlopen is None.
    if urlopen is None:
        offline = local_translate(text, lang, source_lang=source_lang)
        if offline:
            return {"original": text, "language": lang, "source_lang": source_lang,
                    "translated": offline, "source": "Offline phrasebook",
                    "error": ""}
    params = {"q": text, "langpair": f"{source}|{target}"}
    email = os.environ.get("MYMEMORY_EMAIL", "").strip()
    if email:
        params["de"] = email
    url = MYMEMORY_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "Salvino/1.0"})
    opener = urlopen or urllib.request.urlopen
    try:
        with opener(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"original": text, "language": lang, "source_lang": source_lang,
                "translated": None, "source": "MyMemory",
                "error": f"Translation service error: HTTP {exc.code}."}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"original": text, "language": lang, "source_lang": source_lang,
                "translated": None, "source": "MyMemory",
                "error": f"Translation service unreachable: {exc}."}
    except ValueError as exc:
        return {"original": text, "language": lang, "source_lang": source_lang,
                "translated": None, "source": "MyMemory",
                "error": f"Bad translation reply: {exc}."}

    translated = ((data.get("responseData") or {}).get("translatedText") or "").strip()
    status = data.get("responseStatus")
    if not translated or status not in (200, "200"):
        return {"original": text, "language": lang, "source_lang": source_lang,
                "translated": None, "source": "MyMemory",
                "error": "Translation service returned no translation."}
    if _is_quota_warning(translated):
        return {"original": text, "language": lang, "source_lang": source_lang,
                "translated": None, "source": "MyMemory",
                "error": "MyMemory free quota exhausted for today — try again "
                         "tomorrow, or set MYMEMORY_EMAIL for a higher quota."}
    if translated.upper().startswith("QUERY LENGTH"):
        return {"original": text, "language": lang, "source_lang": source_lang,
                "translated": None, "source": "MyMemory",
                "error": "Text too long for the free translation tier."}
    if _is_bad_output(translated):
        # MyMemory's own memory returned a placeholder (e.g.
        # "testvalue" for "hello"). Never present it. The offline
        # path was already tried above and had nothing, so be honest.
        return {"original": text, "language": lang, "source_lang": source_lang,
                "translated": None, "source": "MyMemory",
                "error": "MyMemory returned a bad entry for this word "
                         "('testvalue') — I can't trust that translation. "
                         "Try a fuller sentence instead of one word."}
    return {"original": text, "language": lang, "source_lang": source_lang,
            "translated": translated, "source": "MyMemory", "error": ""}
