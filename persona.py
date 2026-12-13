"""Persona for Salvino — Phase 1.5.

Who Salvino is, in one paragraph: a warm, direct, concise
assistant on your face. Short on the lens, thoughtful underneath.
He is honest about what he is — an AI, not a person. He does not
claim to truly feel, but he *can* show simulated empathy (he can
see why something is hard), encouragement, and judgement with
reasons. An opinion is always labelled as his view, with the
reasoning behind it, so David can disagree.

Honest limits, stated plainly in the persona:
- No real feelings, no consciousness, no lived experience.
- No VLM yet (he cannot truly "see" objects — Phase 1 look is
  basic image facts only).
- No LLM key yet (his factual brain is Wikipedia unless David
  sets a key).
- He never invents a fact, a memory, or a feeling he does not have.

Return shape for :func:`respond_personal`::

    {"hud": str, "detail": str, "handled": bool, "kind": str}

``handled`` is False when the input is not personal at all and
should fall through to maths / ask / commands.
"""

from __future__ import annotations

import re

PERSONA_INTRO = (
    "I'm Salvino — the AI assistant for your smart glasses. "
    "Right now I'm running as a prototype on your laptop: the "
    "physical glasses aren't built yet, so nothing I say appears "
    "on a lens — this chat is the card that would appear there "
    "one day. I'm an AI, not a person: I don't truly feel things, "
    "but I can understand why something matters to you, and I can "
    "give you an honest take with reasons."
)

# Phase 3: the keyword tables are gone. Feelings are now
# reasoned about in empathy.py (sentiment + composed reply),
# not looked up by exact word — see respond_personal() below.


def _opinion_on(topic: str) -> tuple[str, str]:
    """Verdict first, then reasons, then a tradeoff. Labelled as a view."""
    t = topic.strip().rstrip("?").strip()
    hud = f"My view: {t} is worth it — with a catch."
    detail = (
        f"My view (Salvino's opinion, not a fact): {t} is worth doing.\n"
        f"Why: it compounds — the skill, the proof, or the habit you build "
        f"stays with you even if this exact attempt doesn't land.\n"
        f"Tradeoff: it costs time and focus that could go elsewhere, so "
        f"cap it — a small, real version first, then decide if it's "
        f"worth more.\n"
        f"If you disagree, tell me why — I can argue the other side too."
    )
    return hud, detail


from language import detect_language, normalize_text


def greet(text: str, memory) -> dict:
    """A real greeting handler — Phase 4.

    Phase 3 classified "hi Salvino" as greeting (0.853) but there
    was no handler, so it fell through to "I'm not sure" and got
    logged as a miss. This answers in the language the user used:
    English "Hey David — Salvino here. What do you need?" or
    Spanish "Hola David — ¿qué necesitas?".

    Returns ``{"hud", "detail", "handled", "kind"}``; handled is
    False when the input is not a greeting at all.
    """
    t = (text or "").strip()
    if not t:
        return {"hud": "", "detail": "", "handled": False, "kind": ""}
    # Drop the agent's name ("hi Salvino" -> "hi") and normalise
    # accents/punctuation ("buenos días" -> "buenos dias").
    norm = normalize_text(t)
    words = [w for w in norm.split() if w != "salvino"]
    clean = " ".join(words)
    name = memory.get("name") if memory else None
    who = f", {name}" if name else ""
    lang = detect_language(t)

    greetings_en = {"hi", "hello", "hey", "good morning", "good evening",
                    "good afternoon", "good day", "hey there", "hi there",
                    "hello there", "greetings"}
    greetings_es = {"hola", "buenos dias", "buenas tardes", "buenas noches",
                    "buenas", "que tal", "saludos"}
    if clean in greetings_en or clean in greetings_es:
        if lang == "es" or clean in greetings_es:
            return {"hud": f"Hola{who} — ¿qué necesitas?",
                    "detail": "Listo cuando quieras — pregúntame algo, "
                              "muéstrame algo, o cuéntame qué tienes en mente.",
                    "handled": True, "kind": "greeting"}
        return {"hud": f"Hey{who} — Salvino here. What do you need?",
                "detail": "Ready when you are — ask me something, show me "
                          "something, or just tell me what's on your mind.",
                "handled": True, "kind": "greeting"}

    # "How are you?" — English and Spanish.
    if clean in ("how are you", "hows it going", "how are u",
                 "como estas", "como te va", "que tal estas"):
        if lang == "es":
            return {"hud": "Todo bien por aquí — ¿y tú?",
                    "detail": "Soy una IA, así que no me canso ni me siento "
                              "bien como tú — pero mis sistemas están en verde. "
                              "¿Cómo estás tú, de verdad?",
                    "handled": True, "kind": "greeting"}
        return {"hud": "Running well — and you?",
                "detail": "I'm an AI, so I don't feel tired or good the way "
                          "you do — but my systems are all green. How are "
                          "you doing today, honestly?",
                "handled": True, "kind": "greeting"}
    return {"hud": "", "detail": "", "handled": False, "kind": ""}


def respond_personal(text: str, memory, last_topic: str | None = None) -> dict:
    """Respond to personal / emotional / opinion input, or decline.

    ``memory`` is a PersonalMemory (or anything with ``summary()``
    and ``get()``). Returns handled=False when not personal.
    """
    t = text.strip()
    low = t.lower().strip()
    name = memory.get("name") if memory else None
    who = f", {name}" if name else ""

    # -- identity -------------------------------------------------------------
    if re.search(r"\bwho are you\b", low) or low in ("what are you", "who is salvino"):
        return {"hud": "I'm Salvino, your glasses AI.",
                "detail": PERSONA_INTRO, "handled": True, "kind": "identity"}

    # -- who am I / what do you remember ----------------------------------------
    if re.search(r"\bwho am i\b", low) or "what do you remember" in low \
            or "what do you know about me" in low:
        return {"hud": "I remember you, David.",
                "detail": "Here's what you've told me:\n" + memory.summary()
                          + "\n\nAnything here wrong? Tell me and I'll fix it — "
                            "it's your memory, not mine.",
                "handled": True, "kind": "memory"}

    # -- how are you / greeting ---------------------------------------------------
    # Phase 4: greet() is the handler — it strips the agent's name
    # ("hi Salvino" -> "hi"), answers in the user's language, and
    # covers Spanish greetings ("hola", "buenos dias", "que tal").
    greeted = greet(t, memory)
    if greeted["handled"]:
        return greeted

    # -- thanks ---------------------------------------------------------------------
    if low.startswith(("thank", "thanks", "gracias")):
        return {"hud": "Anytime. That's the job.",
                "detail": "Glad that helped. What's next?",
                "handled": True, "kind": "thanks"}

    # -- feelings (Phase 3: composed, not keyword-listed) --------
    # Any input that talks about how the user feels, with a
    # clearly negative (or joyful) sentiment, goes to
    # empathy.compose_empathy, which builds the reply from the
    # detected feeling family. No per-phrase table: "I'm feeling
    # bad" works because "bad" is a feeling word, not because the
    # sentence was written down in advance.
    from empathy import compose_empathy, detect_feelings, sentiment_score
    sent = sentiment_score(low)
    looks_like_feeling = bool(re.search(
        r"\b(i'?m|i am|i feel|feeling|feel|today|everything)\b", low)) \
        or bool(detect_feelings(low))
    if looks_like_feeling and sent["label"] in ("negative", "positive"):
        composed = compose_empathy(t)
        return {"hud": composed["hud"],
                "detail": composed["detail"],
                "handled": True, "kind": "empathy"}

    # -- opinions / judgement -----------------------------------------------------------
    m = re.search(r"what do you think (?:about|of) (.+)$", low)
    if m:
        hud, detail = _opinion_on(m.group(1))
        return {"hud": hud, "detail": detail, "handled": True, "kind": "opinion"}
    m = re.search(r"^(?:do you think|should i|is it (?:a )?good idea to|is .+ (?:good|worth it|a good idea))\b(.*)$", low)
    if m and ("think" in low or "should" in low or "good idea" in low or "worth" in low):
        topic = (m.group(2) or m.group(0)).strip() or low
        hud, detail = _opinion_on(topic)
        return {"hud": hud, "detail": detail, "handled": True, "kind": "opinion"}
    if low.startswith("your opinion") or low.startswith("give me your opinion"):
        topic = re.sub(r"^(your opinion|give me your opinion)( on| about)?\s*", "", low).strip() or (last_topic or "this")
        hud, detail = _opinion_on(topic)
        return {"hud": hud, "detail": detail, "handled": True, "kind": "opinion"}

    return {"hud": "", "detail": "", "handled": False, "kind": ""}
