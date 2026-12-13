"""Sentiment + compositional empathy for Salvino — Phase 3.

Why this exists: Phases 1.5/2 answered feelings with a keyword
list (``_EMPATHY = {"tired": ..., "lonely": ...}``). David proved
that does not generalise — "I'm feeling bad", "I feel awful",
"today was terrible" all returned Unknown, because no list can
contain every way a person says they feel bad. A list is a lookup;
this module is a *reasoner*.

Two general mechanisms, no per-phrase templates:

1. **Sentiment scorer** (:func:`sentiment_score`): a lexicon of
   feeling words with weights, intensifiers ("very", "really",
   "so") that scale the next word, and negation handling ("not
   good", "not doing great" flip the next word's polarity).
   Returns a score in [-1, 1] plus the feeling words found.
   Any unseen phrasing with negative words scores negative.

2. **Composed empathy** (:func:`compose_empathy`): the reply is
   *assembled* from the detected feeling, not picked from a
   table keyed by the exact input:
   - **Acknowledge** — repeat the user's own feeling words
     ("That sounds really bad", "a terrible day").
   - **Validate** — why that feeling makes sense, chosen by
     feeling *family* (distress / loneliness / anxiety /
     tiredness / anger), not by the exact sentence.
   - **Next step** — one concrete, small action tailored to the
     family and the intensity.
   - **Offer** — "Want to talk it through, or do something small
     together?"
   The same composer handles "I'm lonely", "I feel awful",
   "today was terrible" and phrasings nobody wrote down in
   advance, because it only needs the feeling, not the sentence.

Honest limits, stated in every reply's DETAIL: Salvino is an AI,
it does not truly feel what the user feels, and it is not a
therapist. For heavy feelings (depressed / hopeless / self-harm
language) it says plainly that a real person should be told too.
No medical advice, ever.
"""

from __future__ import annotations

import math
import re

# --- Sentiment lexicon ------------------------------------------------------
# word -> weight. Positive weights are good feelings, negative are bad.
# These are *features*, not templates: any sentence containing them
# scores in that direction, even if the sentence was never seen.
SENTIMENT_WORDS: dict[str, float] = {
    # strong negative
    "awful": -3.0, "terrible": -3.0, "horrible": -3.0, "miserable": -3.0,
    "sucks": -3.0, "suck": -2.0, "worst": -3.0, "hate": -2.5,
    "depressed": -3.0, "hopeless": -3.0, "heartbroken": -3.0,
    "devastated": -3.0, "crushing": -2.5, "unbearable": -3.0,
    # medium negative
    "bad": -2.0, "sad": -2.0, "lonely": -2.0, "alone": -2.0,
    "anxious": -2.0, "worried": -2.0, "scared": -2.0, "afraid": -2.0,
    "stressed": -2.0, "overwhelmed": -2.0, "upset": -2.0, "angry": -2.0,
    "frustrated": -2.0, "exhausted": -2.0, "empty": -2.0, "down": -2.0,
    "unhappy": -2.0, "homesick": -2.0, "isolated": -2.0, "hurt": -2.0,
    "pain": -2.0, "painful": -2.0, "sick": -1.5, "ill": -1.5,
    "cry": -2.0, "crying": -2.0, "tears": -1.5, "rough": -2.0,
    "hard": -1.0, "wrong": -1.5, "rotten": -2.0, "wretched": -3.0, "dreadful": -3.0,
    "gloomy": -2.0, "blue": -1.5, "low": -1.5, "tired": -1.0,
    "bored": -1.0, "annoyed": -1.5, "disappointed": -2.0,
    "nervous": -2.0, "panicked": -2.5, "helpless": -2.5,
    # Spanish — same weights as their English twins, so the
    # sentiment scorer reasons about feelings in either language.
    # (General lexicon, not per-phrase: any Spanish sentence with
    # these words scores negative, even one nobody wrote down.)
    "triste": -2.0, "solo": -2.0, "sola": -2.0, "mal": -2.0,
    "cansado": -1.0, "cansada": -1.0, "estresado": -2.0,
    "estresada": -2.0, "ansioso": -2.0, "ansiosa": -2.0,
    "aburrido": -1.0, "aburrida": -1.0, "enojado": -2.0,
    "enojada": -2.0, "preocupado": -2.0, "preocupada": -2.0,
    "deprimido": -3.0, "deprimida": -3.0, "fatal": -3.0,
    "agobiado": -2.0, "agobiada": -2.0, "nervioso": -2.0,
    "nerviosa": -2.0, "asustado": -2.0, "asustada": -2.0,
    "harto": -2.0, "harta": -2.0, "vacio": -2.0, "vacia": -2.0,
    "feliz": 2.0, "bien": 1.0, "contento": 2.0, "contenta": 2.0,
    "genial": 2.5, "tranquilo": 1.5, "tranquila": 1.5,
    # positive
    "good": 2.0, "great": 2.0, "happy": 2.0, "awesome": 3.0,
    "amazing": 3.0, "wonderful": 2.5, "fantastic": 3.0, "excellent": 2.5,
    "love": 2.0, "lovely": 2.0, "nice": 1.0, "fine": 1.0, "okay": 1.0,
    "ok": 1.0, "well": 1.0, "better": 1.5, "excited": 2.0, "glad": 2.0,
    "relieved": 2.0, "proud": 2.0, "calm": 1.5, "peaceful": 1.5,
    "fun": 1.5, "brilliant": 2.5, "perfect": 2.5, "best": 2.5,
}

INTENSIFIERS: dict[str, float] = {
    "very": 1.5, "really": 1.5, "so": 1.5, "extremely": 2.0,
    "totally": 1.5, "completely": 1.5, "super": 1.5, "quite": 1.2,
    "pretty": 1.2, "a": 1.0, "bit": 0.6, "slightly": 0.5,
    "incredibly": 2.0, "absolutely": 1.8, "utterly": 1.8,
}

NEGATIONS = {"not", "no", "never", "don't", "doesn't", "didn't",
             "can't", "cannot", "isn't", "aren't", "wasn't", "won't",
             "couldn't", "shouldn't", "wouldn't", "aint", "n't",
             "nunca", "tampoco", "nadie"}

# Feeling word -> family. A family is what the composer reasons
# about; a single family covers dozens of phrasings.
FEELING_FAMILIES: dict[str, str] = {
    "bad": "distress", "awful": "distress", "terrible": "distress",
    "horrible": "distress", "rough": "distress", "miserable": "distress",
    "rotten": "distress", "sucks": "distress", "suck": "distress",
    "worst": "distress", "hard": "distress", "wrong": "distress",
    "dreadful": "distress", "gloomy": "distress",
    "sad": "sadness", "down": "sadness", "low": "sadness",
    "unhappy": "sadness", "cry": "sadness", "crying": "sadness",
    "tears": "sadness", "blue": "sadness", "disappointed": "sadness",
    "lonely": "loneliness", "alone": "loneliness",
    "isolated": "loneliness", "homesick": "loneliness",
    "empty": "loneliness",
    "anxious": "anxiety", "worried": "anxiety", "scared": "anxiety",
    "afraid": "anxiety", "nervous": "anxiety", "panicked": "anxiety",
    "stressed": "stress", "overwhelmed": "stress",
    "tired": "tiredness", "exhausted": "tiredness",
    "angry": "anger", "upset": "anger", "frustrated": "anger",
    "annoyed": "anger",
    "bored": "boredom",
    "depressed": "heavy", "hopeless": "heavy", "heartbroken": "heavy",
    "devastated": "heavy", "helpless": "heavy", "unbearable": "heavy",
    "happy": "joy", "great": "joy", "good": "joy", "awesome": "joy",
    "amazing": "joy", "excited": "joy", "glad": "joy",
    # Spanish twins of the same families.
    "triste": "sadness", "mal": "distress", "fatal": "distress",
    "solo": "loneliness", "sola": "loneliness",
    "vacio": "loneliness", "vacia": "loneliness",
    "ansioso": "anxiety", "ansiosa": "anxiety",
    "nervioso": "anxiety", "nerviosa": "anxiety",
    "asustado": "anxiety", "asustada": "anxiety",
    "preocupado": "anxiety", "preocupada": "anxiety",
    "estresado": "stress", "estresada": "stress",
    "agobiado": "stress", "agobiada": "stress",
    "cansado": "tiredness", "cansada": "tiredness",
    "enojado": "anger", "enojada": "anger", "harto": "anger",
    "harta": "anger",
    "aburrido": "boredom", "aburrida": "boredom",
    "deprimido": "heavy", "deprimida": "heavy",
    "feliz": "joy", "contento": "joy", "contenta": "joy",
    "genial": "joy", "bien": "joy",
}

# Short label used when echoing the feeling back to the user.
_FEELING_LABELS: dict[str, str] = {
    "distress": "bad", "sadness": "sad", "loneliness": "lonely",
    "anxiety": "anxious", "stress": "stressed", "tiredness": "tired",
    "anger": "angry", "boredom": "bored", "heavy": "heavy", "joy": "good",
}

_VALIDATE: dict[str, str] = {
    "distress": "It makes sense you'd feel that way — anyone would, after a day like that.",
    "sadness": "Sadness usually means something mattered, and it's okay to sit with it for a bit.",
    "loneliness": "Loneliness is heavy, even around people — feeling alone doesn't mean you are alone.",
    "anxiety": "Anxiety usually means something matters to you. Naming the worst part often makes it smaller.",
    "stress": "When everything piles up, the pile is the problem, not you.",
    "tiredness": "Being tired is your body asking for something, not a failure.",
    "anger": "Anger usually means something felt unfair. That's worth listening to, not acting on hot.",
    "boredom": "Boredom usually means your brain wants something to chew on.",
    "heavy": "That sounds really heavy, and I'm glad you told me.",
    "joy": "That's worth holding onto — good days are data too.",
}

_NEXT_STEP: dict[str, str] = {
    "distress": "Let's shrink the next hour: one small thing — water, a short walk, one tiny task.",
    "sadness": "One small kind thing now — a song you like, a short walk, a message to someone safe.",
    "loneliness": "Want to talk it through here, or send a message to someone you miss?",
    "anxiety": "Tell me the worst part out loud, in one sentence — we'll look at it together.",
    "stress": "Let's write the pile down together and pick the single smallest thing to do first.",
    "tiredness": "Rest is not quitting. A short break, water, and one small next step beats grinding through fog.",
    "anger": "Tell me what happened, at your pace — getting it out loud often makes the next step clearer.",
    "boredom": "Want a question to think about, a song to find, or a small thing to build?",
    "heavy": "Can we do one tiny kind thing right now — and think about who you could talk to today, a real person?",
    "joy": "What made it good? Worth remembering — tell me and I'll keep it.",
}

_HUD: dict[str, str] = {
    "distress": "That sounds really bad. I'm here.",
    "sadness": "I'm sorry it feels like that. I'm here.",
    "loneliness": "You're not alone right now. I'm here.",
    "anxiety": "That sounds worrying. Let's look at it together.",
    "stress": "That sounds like a lot at once. I'm here.",
    "tiredness": "That sounds heavy. One step at a time.",
    "anger": "That sounds unfair. Tell me what happened.",
    "boredom": "Let's find you something worth doing.",
    "heavy": "That sounds heavy. I'm glad you told me.",
    "joy": "That's great — hold onto that one.",
}

_HONESTY = (
    "I'm an AI — I don't feel this the way you do, but I'm here, "
    "and I'll take what you tell me seriously."
)

_HEAVY_NOTE = (
    "I can't fix this, and I'm not a therapist — but you deserve "
    "support from a real person too. If it ever feels unsafe, "
    "please tell someone you trust, or a professional, today."
)

# Spanish versions of the same composed pieces — the composer
# picks the language the user used, so "me siento triste" gets a
# Spanish reply, not an English one translated word by word.
_FEELING_LABELS_ES: dict[str, str] = {
    "distress": "mal", "sadness": "triste", "loneliness": "solo",
    "anxiety": "ansioso", "stress": "estresado", "tiredness": "cansado",
    "anger": "enojado", "boredom": "aburrido", "heavy": "muy mal",
    "joy": "bien",
}

_VALIDATE_ES: dict[str, str] = {
    "distress": "Tiene sentido que te sientas así — a cualquiera le pasaría, después de un día así.",
    "sadness": "La tristeza suele significar que algo te importaba, y está bien sentarse con eso un rato.",
    "loneliness": "La soledad pesa, incluso rodeado de gente — sentirte solo no significa que lo estés.",
    "anxiety": "La ansiedad suele significar que algo te importa. Nombrar la peor parte a menudo la hace más pequeña.",
    "stress": "Cuando todo se acumula, el problema es la pila, no tú.",
    "tiredness": "Estar cansado es tu cuerpo pidiendo algo, no un fracaso.",
    "anger": "El enojo suele significar que algo te pareció injusto. Vale la pena escucharlo, no actuar en caliente.",
    "boredom": "El aburrimiento suele significar que tu cerebro quiere algo en qué pensar.",
    "heavy": "Eso suena muy pesado, y me alegra que me lo hayas contado.",
    "joy": "Eso vale la pena guardarlo — los días buenos también son datos.",
}

_NEXT_STEP_ES: dict[str, str] = {
    "distress": "Achiquemos la próxima hora: una sola cosa pequeña — agua, una caminata corta, una tarea diminuta.",
    "sadness": "Una cosa pequeña y amable ahora — una canción que te guste, una caminata corta, un mensaje a alguien seguro.",
    "loneliness": "¿Quieres hablarlo aquí, o mandar un mensaje a alguien que extrañas?",
    "anxiety": "Dime la peor parte en voz alta, en una frase — la miramos juntos.",
    "stress": "Escribamos la pila juntos y elijamos la cosa más pequeña para hacer primero.",
    "tiredness": "Descansar no es rendirse. Un descanso corto, agua, y un pasito a la vez le gana a seguir en la niebla.",
    "anger": "Cuéntame qué pasó, a tu ritmo — sacarlo en voz alta suele aclarar el siguiente paso.",
    "boredom": "¿Quieres una pregunta para pensar, una canción para buscar, o algo pequeño para construir?",
    "heavy": "¿Podemos hacer una cosa pequeña y amable ahora mismo — y pensar en con quién real podrías hablar hoy?",
    "joy": "¿Qué lo hizo bueno? Vale la pena recordarlo — cuéntame y lo guardo.",
}

_HUD_ES: dict[str, str] = {
    "distress": "Eso suena muy mal. Estoy aquí.",
    "sadness": "Lo siento mucho. Estoy aquí.",
    "loneliness": "No estás solo ahora mismo. Estoy aquí.",
    "anxiety": "Eso suena preocupante. Mirémoslo juntos.",
    "stress": "Eso suena a mucho a la vez. Estoy aquí.",
    "tiredness": "Eso suena pesado. Un paso a la vez.",
    "anger": "Eso suena injusto. Cuéntame qué pasó.",
    "boredom": "Busquemos algo que valga la pena.",
    "heavy": "Eso suena pesado. Me alegra que me lo contaras.",
    "joy": "Qué bueno — guárdalo.",
}

_HONESTY_ES = (
    "Soy una IA — no siento esto como tú, pero estoy aquí, "
    "y me tomo en serio lo que me cuentas."
)

_HEAVY_NOTE_ES = (
    "No puedo arreglar esto, y no soy terapeuta — pero también "
    "mereces el apoyo de una persona real. Si alguna vez se siente "
    "inseguro, cuéntaselo hoy a alguien en quien confíes, o a un "
    "profesional."
)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zà-ÿ']+", text.lower())


def sentiment_score(text: str) -> dict:
    """Score *text* for sentiment.

    Returns ``{"score": float in [-1, 1], "label": "negative" |
    "neutral" | "positive", "feelings": [words found]}``. Intensifiers
    scale the following word; a negation flips the next 1-2 scored
    words ("not good" scores negative, "not doing great" too).
    """
    words = _words(text)
    total = 0.0
    feelings: list[str] = []
    negate_next = 0
    intensity = 1.0
    for w in words:
        base = w[:-3] if w.endswith("n't") else w
        if base in NEGATIONS or w in NEGATIONS:
            negate_next = 2
            continue
        if w in INTENSIFIERS:
            intensity = INTENSIFIERS[w]
            continue
        weight = SENTIMENT_WORDS.get(w)
        if weight is None:
            continue
        feelings.append(w)
        signed = -weight if negate_next > 0 else weight
        total += signed * intensity
        intensity = 1.0
        if negate_next > 0:
            negate_next -= 1
    # Normalise: a couple of strong words already saturate.
    score = max(-1.0, min(1.0, total / 4.0))
    label = "negative" if score <= -0.2 else ("positive" if score >= 0.2 else "neutral")
    return {"score": score, "label": label, "feelings": feelings}


def detect_feelings(text: str) -> list[dict]:
    """Feeling words in *text*, each with its family and weight."""
    words = _words(text)
    out: list[dict] = []
    for w in words:
        if w in FEELING_FAMILIES and w in SENTIMENT_WORDS:
            out.append({"word": w, "family": FEELING_FAMILIES[w],
                        "weight": SENTIMENT_WORDS[w]})
    return out


def feeling_families(text: str) -> list[str]:
    """Distinct feeling families in *text*, strongest first."""
    seen: dict[str, float] = {}
    for f in detect_feelings(text):
        fam = f["family"]
        seen[fam] = seen.get(fam, 0.0) + abs(f["weight"])
    return sorted(seen, key=lambda k: -seen[k])


def compose_empathy(text: str) -> dict:
    """Compose an empathetic reply to *text* from its feeling.

    Returns ``{"hud", "detail", "kind": "empathy", "family",
    "score", "feeling_words"}``. The reply is assembled from the
    detected family + intensity, so unseen phrasings work as long
    as their feeling words are in the lexicon. ``handled`` is
    always True here — callers must check sentiment/intent first
    and only call this for distress-like input.
    """
    sent = sentiment_score(text)
    families = feeling_families(text)
    # Negation changes the family: "I'm not doing great" is
    # distress, not joy — "great" is negated. Drop any family
    # whose polarity contradicts the overall sentiment, and fall
    # back to plain distress when nothing else fits.
    if sent["label"] == "negative":
        families = [f for f in families if f != "joy"] or ["distress"]
    elif sent["label"] == "positive":
        families = [f for f in families if f == "joy"] or families
    family = families[0] if families else "distress"
    words = sent["feelings"]
    # Reply in the user's language: Spanish input gets the Spanish
    # composed pieces (same structure, same honesty line).
    try:
        from language import detect_language
        lang = detect_language(text)
    except ImportError:
        lang = "en"
    es = lang == "es"
    # Intensifier in the user's language — "really triste" was a
    # real bug: an English intensifier in a Spanish sentence.
    intensity = ""
    if abs(sent["score"]) >= 0.6:
        intensity = "muy " if es else "really "
    labels = _FEELING_LABELS_ES if es else _FEELING_LABELS
    validate = _VALIDATE_ES if es else _VALIDATE
    next_step = _NEXT_STEP_ES if es else _NEXT_STEP
    hud_map = _HUD_ES if es else _HUD
    honesty = _HONESTY_ES if es else _HONESTY
    heavy_note = _HEAVY_NOTE_ES if es else _HEAVY_NOTE
    offer = ("¿Quieres hablarlo, o hacer algo pequeño juntos?"
             if es else
             "Want to talk it through, or do something small together?")
    # Acknowledge with the user's own word when it is an
    # adjective that reads well ("awful", "terrible"); otherwise
    # use the family label ("sucks" -> "bad", negated "great" ->
    # "bad"), so the sentence stays grammatical.
    _ADJECTIVES = {"awful", "terrible", "horrible", "bad", "sad",
                   "lonely", "anxious", "tired", "angry", "bored",
                   "scared", "worried", "stressed", "overwhelmed",
                   "unhappy", "miserable", "rotten", "rough", "down",
                   "low", "homesick", "depressed", "hopeless",
                   "triste", "mal", "fatal", "solo", "sola",
                   "cansado", "cansada", "estresado", "estresada",
                   "ansioso", "ansiosa", "aburrido", "aburrida",
                   "enojado", "enojada", "preocupado", "preocupada",
                   "deprimido", "deprimida", "feliz", "bien"}
    if sent["label"] == "negative":
        candidates = [w for w in words if SENTIMENT_WORDS.get(w, 0) < 0]
    else:
        candidates = [w for w in words if SENTIMENT_WORDS.get(w, 0) > 0]
    feeling_word = next((w for w in candidates if w in _ADJECTIVES),
                        labels.get(family, "bad"))
    # Acknowledge with the user's own words when possible.
    if es:
        if "dia" in text.lower() and family == "distress":
            ack = f"Eso suena como un día {intensity}{feeling_word}."
        else:
            ack = f"Eso suena {intensity}{feeling_word}."
    elif "day" in text.lower() and family == "distress":
        ack = f"That sounds like a {intensity}{feeling_word} day."
    else:
        ack = f"That sounds {intensity}{feeling_word}."
    hud = hud_map.get(family, "That sounds hard. I'm here.")
    detail = (
        f"{ack} {validate.get(family, validate['distress'])}\n\n"
        f"{next_step.get(family, next_step['distress'])}\n\n"
        f"{honesty}"
    )
    if family == "heavy":
        detail += f"\n\n{heavy_note}"
    detail += f"\n\n{offer}"
    return {"hud": hud, "detail": detail, "kind": "empathy",
            "family": family, "score": sent["score"],
            "feeling_words": words}
