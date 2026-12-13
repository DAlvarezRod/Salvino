"""Spelling tolerance for Salvino — Phase 1.5.

Concept: a glasses assistant hears (or reads) imperfect input all
day — typos on a tiny keyboard, speech-to-text slips, a tired
user at 1am. It must still understand, and it must say when it
guessed. So spelling is a separate, testable step *before* the
brain: correct the words, remember what was changed, and show the
correction instead of silently changing the meaning.

Two layers:
1. :func:`correct_command` — the first word of a command. Uses
   edit distance (Levenshtein) + difflib ratio with a low cutoff,
   so ``photot``, ``lok`` and ``trnaslate`` still map to a real
   command. A correction is only accepted when it is close
   (distance <= 2 for short words, ratio >= 0.6) — a wild guess
   is worse than asking.
2. :func:`correct_text` — words inside a question. Corrects a
   word only when a vocabulary word is clearly close (distance
   <= 2 or ratio >= 0.8). Proper nouns (``David``, ``Salvino``)
   and short words are never "corrected". If nothing is close,
   the word is left alone and the brain tries the original.

Optional: if ``pyspellchecker`` is installed it is used first
(``SpellChecker``); otherwise the built-in difflib/Levenshtein
corrector below is used. No network, no key, no new hard
dependency — the built-in path is the default.
"""

from __future__ import annotations

import difflib
import re

# --- Vocabulary -----------------------------------------------------------
# Common English words + Salvino domain words (science, maths, the
# agent's own commands). A misspelled word is corrected toward the
# closest word in this list. Keep it honest: a word NOT in the list
# is left alone, never forced into a wrong correction.
COMMON_WORDS = """
the of and a to in is you that it he was for on are as with his they i at be
this have from or one had by word but not what all were we when your can said
there use an each which she do how their if will up other about out many then
them these so some her would make like him into time has look two more write
go see number no way could people my than first water been call who oil its
now find long down day did get come made may part over new sound take only
little work know place year live me back give most very after thing our just
name good sentence man think say great where help through much before line
right too mean old any same tell boy follow came want show also around form
three small set put end does another well large must big even such because
turn here why ask went men read need land different home us move try kind
hand picture again change off play spell air away animal house point page
letter mother answer found study still learn should world high every near add
food between own below country plant last school father keep tree never start
city earth eye light thought head under story saw left few while along might
close something seem next hard open example begin life always those both paper
together got group often run dog horse cat bird fish car train book red blue
green black white yellow orange purple pink brown door window table chair
house morning night today tomorrow yesterday week month summer winter spring
autumn happy sad tired stressed anxious excited worried hungry thirsty sleep
work school university exam study homework teacher student friend family
mother father brother sister love like hate want need feel think know
remember forget understand explain describe tell show give take make do
question answer problem solution equation derivative integral limit matrix
photosynthesis biology chemistry physics mathematics science history geography
language english spanish french german italian portuguese japanese chinese
music movie book film song dance sport football tennis running swimming
computer phone internet website email message call video photo camera record
translate hello goodbye thanks please sorry yes no maybe really actually
""".split()

DOMAIN_WORDS = """
photosynthesis chlorophyll plant sunlight oxygen carbon dioxide glucose
derivative integral equation quadratic cubic polynomial function variable
matrix determinant inverse transpose eigenvalue vector calculus algebra
geometry trigonometry logarithm exponential sine cosine tangent limit
newton einstein curie darwin mendel galileo kepler copernicus tesla
salvino david casper jarvis edith vision paladin glasses lens waveguide
microled camera microphone speaker battery photo video record listen
translate ask look help time clear exit quit close bye goodbye
""".split()

VOCABULARY = sorted(set(COMMON_WORDS + DOMAIN_WORDS))

# Spanish words David may type (he is Colombian, Spanish is his
# first language) mapped to their English equivalent. This is NOT
# a typo: "fotosintesis" is the correct Spanish spelling of
# photosynthesis. The brain tries the English word on English
# Wikipedia first; Spanish Wikipedia is a second source (see
# llm.py). Only common science / everyday cognates are listed —
# anything else is left alone, never forced.
SPANISH_TO_ENGLISH = {
    "fotosintesis": "photosynthesis",
    "fotosíntesis": "photosynthesis",
    "velocidad": "velocity",
    "aceleracion": "acceleration",
    "aceleración": "acceleration",
    "fuerza": "force",
    "energia": "energy",
    "energía": "energy",
    "gravedad": "gravity",
    "matematicas": "mathematics",
    "matemáticas": "mathematics",
    "quimica": "chemistry",
    "química": "chemistry",
    "fisica": "physics",
    "física": "physics",
    "biologia": "biology",
    "biología": "biology",
    "historia": "history",
    "geografia": "geography",
    "geografía": "geography",
    "computadora": "computer",
    "ordenador": "computer",
    "telefono": "telephone",
    "teléfono": "telephone",
    "libro": "book",
    "cancion": "song",
    "canción": "song",
    "pelicula": "movie",
    "película": "movie",
    "perro": "dog",
    "gato": "cat",
    "casa": "house",
    "escuela": "school",
    "universidad": "university",
    "amigo": "friend",
    "familia": "family",
    "tiempo": "time",
    "agua": "water",
    "sol": "sun",
    "luna": "moon",
    "tierra": "earth",
    "mar": "sea",
    "montana": "mountain",
    "montaña": "mountain",
    "funciones": "functions",
    "funcion": "function",
    "función": "function",
}


def translate_spanish_word(word: str) -> str | None:
    """English equivalent of a Spanish word, or None."""
    return SPANISH_TO_ENGLISH.get(word.lower().strip("?.,!"))
KEEP_WORDS = {"david", "salvino", "casper", "jarvis", "edith", "paladin"}

# Hand-checked common slips where the generic corrector could
# hesitate — the map is honest: these are real misspellings.
KNOWN_MISSPELLINGS = {
    "fotosynthesis": "photosynthesis",
    "photosyntesis": "photosynthesis",
    "fotosyntsis": "photosynthesis",
    "fotosintesis": "photosynthesis",
    "fotosíntesis": "photosynthesis",
    "fotosintesis?": "photosynthesis",
    "fotography": "photography",
    "derivitive": "derivative",
    "derivitive": "derivative",
    "integal": "integral",
    "equasion": "equation",
    "quadratik": "quadratic",
    "matrx": "matrix",
    "traslate": "translate",
    "trnaslate": "translate",
    "transalte": "translate",
    "photot": "photo",
    "lok": "look",
    "hlep": "help",
    "recrod": "record",
    "listn": "listen",
    "batery": "battery",
}


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance (insert/delete/substitute = 1)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _spellchecker_correct(word: str) -> str | None:
    """Try pyspellchecker if installed; None if unavailable/no fix."""
    try:
        from spellchecker import SpellChecker  # type: ignore
    except ImportError:
        return None
    try:
        checker = SpellChecker()
        if word in checker:
            return None
        fix = checker.correction(word)
        return fix if fix and fix != word else None
    except Exception:
        return None


def correct_word(word: str) -> str | None:
    """Best correction for one lowercase word, or None if unsure.

    Returns None when the word is already in the vocabulary, is a
    kept name, or when no vocabulary word is close enough.

    Phase 2: long words get a wider edit-distance allowance.
    David's "fotosyntsis" is distance 4 from "photosynthesis"
    (ratio 0.80) — a strict dist<=2 rule can never fix it, so
    words >= 9 letters accept dist<=4 when ratio >= 0.75. A
    Spanish word is translated first, never "corrected" as a typo.
    """
    w = word.lower()
    if w in KEEP_WORDS or w in VOCABULARY:
        return None
    # Phase 4: correct Spanish is never a typo — "hola" is not
    # "help" and "que" is not "quit". (Accent-free compare, so
    # "qué" is guarded too.) See language.SPANISH_KEEP_WORDS.
    from language import SPANISH_KEEP_WORDS, strip_accents
    if strip_accents(w) in SPANISH_KEEP_WORDS:
        return None
    # Phase 3: feeling words are never "corrected" — "lonely" is a
    # real word (edit distance 2 from "only"), and changing it
    # destroys the feeling the user just expressed. The same guard
    # protects every word the sentiment lexicon knows.
    try:
        from empathy import FEELING_FAMILIES, SENTIMENT_WORDS
    except ImportError:
        pass
    else:
        if w in SENTIMENT_WORDS or w in FEELING_FAMILIES:
            return None
    # Spanish first: "fotosintesis" is correct Spanish, not a typo.
    spanish = translate_spanish_word(w)
    if spanish:
        return spanish
    if w in KNOWN_MISSPELLINGS:
        return KNOWN_MISSPELLINGS[w]
    fix = _spellchecker_correct(w)
    if fix:
        return fix
    best: str | None = None
    best_key: tuple[int, float] | None = None
    for cand in difflib.get_close_matches(w, VOCABULARY, n=5, cutoff=0.6):
        dist = levenshtein(w, cand)
        ratio = difflib.SequenceMatcher(None, w, cand).ratio()
        # Short words: strict (dist<=2, ratio>=0.75). Long words:
        # allow up to 4 edits when the ratio is still high — one
        # wrong letter per ~3 letters is still a clear match.
        ok = (dist <= 2 and ratio >= 0.75) or (
            len(w) >= 9 and dist <= 4 and ratio >= 0.75
        ) or (ratio >= 0.85 and dist <= 5)
        if ok:
            key = (dist, -ratio)
            if best_key is None or key < best_key:
                best, best_key = cand, key
    return best


def correct_text(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Correct the spelling in *text*.

    Returns ``(corrected_text, corrections)`` where corrections is
    a list of ``(original, fixed)`` pairs. Capitalised words are
    left alone (likely proper nouns); words shorter than 4 letters
    are left alone (``teh`` -> ``the`` is not worth the risk of
    changing meaning — the brain handles short words fine).
    """
    corrections: list[tuple[str, str]] = []

    def _fix(match: re.Match) -> str:
        word = match.group(0)
        if word[0].isupper() or len(word) < 4:
            return word
        fix = correct_word(word.lower())
        if fix:
            corrections.append((word, fix))
            return fix
        return word

    corrected = re.sub(r"[A-Za-zÀ-ÿ]+", _fix, text)
    return corrected, corrections


def correct_command(word: str, commands: list[str]) -> str | None:
    """Correct a mistyped command word, or None if unsure.

    Lower cutoff than the question corrector on purpose: a
    one-word command has little context, so "close enough" is
    better than "unknown". Accepts distance <= 2 or ratio >= 0.6.

    Phase 4: never corrects TO an exit command, and never
    "corrects" a Spanish word at all — "que" is distance 2 from
    "quit" and "hola" is close to "help", and both were real bugs
    that shut Salvino down or showed the wrong card.
    """
    w = word.lower().strip()
    if w in commands:
        return None
    from language import SPANISH_KEEP_WORDS, strip_accents
    if strip_accents(w) in SPANISH_KEEP_WORDS:
        return None
    if w in KNOWN_MISSPELLINGS:
        cand = KNOWN_MISSPELLINGS[w]
        if cand in commands and cand not in ("exit", "quit"):
            return cand
    best: str | None = None
    best_key: tuple[int, float] | None = None
    candidates = [c for c in commands if c not in ("exit", "quit")]
    for cand in difflib.get_close_matches(w, candidates, n=3, cutoff=0.5):
        dist = levenshtein(w, cand)
        ratio = difflib.SequenceMatcher(None, w, cand).ratio()
        if dist <= 2 or ratio >= 0.6:
            key = (dist, -ratio)
            if best_key is None or key < best_key:
                best, best_key = cand, key
    return best
