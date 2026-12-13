"""Trained intent classifier — Salvino's reasoning brain, Phase 3.

Why this exists: Phases 1.5/2 routed input with exact commands,
a fuzzy fallback, and a keyword list for feelings. David proved
that breaks: "I'm feeling bad" / "I feel awful" / "today was
terrible" all returned Unknown, because no hand-written list
contains every way to say something. A classifier *learns* from
examples instead — add an example to ``data/intents.json`` and it
understands a new phrasing without any code change.

How it works (Understand -> Think -> Respond -> Learn):

* **Features.** Input is tokenised into word unigrams + word
  bigrams (so "feeling bad" is one feature, not two words), plus
  two kinds of *generalising* features from ``empathy.py``:
  a feeling-family token (``FEEL_distress``, ``FEEL_loneliness``,
  ...) shared by every word in that family, and a sentiment token
  (``SENT_NEG`` / ``SENT_POS``). An unseen sentence like "today
  was terrible" shares FEEL_distress + SENT_NEG with the training
  examples even though its exact words differ — that is what makes
  it generalise instead of memorising.
* **Model.** Pure-Python TF-IDF (sublinear term frequency,
  inverse document frequency) + cosine similarity to the 3
  closest training examples of each intent, averaged. No heavy
  dependency, runs anywhere, fast enough to run on glasses.
  If scikit-learn *is* installed, a LogisticRegression on the
  same TF-IDF features is used instead (``use_sklearn=True``);
  otherwise the pure-Python path is used — same interface, same
  return shape, so the agent never cares which one ran.
* **Sentiment fusion.** If the top intent is an empathy intent
  and the sentiment is clearly negative, the confidence gets a
  documented +0.20 boost (capped at 0.95): negative feeling *is*
  evidence for a distress intent. The boost only ever applies to
  empathy intents, so a negative factual question ("what is the
  worst planet?") is never dragged into empathy.
* **Confidence.** ``classify()`` returns the top intent, a
  confidence in [0, 1], the matched words (for the reasoning
  trace), and all scores. Below ``CONFIDENCE_THRESHOLD`` (0.5)
  the agent must ask a clarifying question instead of guessing
  wrong — and the miss is logged for training (see
  ``learning.py``).

Held-out promise: the phrasings "I'm feeling bad", "I feel
awful", "today was terrible", "I feel down", "everything sucks
today", "I'm not doing great" are NOT in ``data/intents.json``
(they live only in the tests) — the classifier must still get
them right, from the features above, not from memorising them.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from empathy import detect_feelings, sentiment_score

CONFIDENCE_THRESHOLD = 0.5
EMPATHY_INTENTS = {"empathy_distress", "empathy_lonely"}
INTENTS_PATH = Path("data/intents.json")

CONTRACTIONS = {
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "can not", "cannot": "can not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "won't": "will not",
    "it's": "it is", "that's": "that is", "what's": "what is",
    "how's": "how is", "there's": "there is", "you're": "you are",
    "we're": "we are", "they're": "they are", "let's": "let us",
    "couldn't": "could not", "shouldn't": "should not",
    "wouldn't": "would not", "n't": " not",
}


def stem(word: str) -> str:
    """Light stemmer: feeling -> feel, doing -> do, worries -> worri.

    Only suffixes, no dictionary — cheap, and it merges the
    inflections a small training set would otherwise miss.
    """
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Features for one input: words + bigrams + feeling/sentiment tokens."""
    lowered = text.lower()
    for old, new in CONTRACTIONS.items():
        lowered = lowered.replace(old, new)
    words = [stem(w) for w in re.findall(r"[a-z0-9]+", lowered)]
    feats: list[str] = list(words)
    feats += [f"{a}_{b}" for a, b in zip(words, words[1:])]
    # Generalising features (see module docstring): every feeling
    # word in the same family shares one token, so unseen phrasings
    # still match the right intent.
    for fam in sorted({f["family"] for f in detect_feelings(text)}):
        feats.append(f"FEEL_{fam}")
    label = sentiment_score(text)["label"]
    if label == "negative":
        feats.append("SENT_NEG")
    elif label == "positive":
        feats.append("SENT_POS")
    return feats


def _tfidf_vector(features: list[str], idf: dict[str, float]) -> dict[str, float]:
    """Sublinear-TF x IDF vector, L2-normalised. Unseen features
    get IDF 1.0 — no evidence they discriminate, so they must not
    inflate the vector and dilute the shared features."""
    counts: dict[str, int] = {}
    for f in features:
        counts[f] = counts.get(f, 0) + 1
    vec = {f: (1 + math.log(tf)) * idf.get(f, 1.0)
           for f, tf in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {f: v / norm for f, v in vec.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(f, 0.0) for f, w in a.items())


class IntentClassifier:
    """TF-IDF intent classifier, pure Python by default.

    ``use_sklearn``: None = use scikit-learn if importable, else
    pure Python; True = require it (raises ImportError if missing);
    False = force pure Python. The pure path is the one that runs
    on the glasses and in every test — sklearn is a bonus, never a
    requirement.
    """

    def __init__(self, intents_path: str | Path | None = None,
                 intents: dict[str, list[str]] | None = None,
                 use_sklearn: bool | None = None) -> None:
        self.path = Path(intents_path) if intents_path else INTENTS_PATH
        if intents is not None:
            self.data = dict(intents)
        else:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))["intents"]
        self.use_sklearn = use_sklearn
        self.backend = "tfidf"
        self._sk_model = None
        self._sk_vectorizer = None
        self._build()

    # -- training -------------------------------------------------------------
    def _build(self) -> None:
        """(Re)build IDF + example vectors (and the sklearn model)."""
        docs = [tokenize(ex) for examples in self.data.values()
                for ex in examples]
        df: dict[str, int] = {}
        for feats in docs:
            for f in set(feats):
                df[f] = df.get(f, 0) + 1
        n = len(docs) or 1
        self._idf = {f: math.log((n + 1) / (d + 1)) + 1
                     for f, d in df.items()}
        self._example_vecs: dict[str, list[dict[str, float]]] = {
            intent: [_tfidf_vector(tokenize(ex), self._idf)
                     for ex in examples]
            for intent, examples in self.data.items()
        }
        self._example_texts = {k: list(v) for k, v in self.data.items()}
        self._build_sklearn()

    def _build_sklearn(self) -> None:
        if self.use_sklearn is False:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            if self.use_sklearn is True:
                raise
            return
        texts, labels = [], []
        for intent, examples in self.data.items():
            texts.extend(examples)
            labels.extend([intent] * len(examples))
        vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False,
                              token_pattern=None)
        x = vec.fit_transform(texts)
        model = LogisticRegression(max_iter=1000, C=10.0)
        model.fit(x, labels)
        self._sk_vectorizer = vec
        self._sk_model = model
        self.backend = "sklearn"

    def retrain(self) -> None:
        """Rebuild after examples were added (see ``add_example``)."""
        self._build()

    def add_example(self, intent: str, text: str) -> bool:
        """Teach one example: append to the data file and retrain.

        Returns False when the intent is unknown or the text is
        empty — the agent reports that instead of silently
        inventing an intent.
        """
        text = (text or "").strip()
        if intent not in self.data or not text:
            return False
        if text in self.data[intent]:
            return True  # already known — nothing to learn
        self.data[intent].append(text)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"intents": self.data,
                       "version": 1,
                       "note": "Training examples for Salvino's intent "
                               "classifier (Phase 3). See learning.py `teach`."}
            self.path.write_text(json.dumps(payload, indent=2),
                                 encoding="utf-8")
        except OSError:
            pass
        self.retrain()
        return True

    # -- classification -------------------------------------------------------
    def classify(self, text: str) -> dict:
        """Classify *text*.

        Returns ``{"intent", "confidence", "matched_words",
        "scores", "backend", "sentiment"}``. ``scores`` is the top-5
        intents by similarity. ``matched_words`` are the input words
        shared with the closest examples — shown in the reasoning
        trace so David can see *why* Salvino understood it that way.
        """
        text = (text or "").strip()
        if not text:
            return {"intent": "unknown", "confidence": 0.0,
                    "matched_words": [], "scores": {},
                    "backend": self.backend, "sentiment": "neutral"}
        if self._sk_model is not None:
            return self._classify_sklearn(text)
        return self._classify_tfidf(text)

    def _classify_tfidf(self, text: str) -> dict:
        vec = _tfidf_vector(tokenize(text), self._idf)
        sent = sentiment_score(text)
        scores: dict[str, float] = {}
        best_examples: dict[str, list[str]] = {}
        for intent, examples in self._example_vecs.items():
            sims = sorted((_cosine(vec, ev) for ev in examples),
                          reverse=True)
            # Blend: the single closest example counts most (a
            # near-duplicate is strong evidence), the top-3 mean
            # stabilises it so one lucky word cannot dominate.
            # Unknown input scores ~0.0 on both, so it still
            # falls below the threshold and gets clarified.
            top3 = sum(sims[:3]) / max(1, min(3, len(sims)))
            scores[intent] = 0.6 * sims[0] + 0.4 * top3 if sims else 0.0
            best_examples[intent] = self._example_texts[intent]
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        intent, raw = ranked[0]
        confidence = raw
        # Sentiment fusion (see module docstring): negative feeling
        # is evidence for an empathy intent — boost those only.
        if intent in EMPATHY_INTENTS and sent["label"] == "negative":
            confidence = min(0.95, raw + 0.20)
        matched = self._matched_words(text, intent)
        return {"intent": intent, "confidence": round(confidence, 3),
                "matched_words": matched,
                "scores": {k: round(v, 3) for k, v in ranked[:5]},
                "backend": self.backend,
                "sentiment": sent["label"]}

    def _classify_sklearn(self, text: str) -> dict:
        import numpy as np  # noqa: F401  (sklearn needs it; import here)
        x = self._sk_vectorizer.transform([text])
        probs = self._sk_model.predict_proba(x)[0]
        order = probs.argsort()[::-1]
        classes = list(self._sk_model.classes_)
        intent = classes[order[0]]
        confidence = float(probs[order[0]])
        sent = sentiment_score(text)
        if intent in EMPATHY_INTENTS and sent["label"] == "negative":
            confidence = min(0.95, confidence + 0.10)
        scores = {classes[i]: round(float(probs[i]), 3)
                  for i in order[:5]}
        return {"intent": intent, "confidence": round(confidence, 3),
                "matched_words": self._matched_words(text, intent),
                "scores": scores, "backend": self.backend,
                "sentiment": sent["label"]}

    def _matched_words(self, text: str, intent: str) -> list[str]:
        """Input words shared with the closest examples of *intent*,
        most discriminative first (highest IDF).

        Uses the same tokeniser as classification (contractions
        expanded, stems) so "I'm" shows as "i", not "i, m".
        """
        words = [f for f in tokenize(text)
                 if "_" not in f and not f.startswith(("FEEL_", "SENT_"))]
        shared: dict[str, float] = {}
        for ex in self._example_texts.get(intent, []):
            for w in set(re.findall(r"[a-z0-9]+", ex.lower())):
                if stem(w) in words:
                    shared[w] = max(shared.get(w, 0.0),
                                    self._idf.get(stem(w), 1.0))
        return sorted(shared, key=lambda w: -shared[w])[:3]
