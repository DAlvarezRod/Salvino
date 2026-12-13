"""Intent classifier tests — Phase 3 reasoning brain.

The held-out rule: the six phrasings David actually typed
("I'm feeling bad", "I feel awful", "today was terrible",
"I feel down", "everything sucks today", "I'm not doing great")
are NOT in data/intents.json — they live only here. If the
classifier gets them right, it generalised; if it only worked
on the training examples, it memorised.
"""
import json
import shutil
from pathlib import Path

import pytest

from reasoning import CONFIDENCE_THRESHOLD, IntentClassifier, tokenize

HELD_OUT_DISTRESS = [
    "I'm feeling bad",
    "I feel awful",
    "today was terrible",
    "I feel down",
    "everything sucks today",
    "I'm not doing great",
]

INTENTS_FILE = Path(__file__).parent.parent / "data" / "intents.json"


def make_classifier(tmp_path=None, **kwargs):
    if tmp_path is not None:
        copy = tmp_path / "intents.json"
        shutil.copy(INTENTS_FILE, copy)
        return IntentClassifier(intents_path=copy, use_sklearn=False, **kwargs)
    return IntentClassifier(use_sklearn=False, **kwargs)


def test_intents_file_has_enough_examples():
    data = json.loads(INTENTS_FILE.read_text())["intents"]
    assert len(data) >= 15
    for intent, examples in data.items():
        assert len(examples) >= 10, intent
    # Held-out phrasings must NOT be in the training file.
    all_examples = [e.lower() for ex in data.values() for e in ex]
    for phrase in HELD_OUT_DISTRESS:
        assert phrase.lower() not in all_examples, phrase


def test_held_out_distress_phrasings_classify_empathy():
    clf = make_classifier()
    for phrase in HELD_OUT_DISTRESS:
        r = clf.classify(phrase)
        assert r["intent"] in ("empathy_distress", "empathy_lonely"), (phrase, r)
        assert r["confidence"] >= CONFIDENCE_THRESHOLD, (phrase, r)


def test_held_out_feeling_bad_and_awful_are_distress_not_lonely():
    clf = make_classifier()
    assert clf.classify("I'm feeling bad")["intent"] == "empathy_distress"
    assert clf.classify("I feel awful")["intent"] == "empathy_distress"
    assert clf.classify("today was terrible")["intent"] == "empathy_distress"


def test_other_intents_classify_correctly():
    clf = make_classifier()
    cases = [
        ("what is photosynthesis", "ask_factual"),
        ("what is the formula for velocity", "ask_formula"),
        ("solve x^2 - 4 = 0", "math_solve"),
        ("what is 2 + 2", "math_calc"),
        ("take a photo", "photo"),
        ("translate hello to Spanish", "translate"),
        ("who am I", "personal_memory"),
        ("what do you think about learning French", "opinion"),
        ("how are you", "smalltalk_how_are_you"),
        ("remember that I like jazz", "remember"),
        ("what time is it", "time"),
        ("thank you", "thanks"),
        ("look at this", "look"),
        ("who are you", "identity"),
        ("help", "help"),
        ("I'm lonely", "empathy_lonely"),
    ]
    for text, want in cases:
        r = clf.classify(text)
        assert r["intent"] == want, (text, r)


def test_unknown_input_is_low_confidence():
    clf = make_classifier()
    r = clf.classify("blorp glorp zzzq")
    assert r["confidence"] < CONFIDENCE_THRESHOLD
    r2 = clf.classify("zxqv wobble fnord")
    assert r2["confidence"] < CONFIDENCE_THRESHOLD


def test_empty_input_is_unknown_zero_confidence():
    clf = make_classifier()
    r = clf.classify("")
    assert r["intent"] == "unknown"
    assert r["confidence"] == 0.0


def test_classify_returns_trace_fields():
    clf = make_classifier()
    r = clf.classify("what is photosynthesis")
    assert r["backend"] == "tfidf"
    assert r["matched_words"], r
    assert "photosynthesis" in r["matched_words"]
    assert "ask_factual" in r["scores"]
    assert r["sentiment"] in ("negative", "neutral", "positive")


def test_tokenize_shares_feeling_features():
    feats = tokenize("I feel awful")
    assert "FEEL_distress" in feats
    assert "SENT_NEG" in feats
    assert "feel" in feats


def test_add_example_teaches_a_new_phrasing(tmp_path):
    clf = make_classifier(tmp_path)
    before = clf.classify("I feel glum")
    assert before["confidence"] < CONFIDENCE_THRESHOLD
    assert clf.add_example("empathy_distress", "I feel glum") is True
    after = clf.classify("I feel glum")
    assert after["intent"] == "empathy_distress"
    assert after["confidence"] >= CONFIDENCE_THRESHOLD
    # Persisted: a fresh classifier on the same file knows it too.
    again = IntentClassifier(intents_path=tmp_path / "intents.json",
                             use_sklearn=False)
    assert again.classify("I feel glum")["intent"] == "empathy_distress"


def test_add_example_rejects_unknown_intent(tmp_path):
    clf = make_classifier(tmp_path)
    assert clf.add_example("not_a_real_intent", "hello there") is False
    assert clf.add_example("empathy_distress", "") is False


def test_add_example_duplicate_is_a_noop(tmp_path):
    clf = make_classifier(tmp_path)
    assert clf.add_example("empathy_distress", "I feel terrible") is True
    assert clf.classify("I feel terrible")["intent"] == "empathy_distress"


def test_sklearn_backend_skipped_when_absent():
    pytest.importorskip("sklearn")
    clf = IntentClassifier(use_sklearn=True)
    assert clf.backend == "sklearn"
    assert clf.classify("I'm feeling bad")["intent"] == "empathy_distress"
