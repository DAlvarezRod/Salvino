"""Sentiment + compositional empathy tests — Phase 3.

The point: empathy is composed from a detected feeling, not
looked up by exact sentence. So the tests use phrasings that
were never written down anywhere — if they still get a warm,
specific reply, the composer generalises.
"""
from empathy import compose_empathy, detect_feelings, sentiment_score


def test_sentiment_negative_for_unseen_distress():
    for text in ["I feel awful", "today was terrible",
                 "everything sucks today", "I feel down"]:
        assert sentiment_score(text)["label"] == "negative", text
        assert sentiment_score(text)["score"] < 0, text


def test_sentiment_positive_and_neutral():
    assert sentiment_score("I feel great")["label"] == "positive"
    assert sentiment_score("what is photosynthesis")["label"] == "neutral"
    assert sentiment_score("take a photo")["label"] == "neutral"


def test_sentiment_negation_flips_polarity():
    assert sentiment_score("I feel good")["label"] == "positive"
    assert sentiment_score("I don't feel good")["label"] == "negative"
    assert sentiment_score("I'm not doing great")["label"] == "negative"
    assert sentiment_score("not good at all")["label"] == "negative"


def test_sentiment_intensifier_strengthens():
    plain = sentiment_score("I feel awful")["score"]
    strong = sentiment_score("I feel really awful")["score"]
    assert strong < plain  # more negative


def test_detect_feelings_families():
    assert detect_feelings("I'm lonely")[0]["family"] == "loneliness"
    assert detect_feelings("I feel awful")[0]["family"] == "distress"
    assert detect_feelings("I'm anxious about tomorrow")[0]["family"] == "anxiety"
    assert detect_feelings("what is photosynthesis") == []


def test_compose_unseen_distress_phrasings():
    for text in ["I'm feeling bad", "I feel awful", "today was terrible",
                 "I feel down", "everything sucks today",
                 "I'm not doing great"]:
        out = compose_empathy(text)
        assert out["kind"] == "empathy", text
        assert out["hud"], text
        assert out["family"] in ("distress", "sadness"), (text, out)
        # Honesty: never claims to truly feel.
        assert "don't feel this the way you do" in out["detail"], text
        # No medical advice, no therapist prescription.
        assert "take two" not in out["detail"].lower(), text


def test_compose_echoes_the_users_own_words():
    out = compose_empathy("today was terrible")
    assert "terrible" in out["detail"].lower()
    out2 = compose_empathy("I feel awful")
    assert "awful" in out2["detail"].lower()


def test_compose_lonely_is_distinct_from_generic_distress():
    lonely = compose_empathy("I'm lonely")
    assert lonely["family"] == "loneliness"
    assert "alone" in lonely["detail"].lower()
    tired = compose_empathy("I'm tired")
    assert tired["family"] == "tiredness"
    assert "rest" in tired["detail"].lower()


def test_compose_heavy_feelings_point_to_a_real_person():
    out = compose_empathy("I feel hopeless")
    assert out["family"] == "heavy"
    assert "real person" in out["detail"].lower()
    assert "therapist" in out["detail"].lower()


def test_compose_joy_is_not_treated_as_distress():
    out = compose_empathy("I feel great today")
    assert out["family"] == "joy"
    assert "great" in out["detail"].lower() or "good" in out["detail"].lower()
