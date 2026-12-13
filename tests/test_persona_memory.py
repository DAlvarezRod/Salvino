"""Persona + personal memory tests — Phase 1.5."""
from memory import PersonalMemory
from persona import respond_personal


def make_memory(tmp_path):
    return PersonalMemory(tmp_path / "memory.json")


def test_memory_seeded_with_david(tmp_path):
    mem = make_memory(tmp_path)
    assert mem.get("name") == "David"
    assert "Systems Engineering" in (mem.get("studies") or "")


def test_remember_fact_and_recall(tmp_path):
    mem = make_memory(tmp_path)
    mem.remember("remember that I like jazz")
    assert mem.get("likes") == "jazz"
    assert "jazz" in mem.summary()


def test_remember_replaces_same_key(tmp_path):
    mem = make_memory(tmp_path)
    mem.remember("remember that I like jazz")
    mem.remember("remember that I like rock")
    assert mem.get("likes") == "rock"


def test_memory_persists_to_disk(tmp_path):
    mem = make_memory(tmp_path)
    mem.remember("remember that I like jazz")
    mem2 = PersonalMemory(tmp_path / "memory.json")
    assert mem2.get("likes") == "jazz"


def test_persona_who_are_you_is_honest_ai(tmp_path):
    r = respond_personal("who are you", make_memory(tmp_path))
    assert r["handled"] is True
    assert "AI" in r["detail"]


def test_persona_who_am_i_uses_memory(tmp_path):
    r = respond_personal("who am I?", make_memory(tmp_path))
    assert r["handled"] is True
    assert "David" in r["detail"]
    assert "Systems Engineering" in r["detail"]


def test_persona_how_are_you(tmp_path):
    r = respond_personal("how are you", make_memory(tmp_path))
    assert r["handled"] is True
    assert "AI" in r["detail"] or "feel" in r["detail"]


def test_persona_empathy_tired(tmp_path):
    r = respond_personal("I'm tired", make_memory(tmp_path))
    assert r["handled"] is True
    assert "tired" in r["detail"].lower() or "rest" in r["detail"].lower()
    assert "therapist" in r["detail"] or "feel" in r["detail"]


def test_persona_opinion_has_verdict_and_reasons(tmp_path):
    r = respond_personal("what do you think about learning French",
                         make_memory(tmp_path))
    assert r["handled"] is True
    assert "view" in r["detail"].lower()
    assert "Why" in r["detail"] or "why" in r["detail"]
    assert "Tradeoff" in r["detail"]


def test_persona_non_personal_declines(tmp_path):
    r = respond_personal("what is photosynthesis", make_memory(tmp_path))
    assert r["handled"] is False
