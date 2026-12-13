"""Salvino Phase 2 tests — David's three failing cases verbatim,
plus formula DB, empathy triggers, offline translation, LLM
mock, VLM mock, conversation memory, phone client.

No network in tests: Wikipedia / LLM / VLM HTTP is mocked.
David's exact log inputs:
  "what is fotosyntsis?"
  "fotosintesis?"
  "I'm lonely"
  "what is the formula for velocity?"
"""
import json
from pathlib import Path

import pytest

from agent import Agent
from camera import Camera
from conversation import ConversationMemory
from formulas import extract_formula_topic, lookup_formula
from llm import EnvLLMProvider, WikipediaProvider, ask_question
from persona import respond_personal
from phone_client import PhoneClient
from spell import correct_word, translate_spanish_word
from translate import local_translate, translate_text
from vision import VLMProvider, describe_scene


def make_agent(tmp_path, **kwargs):
    return Agent(camera=Camera(data_file=tmp_path / "captures.json"),
                 memory_path=tmp_path / "memory.json",
                 conversation_path=tmp_path / "conversation.json",
                 **kwargs)


class WikiOK:
    """Fake provider that only knows photosynthesis (correct spelling)."""
    name = "wikipedia"

    def __init__(self):
        self.seen = []

    def ask(self, question, history=None):
        self.seen.append(question)
        if "photosynthesis" in question.lower():
            return {"answer": "Photosynthesis is a system of biological processes.",
                    "detail": "Photosynthesis is a system of biological processes.",
                    "source": "Wikipedia — Photosynthesis",
                    "source_url": "https://en.wikipedia.org/wiki/Photosynthesis",
                    "sources": [{"title": "Photosynthesis",
                                 "url": "https://en.wikipedia.org/wiki/Photosynthesis"}],
                    "provider": "wikipedia", "found": True, "error": ""}
        return {"answer": None, "detail": f"No Wikipedia page found for '{question}'.",
                "source": "Wikipedia", "source_url": "", "sources": [],
                "provider": "wikipedia", "found": False, "error": ""}


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def wiki_fake_urlopen(req, timeout=15):
    """Mocked Wikipedia: fotosyntsis / fotosintesis find nothing,
    photosynthesis finds a page. Mirrors the live behaviour
    checked Nov 15 (English OpenSearch returns [] for both)."""
    url = req.full_url if hasattr(req, "full_url") else str(req)
    if "opensearch" in url:
        if "fotosyntsis" in url or "fotosintesis" in url:
            return FakeResponse(["q", [], [], []])
        return FakeResponse(["q", ["Photosynthesis"], [""],
                             ["https://en.wikipedia.org/wiki/Photosynthesis"]])
    if "prop=links" in url:
        return FakeResponse({"query": {"pages": {}}})
    return FakeResponse({"extract": "Photosynthesis is green. It converts light.",
                         "title": "Photosynthesis"})


# --- 1. David's failing case: misspelled / Spanish photosynthesis ---

def test_fotosyntsis_returns_photosynthesis_via_provider():
    result = ask_question("what is fotosyntsis?",
                          provider=WikipediaProvider(urlopen=wiki_fake_urlopen))
    assert result["found"] is True
    assert "Photosynthesis" in result["answer"]
    assert "Spelling" in result["detail"]
    assert "fotosyntsis" in result["detail"]


def test_fotosintesis_spanish_returns_photosynthesis_via_provider():
    result = ask_question("what is fotosintesis?",
                          provider=WikipediaProvider(urlopen=wiki_fake_urlopen))
    assert result["found"] is True
    assert "Photosynthesis" in result["answer"]


def test_fotosyntsis_via_agent(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    text, _ = agent.handle("what is fotosyntsis?")
    assert "Photosynthesis is a system" in text
    assert "I don't know" not in text


def test_fotosintesis_bare_via_agent(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    text, _ = agent.handle("fotosintesis?")
    assert "Photosynthesis is a system" in text


def test_correct_word_fotosyntsis_distance_4():
    assert correct_word("fotosyntsis") == "photosynthesis"
    assert correct_word("fotosintesis") == "photosynthesis"
    assert translate_spanish_word("fotosintesis") == "photosynthesis"
    assert translate_spanish_word("velocidad") == "velocity"


# --- 2. David's failing case: "I'm lonely" ---

def test_im_lonely_gets_empathy(tmp_path):
    text, _ = make_agent(tmp_path).handle("I'm lonely")
    assert "Unknown" not in text
    assert "lonely" in text.lower() or "alone" in text.lower()
    assert "I'm here" in text or "not alone" in text.lower()


def test_empathy_triggers_are_distinct():
    from memory import PersonalMemory
    mem = PersonalMemory.__new__(PersonalMemory)
    mem.facts = [{"key": "name", "value": "David", "text": "Your name is David."}]
    seen = {}
    for feeling in ("lonely", "sad", "anxious", "overwhelmed", "bored",
                    "angry", "homesick", "heartbroken", "depressed",
                    "worried", "scared", "alone"):
        r = respond_personal(f"I'm {feeling}", mem)
        assert r["handled"] is True, feeling
        assert r["kind"] == "empathy", feeling
        seen[feeling] = r["detail"]
    # Lonely / sad / bored must not all be the same generic reply.
    assert len({seen["lonely"], seen["sad"], seen["bored"]}) == 3
    assert "lonel" in seen["lonely"].lower()


def test_im_tired_still_works(tmp_path):
    text, _ = make_agent(tmp_path).handle("I'm tired")
    assert "Unknown" not in text


# --- 3. David's failing case: formula for velocity ---

def test_formula_for_velocity_via_agent(tmp_path):
    text, _ = make_agent(tmp_path).handle("what is the formula for velocity?")
    assert "v = d / t" in text
    assert "I don't know" not in text


def test_extract_formula_topic():
    assert extract_formula_topic("what is the formula for velocity?") == "velocity"
    assert extract_formula_topic("formula for force") == "force"
    assert extract_formula_topic("what is photosynthesis") is None


def test_formula_db_entries():
    assert lookup_formula("velocity")["formula"] == "v = d / t"
    assert lookup_formula("force")["formula"] == "F = m · a"
    assert lookup_formula("kinetic energy")["formula"] == "KE = ½ · m · v²"
    assert lookup_formula("ohm's law")["formula"] == "V = I · R"
    assert lookup_formula("quadratic formula")["formula"].startswith("x = ")
    assert lookup_formula("pythagoras")["formula"] == "a² + b² = c²"
    assert lookup_formula("speed")["formula"] == "v = d / t"
    assert lookup_formula("something made up xyz")["found"] is False


# --- 4. Real LLM brain (mocked HTTP, never a real call) ---

def test_env_llm_live_with_mock_and_history(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    seen = {}

    def fake_llm(req, timeout=30):
        seen["body"] = json.loads(req.data.decode("utf-8"))
        seen["auth"] = req.headers.get("Authorization", "")
        assert "test-key-not-real" in seen["auth"]
        return FakeResponse({"choices": [{"message": {
            "content": "Photosynthesis is how plants make food from light."}}]})

    provider = EnvLLMProvider(urlopen=fake_llm)
    assert provider.available() is True
    history = [{"role": "user", "content": "what is photosynthesis"},
               {"role": "assistant", "content": "It is how plants make food."}]
    result = provider.ask("and why does it matter?", history=history)
    assert result["found"] is True
    assert "Photosynthesis" in result["answer"]
    # History was sent to the model.
    turns = [m["content"] for m in seen["body"]["messages"]]
    assert any("what is photosynthesis" in t for t in turns)
    assert result["provider"] == "env-llm"


def test_env_llm_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert EnvLLMProvider().available() is False


# --- 5. Offline translation ---

def test_offline_phrasebook_hello_is_hola_not_testvalue():
    result = translate_text("hello", "spanish")
    assert result["translated"] == "hola"
    assert result["translated"] != "testvalue"
    assert result["source"] == "Offline phrasebook"


def test_offline_phrasebook_common_phrases():
    assert local_translate("thank you", "spanish") == "gracias"
    assert local_translate("good morning", "spanish") == "buenos días"
    assert local_translate("hola", "english", source_lang="es") == "hello"
    assert local_translate("something made up xyz", "spanish") is None


def test_mymemory_bad_testvalue_is_rejected():
    def fake_bad(req, timeout=15):
        return FakeResponse({"responseData": {"translatedText": "testvalue"},
                             "responseStatus": 200})

    # "computer" is not in the phrasebook, so the MyMemory path runs.
    result = translate_text("computer", "spanish", urlopen=fake_bad)
    assert result["translated"] is None
    assert "testvalue" in result["error"].lower()
    assert result["translated"] != "testvalue"


# --- 6. Real VLM hook (mocked HTTP) ---

def test_vlm_mock_describes_image(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def fake_vlm(req, timeout=30):
        return FakeResponse({"choices": [{"message": {"content":
            "Objects: red bike, door | Text: none | "
            "Summary: A red bike leaning by a door."}}]})

    provider = VLMProvider(urlopen=fake_vlm)
    assert provider.available() is True
    img = Path(__file__).parent.parent / "demo-bike.png"
    scene = describe_scene(str(img), vlm=provider)
    assert scene["detected"] is True
    assert "red bike" in scene["objects"]
    assert "red bike" in scene["summary"].lower()


def test_vlm_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert VLMProvider().available() is False


# --- 7. Conversation memory + phone client ---

def test_conversation_memory_keeps_last_eight(tmp_path):
    # Phase 5 v2 context strategy: the last 8 exchanges are kept
    # (was 6 in Phase 2) — older turns are dropped, not kept.
    mem = ConversationMemory(tmp_path / "conversation.json")
    for i in range(10):
        mem.record(f"question {i}", f"answer {i}")
    assert len(mem.exchanges) == 8
    assert mem.exchanges[0]["user"] == "question 2"
    assert mem.exchanges[-1]["user"] == "question 9"
    hist = mem.history()
    assert hist[0] == {"role": "user", "content": "question 2"}
    assert hist[1]["role"] == "assistant"
    # Persisted: a fresh instance reads the same exchanges back.
    mem2 = ConversationMemory(tmp_path / "conversation.json")
    assert len(mem2.exchanges) == 8


def test_phone_client_local_stub():
    client = PhoneClient()
    assert client.mode == "local"
    assert client.available() is False
    result = client.translate_remote("hello", "spanish")
    assert result["translated"] == "hola"
