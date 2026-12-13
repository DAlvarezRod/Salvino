"""LLM provider tests — Wikipedia mocked, no network in tests."""
import json
import urllib.error

from llm import EnvLLMProvider, WikipediaProvider, ask_question, topic_from_question


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_fake_urlopen(search_titles, summary_extract):
    def fake_urlopen(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "opensearch" in url:
            return FakeResponse(["q", search_titles, [""], ["https://en.wikipedia.org/wiki/X"]])
        return FakeResponse({"extract": summary_extract, "title": search_titles[0]})
    return fake_urlopen


def test_topic_from_question():
    assert topic_from_question("what is photosynthesis?") == "photosynthesis"
    assert topic_from_question("Who is Marie Curie") == "Marie Curie"
    assert topic_from_question("define entropy") == "entropy"
    assert topic_from_question("tell me about the Moon") == "the Moon"


def test_wikipedia_success():
    provider = WikipediaProvider(
        urlopen=make_fake_urlopen(
            ["Photosynthesis"],
            "Photosynthesis is a system of biological processes. It converts light into energy."))
    result = provider.ask("what is photosynthesis")
    assert result["found"] is True
    assert result["answer"] == "Photosynthesis is a system of biological processes."
    assert "Photosynthesis" in result["source"]
    assert result["source_url"].startswith("https://en.wikipedia.org/wiki/")
    assert "converts light" in result["detail"]


def test_wikipedia_no_page_found():
    provider = WikipediaProvider(urlopen=make_fake_urlopen([], ""))
    result = provider.ask("what is zxqwv")
    assert result["found"] is False
    assert result["answer"] is None
    assert "No Wikipedia page" in result["detail"]


def test_wikipedia_http_404_is_not_found_not_error():
    def fake_404(req, timeout=15):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    provider = WikipediaProvider(urlopen=fake_404)
    # opensearch returns nothing here only if the fake raises for
    # the search call itself — treat 404 as "no page".
    result = provider.ask("what is zxqwv")
    assert result["found"] is False
    assert "No Wikipedia page" in result["detail"]


def test_wikipedia_network_failure_is_honest_error():
    def fake_down(req, timeout=15):
        raise urllib.error.URLError("no route to host")

    provider = WikipediaProvider(urlopen=fake_down)
    result = provider.ask("what is photosynthesis")
    assert result["found"] is False
    assert result["answer"] is None
    assert "unreachable" in result["detail"]


def test_env_provider_unavailable_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    provider = EnvLLMProvider()
    assert provider.available() is False
    result = provider.ask("hello")
    assert result["found"] is False


def test_ask_question_defaults_to_wikipedia(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    result = ask_question(
        "what is photosynthesis",
        provider=WikipediaProvider(
            urlopen=make_fake_urlopen(["Photosynthesis"], "Photosynthesis is green.")))
    assert result["provider"] == "wikipedia"
    assert result["found"] is True
