"""Bibliography tests — Phase 1.5. Wikipedia mocked, no network."""
import json

from llm import WikipediaProvider, ask_question


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_fake_urlopen_with_links():
    def fake_urlopen(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "opensearch" in url:
            return FakeResponse(["q", ["Photosynthesis"], [""],
                                 ["https://en.wikipedia.org/wiki/Photosynthesis"]])
        if "prop=links" in url:
            return FakeResponse({"query": {"pages": {"1": {"links": [
                {"title": "Chlorophyll"}, {"title": "Cellular respiration"}]}}}})
        return FakeResponse({"extract": "Photosynthesis is green. It converts light.",
                             "title": "Photosynthesis"})
    return fake_urlopen


def test_sources_include_related_links():
    provider = WikipediaProvider(urlopen=make_fake_urlopen_with_links())
    result = provider.ask("what is photosynthesis")
    assert result["found"] is True
    urls = [s["url"] for s in result["sources"]]
    assert "https://en.wikipedia.org/wiki/Photosynthesis" in urls
    assert "https://en.wikipedia.org/wiki/Chlorophyll" in urls
    assert "https://en.wikipedia.org/wiki/Cellular_respiration" in urls
    assert len(result["sources"]) >= 3


def test_sources_fall_back_to_primary_only():
    # Fake with no links payload: sources must be just the primary page.
    def fake_urlopen(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "opensearch" in url:
            return FakeResponse(["q", ["Photosynthesis"], [""],
                                 ["https://en.wikipedia.org/wiki/Photosynthesis"]])
        return FakeResponse({"extract": "Photosynthesis is green.",
                             "title": "Photosynthesis"})
    provider = WikipediaProvider(urlopen=fake_urlopen)
    result = provider.ask("what is photosynthesis")
    assert result["found"] is True
    assert len(result["sources"]) == 1
    assert result["sources"][0]["url"].startswith("https://en.wikipedia.org/wiki/")


def test_spell_retry_on_misspelled_question():
    # First search (fotosynthesis) finds nothing; corrected search does.
    def fake_urlopen(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "opensearch" in url:
            if "fotosynthesis" in url:
                return FakeResponse(["q", [], [], []])
            return FakeResponse(["q", ["Photosynthesis"], [""],
                                 ["https://en.wikipedia.org/wiki/Photosynthesis"]])
        return FakeResponse({"extract": "Photosynthesis is green.",
                             "title": "Photosynthesis"})
    result = ask_question("what is fotosynthesis",
                          provider=WikipediaProvider(urlopen=fake_urlopen))
    assert result["found"] is True
    # Phase 2 wording: the correction is labelled "(Spelling: X -> Y.)"
    # in DETAIL (ask_question's "Did you mean" wording is kept when
    # the retry happens there instead).
    assert ("Did you mean" in result["detail"]
            or "Spelling: fotosynthesis -> photosynthesis" in result["detail"])
