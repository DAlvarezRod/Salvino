"""Phase 10.1 — pre-Phase-11 fixes (hermetic).

Bug 1: Bing read "What's Bitcoin price?" as a WhatsApp/definition
query (live on David's iPhone, Dec 15). Queries are cleaned to
keywords before searching.
Bug 2: phone token UX — persisted, asked only on 401, visible
saved state, change-token button.
"""

import urllib.parse

from routing import knowledge_topic
from web_search import clean_search_query, search_web


# -- query cleaning -----------------------------------------------------------

def test_whats_bitcoin_price_becomes_keywords():
    q = clean_search_query("What's Bitcoin price?")
    assert "bitcoin" in q and "price" in q
    assert "what" not in q and "whatsapp" not in q
    assert q == "bitcoin price today"


def test_curly_apostrophe_contraction():
    assert clean_search_query("What’s Bitcoin price?") == \
        "bitcoin price today"


def test_eval_cur01_query_shape():
    # evals/questions.json cur-01
    q = clean_search_query("what is the current price of bitcoin?")
    assert "bitcoin" in q and "price" in q
    assert "what" not in q.split()
    assert "today" in q


def test_spanish_price_question():
    assert clean_search_query("¿cuánto cuesta el dólar hoy?") == \
        "dólar hoy"
    assert clean_search_query("¿cuál es el precio del dólar?") == \
        "precio dólar hoy"


def test_scaffolding_stripped_content_kept():
    assert clean_search_query("hey Salvino, tell me please, "
                              "what is the weather in Bogotá?") == \
        "weather in bogotá"
    assert clean_search_query("dime, ¿qué es la fotosíntesis?") == \
        "fotosíntesis"


def test_clean_keyword_query_unchanged():
    assert clean_search_query("bitcoin price") == "bitcoin price today" \
        or clean_search_query("bitcoin price") == "bitcoin price"
    assert clean_search_query("triple integral formula") == \
        "triple integral formula"


def test_never_empty_when_input_has_words():
    assert clean_search_query("what is it?") != ""
    assert clean_search_query("") == ""


def test_search_web_sends_cleaned_query():
    seen = {}

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, *a):
            return (b'<li class="b_algo"><h2>'
                    b'<a href="https://example.com/btc">BTC</a></h2>'
                    b'<div class="b_caption"><p>Bitcoin $1</p></div>'
                    b'</li>')

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        return FakeResp()

    result = search_web("What's Bitcoin price?",
                        urlopen=fake_urlopen, read_sources=False)
    assert result["found"]
    sent = urllib.parse.parse_qs(
        urllib.parse.urlparse(seen["url"]).query)["q"][0]
    assert sent == "bitcoin price today"
    assert "what" not in sent


def test_knowledge_topic_extraction_unchanged():
    assert knowledge_topic("what is photosynthesis?") == "photosynthesis"
    assert knowledge_topic("¿qué es la fotosíntesis?") == "fotosíntesis"
    assert knowledge_topic(
        "what is the formula of a triple integral?") == "triple integral"


# -- phone token persistence ----------------------------------------------------

def test_pwa_token_persisted_and_changeable():
    from pathlib import Path
    html = (Path(__file__).resolve().parent.parent
            / "static" / "index.html").read_text(encoding="utf-8")
    assert "localStorage.getItem('salvino_token')" in html
    assert "localStorage.setItem('salvino_token'" in html
    assert "token saved on this phone" in html
    assert 'id="changetoken"' in html
    # Prompt only inside the 401 branch, never on page load.
    assert html.count("prompt(") == 2  # 401 ask + change button
    assert "res.status === 401" in html
