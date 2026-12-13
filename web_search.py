"""Free, keyless web search for Salvino — Phase 6.

David's rule for this phase: Salvino must *research* what it does
not know instead of saying "I don't know" while the answer is one
search away. No new formula is ever added by hand again — when the
curated database and Wikipedia both miss, the LLM brain calls this
tool and composes an answer from real results, citing the source.

How it works (no key, no account, no money):

* Primary: DuckDuckGo's HTML endpoint,
  ``https://html.duckduckgo.com/html/?q=<query>`` — a plain GET
  with a browser User-Agent, parsed with stdlib ``html.parser``.
  Results are ``<a class="result__a">`` (title + link) followed
  by ``<a class="result__snippet">`` (snippet). The link is a
  DuckDuckGo redirect (``//duckduckgo.com/l/?uddg=<url>``) —
  the real URL is decoded out of the ``uddg`` parameter.
* Fallback: DuckDuckGo Lite, ``https://lite.duckduckgo.com/lite/``,
  same idea with different classes (``result-link`` /
  ``result-snippet``). The lite endpoint is tried when the HTML
  endpoint returns nothing — DuckDuckGo sometimes answers a
  datacentre IP with a bot challenge instead of results, and the
  two endpoints do not always block together.

Honest failure, always: a bot-challenge page, a timeout, a dead
network, or a page with no results all return ``found: False``
with a plain-language reason — never fabricated results. The
results are *text* the model composes an answer from; nothing
here executes anything, and a search result can never become a
tool call.

``urlopen`` is injectable (tests pass a fake; the hermetic
conftest stubs the real ``urllib.request.urlopen`` to raise, so
a test that forgets its fake fails loudly instead of searching
the real web).
"""

from __future__ import annotations

import html as _html
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

# A plain browser User-Agent: DuckDuckGo's HTML endpoint serves
# browsers, and a bare urllib UA is more likely to be challenged.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

_HTML_URL = "https://html.duckduckgo.com/html/"
_LITE_URL = "https://lite.duckduckgo.com/lite/"
_TIMEOUT = 10  # seconds per endpoint; two endpoints, worst ~20s

_MAX_RESULTS = 10


class _DDGParser(HTMLParser):
    """Collect DuckDuckGo results from an HTML or Lite page.

    Both endpoints list results as a title link followed by a
    snippet element; only the class names differ. A title link
    opens a pending result; the next snippet attaches to it.
    """

    # (title-link class, snippet class, snippet tag)
    _VARIANTS = (
        ("result__a", "result__snippet", "a"),
        ("result-link", "result-snippet", "td"),
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict] = []
        self._title_href: str | None = None
        self._title_text: list[str] = []
        self._snippet_text: list[str] = []
        self._in_title = False
        self._in_snippet = False

    # -- parser events -------------------------------------------------
    def handle_starttag(self, tag, attrs):
        attrs_d = dict(attrs)
        classes = (attrs_d.get("class") or "").split()
        for title_cls, snippet_cls, snippet_tag in self._VARIANTS:
            if tag == "a" and title_cls in classes:
                self._in_title = True
                self._title_href = attrs_d.get("href", "")
                self._title_text = []
                return
            if tag == snippet_tag and snippet_cls in classes:
                self._in_snippet = True
                self._snippet_text = []
                return

    def handle_endtag(self, tag):
        if self._in_title and tag == "a":
            self._in_title = False
            title = " ".join("".join(self._title_text).split())
            url = _clean_result_url(self._title_href or "")
            if title and url:
                self.results.append({"title": title, "url": url,
                                     "snippet": ""})
            self._title_href = None
            self._title_text = []
        if self._in_snippet and tag in ("a", "td"):
            self._in_snippet = False
            snippet = " ".join("".join(self._snippet_text).split())
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet
            self._snippet_text = []

    def handle_data(self, data):
        if self._in_title:
            self._title_text.append(data)
        elif self._in_snippet:
            self._snippet_text.append(data)


def _clean_result_url(href: str) -> str:
    """A DuckDuckGo redirect href -> the real destination URL.

    ``//duckduckgo.com/l/?uddg=<urlencoded>&rut=...`` decodes to
    the target; a plain ``//example.com/path`` just needs a
    scheme. DuckDuckGo-internal links are dropped (empty string).
    """
    href = (href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    try:
        parsed = urllib.parse.urlparse(href)
    except ValueError:
        return ""
    if parsed.netloc.endswith("duckduckgo.com"):
        qs = urllib.parse.parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            target = _html.unescape(uddg[0])
            return target.strip()
        return ""
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return href
    return ""


def _is_challenge_page(text: str) -> bool:
    """True when DuckDuckGo answered with its bot challenge
    instead of results ("Unfortunately, bots use DuckDuckGo
    too... complete the following challenge")."""
    low = text.lower()
    return ("complete the following challenge" in low
            or "bots use duckduckgo" in low)


def _fetch(url: str, urlopen=None) -> str:
    """GET *url* as text, or raise the urllib error."""
    opener = urlopen or urllib.request.urlopen
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with opener(req, timeout=_TIMEOUT) as resp:
        return resp.read().decode("utf-8", errors="replace")


def search_web(query: str, max_results: int = 5,
               urlopen=None) -> dict:
    """Search the web for *query* — free, keyless, honest.

    Returns ``{"found", "kind", "hud", "detail", "source_url",
    "results"}``. ``results`` is a list of ``{"title", "url",
    "snippet"}`` (at most ``max_results``). ``found`` is False
    with a plain reason when the search fails, is blocked, or
    finds nothing — the caller (the brain) must say that, not
    invent results.
    """
    query = (query or "").strip()
    if not query:
        return {"found": False, "kind": "web_search",
                "hud": "Nothing to search for.",
                "detail": "The search query was empty.",
                "source_url": "", "results": []}
    try:
        limit = int(max_results)
    except (TypeError, ValueError):
        limit = 5
    limit = max(1, min(_MAX_RESULTS, limit))

    endpoints = (
        _HTML_URL + "?" + urllib.parse.urlencode({"q": query}),
        _LITE_URL + "?" + urllib.parse.urlencode({"q": query}),
    )
    last_error = ""
    for url in endpoints:
        try:
            page = _fetch(url, urlopen)
        except urllib.error.HTTPError as exc:
            last_error = f"Web search failed: HTTP {exc.code}."
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = f"Web search unreachable: {exc}."
            continue
        if _is_challenge_page(page):
            last_error = ("DuckDuckGo blocked the search with a bot "
                          "check — no results, and I will not pretend "
                          "otherwise.")
            continue
        parser = _DDGParser()
        try:
            parser.feed(page)
        except Exception:
            last_error = "Web search returned a page I could not read."
            continue
        results = parser.results[:limit]
        if not results:
            last_error = (f"No web results found for '{query}'.")
            continue
        lines = []
        for i, r in enumerate(results, 1):
            snippet = f" — {r['snippet']}" if r["snippet"] else ""
            lines.append(f"{i}. {r['title']}{snippet}\n   {r['url']}")
        return {"found": True, "kind": "web_search",
                "hud": results[0]["title"],
                "detail": ("Web results for "
                           f"'{query}':\n" + "\n".join(lines)),
                "source_url": results[0]["url"],
                "results": results}
    return {"found": False, "kind": "web_search",
            "hud": "I couldn't search the web.",
            "detail": last_error or f"No web results for '{query}'.",
            "source_url": "", "results": []}
