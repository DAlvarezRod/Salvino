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

Phase 8 research loop: after searching, the top 2 result pages
are opened and read (stdlib urllib, timeout, HTML stripped,
excerpt capped). Each source reports honestly — read with an
excerpt and date when found, or blocked/timed out with the
snippet as fallback. If the two sources disagree on a prominent
money figure, the detail says so with both values instead of
picking one silently. Page text is data for composition, never
instructions and never executed.

``urlopen`` is injectable (tests pass a fake; the hermetic
conftest stubs the real ``urllib.request.urlopen`` to raise, so
a test that forgets its fake fails loudly instead of searching
the real web).

Phase 8.2: DuckDuckGo rate-limits back-to-back searches with a
bot check (the eval re-run dropped 45 -> 43/50 on exactly
that). A blocked search now waits (``retry_delay``, default
2s, ``sleep`` injectable for tests) and retries ONCE before
failing honestly. Knowledge questions mostly avoid this path
now — Wikipedia first — but current facts still search.
"""

from __future__ import annotations

import html as _html
import re
import time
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


# -- Phase 8: read the sources, not just snippets -----------------------------

_READ_TIMEOUT = 8
_MAX_PAGE_BYTES = 300_000
_EXCERPT_CHARS = 1200
_SKIP_TAGS = {"script", "style", "noscript", "svg", "nav",
              "footer", "header", "form", "button"}
_DATE_RES = (
    re.compile(r"\b(20\d\d-\d{2}-\d{2})\b"),
    re.compile(r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|"
               r"Nov|Dec)[a-z]* \d{1,2},? 20\d\d)\b"),
    re.compile(r"\b(\d{1,2} de (?:enero|febrero|marzo|abril|"
               r"mayo|junio|julio|agosto|septiembre|octubre|"
               r"noviembre|diciembre) de 20\d\d)\b", re.I),
    re.compile(r"\b(\d{1,2}/\d{1,2}/20\d\d)\b"),
)
_MONEY_RE = re.compile(
    r"\$\s?([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?"
    r"|[0-9]+(?:\.[0-9]+)?)")


class _TextExtractor(HTMLParser):
    """Visible text of a page, minus scripts/styles/chrome."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def _extract_date(text: str) -> str:
    for rx in _DATE_RES:
        m = rx.search(text)
        if m:
            return m.group(1)
    return ""


def fetch_source(url: str, urlopen=None) -> dict:
    """Open one result page and read it — honestly.

    Returns {"url", "excerpt", "date", "error"}. On any failure
    (blocked, timeout, unreadable) excerpt is empty and error
    says why; the caller keeps the search snippet as fallback.
    """
    opener = urlopen or urllib.request.urlopen
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with opener(req, timeout=_READ_TIMEOUT) as resp:
            raw = resp.read(_MAX_PAGE_BYTES)
    except urllib.error.HTTPError as exc:
        return {"url": url, "excerpt": "", "date": "",
                "error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"url": url, "excerpt": "", "date": "",
                "error": str(exc)}
    page = raw.decode("utf-8", errors="replace") \
        if isinstance(raw, bytes) else str(raw)
    parser = _TextExtractor()
    try:
        parser.feed(page)
    except Exception:
        return {"url": url, "excerpt": "", "date": "",
                "error": "page could not be read"}
    text = " ".join(" ".join(parser.parts).split())
    if not text:
        return {"url": url, "excerpt": "", "date": "",
                "error": "no readable text on page"}
    return {"url": url, "excerpt": text[:_EXCERPT_CHARS],
            "date": _extract_date(page) or _extract_date(text),
            "error": ""}


def _first_money(text: str) -> float | None:
    m = _MONEY_RE.search(text or "")
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _disagreement_note(sources: list[dict]) -> str:
    """Note when two read sources disagree on a money figure."""
    figures = []
    for src in sources:
        value = _first_money(src.get("excerpt") or src.get("snippet", ""))
        if value is not None:
            figures.append((value, src))
    if len(figures) < 2:
        return ""
    (v1, s1), (v2, s2) = figures[0], figures[1]
    if v1 == v2 or max(v1, v2) == 0:
        return ""
    if abs(v1 - v2) / max(v1, v2) < 0.005:
        return ""
    return (f"Sources disagree on the figure: {s1['title']} says "
            f"${v1:,.2f}, {s2['title']} says ${v2:,.2f} — "
            f"both are shown; check the dates before trusting "
            f"either.")


def _read_top_sources(results: list[dict], urlopen=None) -> str:
    """Phase 8: open the top 2 pages, annotate results in place,
    return the detail section describing what was read."""
    read = []
    lines = ["", "Sources read:"]
    for r in results[:2]:
        src = fetch_source(r["url"], urlopen=urlopen)
        r["excerpt"] = src["excerpt"]
        r["date"] = src["date"]
        r["read_error"] = src["error"]
        read.append(r)
        if src["excerpt"]:
            when = f" ({src['date']})" if src["date"] else ""
            lines.append(f"- {r['title']}{when} — {r['url']}\n"
                         f"  {src['excerpt']}")
        else:
            lines.append(f"- {r['title']} — {r['url']}\n"
                         f"  (could not read this source: "
                         f"{src['error']}; snippet above is the "
                         f"fallback)")
    note = _disagreement_note(read)
    if note:
        lines.append(note)
    return "\n" + "\n".join(lines)


def search_web(query: str, max_results: int = 5,
               urlopen=None, read_sources: bool = True,
               sleep=time.sleep, retry_delay: float = 2.0) -> dict:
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

    def _attempt() -> tuple[dict | None, str, bool]:
        """One pass over both endpoints.

        Returns (result, last_error, blocked): result is None on
        failure; blocked is True when DuckDuckGo answered with a
        bot check (challenge page, or HTTP 403/429) — the one
        failure worth a backed-off retry (Phase 8.2).
        """
        last_error = ""
        blocked = False
        for url in endpoints:
            try:
                page = _fetch(url, urlopen)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 429):
                    blocked = True
                    last_error = (
                        "DuckDuckGo blocked the search with a bot "
                        f"check (HTTP {exc.code}) — no results, "
                        "and I will not pretend otherwise.")
                else:
                    last_error = f"Web search failed: HTTP {exc.code}."
                continue
            except (urllib.error.URLError, TimeoutError,
                    OSError) as exc:
                last_error = f"Web search unreachable: {exc}."
                continue
            if _is_challenge_page(page):
                blocked = True
                last_error = ("DuckDuckGo blocked the search with a "
                              "bot check — no results, and I will "
                              "not pretend otherwise.")
                continue
            parser = _DDGParser()
            try:
                parser.feed(page)
            except Exception:
                last_error = ("Web search returned a page I could "
                              "not read.")
                continue
            results = parser.results[:limit]
            if not results:
                last_error = (f"No web results found for '{query}'.")
                continue
            lines = []
            for i, r in enumerate(results, 1):
                snippet = f" — {r['snippet']}" if r["snippet"] else ""
                lines.append(f"{i}. {r['title']}{snippet}\n   {r['url']}")
            detail = ("Web results for "
                      f"'{query}':\n" + "\n".join(lines))
            if read_sources:
                detail += _read_top_sources(results, urlopen)
            return ({"found": True, "kind": "web_search",
                     "hud": results[0]["title"],
                     "detail": detail,
                     "source_url": results[0]["url"],
                     "results": results}, "", blocked)
        return None, last_error, blocked

    result, last_error, blocked = _attempt()
    if result is None and blocked and retry_delay:
        # Rate-limited, not dead: wait, then exactly one retry.
        sleep(retry_delay)
        result, retry_error, _ = _attempt()
        if result is None and retry_error:
            last_error = retry_error
    if result is not None:
        return result
    return {"found": False, "kind": "web_search",
            "hud": "I couldn't search the web.",
            "detail": last_error or f"No web results for '{query}'.",
            "source_url": "", "results": []}
