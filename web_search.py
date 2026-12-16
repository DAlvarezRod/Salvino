"""Free, keyless web search for Salvino — Phase 6.

David's rule for this phase: Salvino must *research* what it does
not know instead of saying "I don't know" while the answer is one
search away. No new formula is ever added by hand again — when the
curated database and Wikipedia both miss, the LLM brain calls this
tool and composes an answer from real results, citing the source.

How it works (no key, no account, no money):

* Bing's HTML results page, ``https://www.bing.com/search?q=<query>``
  — a plain GET with a browser User-Agent, parsed with stdlib
  ``html.parser``. Results are ``<li class="b_algo">`` blocks:
  an ``<h2><a>`` title link, then a ``b_caption`` paragraph as
  the snippet. Title links are usually Bing redirects
  (``bing.com/ck/a?...&u=a1<base64url>``) — the real URL is
  decoded out of the ``u`` parameter so citations and the
  research loop point at the source, not at Bing.
* Providers live in ``SEARCH_PROVIDERS`` (name + URL builder +
  parser), tried in order, so a future provider slots in
  without touching the search logic. Bing is the only entry.

Phase 8.3: this used to be DuckDuckGo (HTML + Lite endpoints).
Its bot check flagged David's IP after back-to-back eval
searches and current facts scored 0/10 — honestly failed, but
useless. David's call: remove it entirely, replace with Bing
HTML (verified reachable keyless; Brave answered 429 and
Mojeek 403 from the same check, so they were not viable).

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

Phase 8.2 (kept in 8.3): a blocked search waits
(``retry_delay``, default 2s, ``sleep`` injectable for tests)
and retries ONCE before failing honestly. Knowledge questions
mostly avoid this path — Wikipedia first — but current facts
still search.
"""

from __future__ import annotations

import base64
import html as _html
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

# A plain browser User-Agent: Bing serves its HTML results to
# browsers, and a bare urllib UA is more likely to be challenged.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

_TIMEOUT = 10  # seconds per provider attempt
_MAX_RESULTS = 10

# Phase 10.1: question scaffolding that poisons Bing queries.
# Live bug (Dec 15, iPhone): "What's Bitcoin price?" returned
# WhatsApp/definition results — Bing read "what's" as the topic.
# A search engine wants keywords, not a sentence, so the query
# is cleaned deterministically before it is sent: contractions
# and question phrases stripped, content terms kept.
_QUERY_PHRASE_RES = (
    r"hey salvino",
    r"what(?:'s| is| are| was| were)",
    r"how much (?:is|does|do|did)",
    r"how (?:is|are|does|do|did)",
    r"who(?:'s| is| are| was| were)",
    r"when (?:is|are|was|were|does|do|did)",
    r"where (?:is|are|was|were)",
    r"tell me(?: about)?",
    r"please tell me",
    r"please",
    r"cu[aá]nto (?:cuesta|vale|es|est[aá])",
    r"cu[aá]l(?:es)? (?:es|son|fue|fueron)",
    r"qu[eé] (?:es|son|fue|fueron)",
    r"c[oó]mo (?:est[aá]|es|funciona)",
    r"dime(?: sobre)?",
    r"por favor",
)
_QUERY_STOPWORDS = {
    "the", "a", "an", "of", "for", "me", "s",
    "el", "la", "los", "las", "un", "una", "unos", "unas",
    "de", "del", "en",
}


def clean_search_query(text: str) -> str:
    """A spoken question -> keyword query Bing can answer.

    "What's Bitcoin price?" -> "bitcoin price today";
    "what is the current price of bitcoin?" (eval cur-01) ->
    "current price bitcoin today"; "¿cuánto cuesta el dólar
    hoy?" -> "dólar hoy". Content terms, numbers and accents
    survive; scaffolding, contractions and punctuation do not.
    A price ask with no time word gains "today"/"hoy" so Bing
    ranks live prices over explainers. Never returns empty when
    the input had words.
    """
    q = (text or "").replace("’", "'").replace("‘", "'")
    q = q.lower()
    for phrase in _QUERY_PHRASE_RES:
        q = re.sub(r"\b" + phrase + r"\b", " ", q)
    q = re.sub(r"[¿?¡!.,;:\"“”()\[\]]", " ", q)
    words = [w for w in q.split() if w not in _QUERY_STOPWORDS]
    if not words:
        return " ".join((text or "").strip(" ¿?¡!").split())
    if any(w in words for w in ("price", "precio")) and not any(
            w in words for w in ("today", "hoy", "current",
                                 "actual", "now", "ahora")):
        words.append("hoy" if "precio" in words else "today")
    elif "current" in words and "today" not in words:
        words.append("today")
    return " ".join(words)


class _BingParser(HTMLParser):
    """Collect Bing results from a search-results page.

    Each organic result is an ``<li class="b_algo">`` holding an
    ``<h2><a href=...>`` title link and a ``b_caption`` block
    whose first ``<p>`` is the snippet. Everything outside a
    ``b_algo`` block (ads, related searches, chrome) is ignored.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict] = []
        self._algo_depth = 0      # >0 while inside li.b_algo
        self._in_h2 = False
        self._in_title = False
        self._title_href: str | None = None
        self._title_text: list[str] = []
        self._in_snippet = False
        self._snippet_text: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs_d = dict(attrs)
        classes = (attrs_d.get("class") or "").split()
        if tag == "li" and "b_algo" in classes and not self._algo_depth:
            self._algo_depth = 1
            return
        if not self._algo_depth:
            return
        if tag == "li":
            self._algo_depth += 1
        elif tag == "h2":
            self._in_h2 = True
        elif tag == "a" and self._in_h2 and not self._in_title:
            self._in_title = True
            self._title_href = attrs_d.get("href", "")
            self._title_text = []
        elif tag == "p" and self.results \
                and not self.results[-1]["snippet"] \
                and not self._in_snippet:
            # First caption paragraph after the title = snippet.
            self._in_snippet = True
            self._snippet_text = []

    def handle_endtag(self, tag):
        if not self._algo_depth:
            return
        if tag == "a" and self._in_title:
            self._in_title = False
            title = " ".join("".join(self._title_text).split())
            url = _clean_result_url(self._title_href or "")
            if title and url:
                self.results.append({"title": title, "url": url,
                                     "snippet": ""})
            self._title_href = None
            self._title_text = []
        elif tag == "h2":
            self._in_h2 = False
        elif tag == "p" and self._in_snippet:
            self._in_snippet = False
            snippet = " ".join("".join(self._snippet_text).split())
            if snippet and self.results \
                    and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet
            self._snippet_text = []
        elif tag == "li":
            self._algo_depth -= 1
            if not self._algo_depth:
                self._in_h2 = self._in_title = self._in_snippet = False

    def handle_data(self, data):
        if self._in_title:
            self._title_text.append(data)
        elif self._in_snippet:
            self._snippet_text.append(data)


def _clean_result_url(href: str) -> str:
    """A Bing result href -> the real destination URL.

    ``https://www.bing.com/ck/a?!&&p=...&u=a1<base64url>&ntb=1``
    decodes (strip the ``a1`` prefix, base64url-decode) to the
    target; a plain external link passes through. Bing-internal
    links and undecodable redirects are dropped (empty string)
    — citing a redirect wrapper would be dishonest sourcing.
    """
    href = _html.unescape((href or "").strip())
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    try:
        parsed = urllib.parse.urlparse(href)
    except ValueError:
        return ""
    host = (parsed.netloc or "").lower()
    if host == "bing.com" or host.endswith(".bing.com"):
        if not parsed.path.startswith("/ck/a"):
            return ""
        u = urllib.parse.parse_qs(parsed.query).get("u", [""])[0]
        if not u.startswith("a1") or len(u) <= 2:
            return ""
        encoded = u[2:]
        encoded += "=" * (-len(encoded) % 4)
        try:
            target = base64.urlsafe_b64decode(encoded).decode(
                "utf-8", errors="strict").strip()
        except (ValueError, UnicodeDecodeError):
            return ""
        target_parsed = urllib.parse.urlparse(target)
        if target_parsed.scheme in ("http", "https") \
                and target_parsed.netloc:
            return target
        return ""
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return href
    return ""


def _is_challenge_page(text: str) -> bool:
    """True when Bing answered with a bot challenge instead of
    results ("One last step — please solve the challenge below
    to continue", a captcha, an unusual-traffic notice)."""
    low = text.lower()
    return ("solve the challenge" in low
            or "verify you are human" in low
            or "unusual traffic" in low
            or ("captcha" in low and "b_algo" not in low))


def _bing_search_url(query: str) -> str:
    return ("https://www.bing.com/search?"
            + urllib.parse.urlencode({"q": query}))


# Search providers, tried in order. Minimal abstraction: a name
# (for honest error messages), a query -> URL builder, and an
# HTMLParser subclass exposing ``results`` as
# [{"title", "url", "snippet"}]. Bing is the only entry today;
# a second provider is one more dict here, nothing else changes.
SEARCH_PROVIDERS = [
    {"name": "Bing", "build_url": _bing_search_url,
     "parser": _BingParser},
]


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
    # Phase 10.1: keywords, not a sentence — see
    # clean_search_query. Applies to every caller (forced
    # current route and model tool calls alike).
    query = clean_search_query(query)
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

    def _attempt() -> tuple[dict | None, str, bool]:
        """One pass over the providers in SEARCH_PROVIDERS.

        Returns (result, last_error, blocked): result is None on
        failure; blocked is True when a provider answered with a
        bot check (challenge page, or HTTP 403/429) — the one
        failure worth a backed-off retry (Phase 8.2).
        """
        last_error = ""
        blocked = False
        for provider in SEARCH_PROVIDERS:
            name = provider["name"]
            url = provider["build_url"](query)
            try:
                page = _fetch(url, urlopen)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 429):
                    blocked = True
                    last_error = (
                        f"{name} blocked the search with a bot "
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
                last_error = (f"{name} blocked the search with a "
                              "bot check — no results, and I will "
                              "not pretend otherwise.")
                continue
            parser = provider["parser"]()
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
