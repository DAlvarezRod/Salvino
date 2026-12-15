"""LLM brain for Salvino — Phase 1.

Concept: an agent on your face cannot dump paragraphs into a
3-line HUD, and it must never invent a confident answer. So the
brain is *pluggable*: ``ask_question()`` takes a provider, and
each provider returns the same dict shape::

    {
        "answer":   str | None,   # short answer (1-2 sentences) or None
        "detail":   str,          # longer text for the DETAIL block
        "source":   str,          # human-readable source label
        "source_url": str,        # "" if none
        "provider": str,          # e.g. "wikipedia" / "env-llm"
        "found":    bool,         # False = honestly no answer found
        "error":    str,          # "" if no error
    }

Providers:
- ``WikipediaProvider`` (default, real, no key): answers factual
  questions from the Wikipedia REST API via stdlib ``urllib``.
  It searches for the page title first (opensearch), then fetches
  the summary. If Wikipedia has no page, ``found`` is False — the
  agent says so instead of inventing.
- ``EnvLLMProvider`` (hook only): if ``OPENAI_API_KEY`` (or
  ``LLM_API_KEY``) is set in the environment, it POSTs to an
  OpenAI-compatible chat-completions endpoint. No key is ever
  hardcoded or logged; with no key the provider reports itself
  unavailable and Salvino falls back to Wikipedia, saying so.

``ask_question()`` picks the env provider when one is configured,
otherwise Wikipedia. Either way the HUD only ever shows the short
``answer``; the full ``detail`` + source URL go below the card.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "SalvinoSmartGlasses/1.0 (Phase 1 prototype; contact: local-only)"
WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"

# Phase 5 v2 — native function calling. One timeout for every LLM
# call, configurable: SALVINO_LLM_TIMEOUT seconds, default 60.
# Ollama on David's Victus (RTX 3050 6 GB, llama3.2:3b) answers
# in seconds; 60s is a generous ceiling, and a timeout is an
# honest failure, never a hang.
def llm_timeout() -> float:
    """Timeout in seconds for LLM calls (env SALVINO_LLM_TIMEOUT)."""
    try:
        return max(5.0, float(os.environ.get("SALVINO_LLM_TIMEOUT", "60")))
    except ValueError:
        return 60.0


def classify_llm_error(error: str) -> str:
    """Phase 7 fallback policy, as a pure function of the error.

    Returns "auth" (invalid key: HTTP 400/401/403 — STOP, honest
    error, never silently downgrade to another tier, because a
    bad key is a configuration problem David must see),
    "quota" (HTTP 429 daily quota — fall to next tier with a
    note), "connection" (unreachable/timeout/5xx — fall to next
    tier with a note), or "other" (malformed reply etc. — also
    falls through; a broken tier should not take Salvino down).
    """
    text = str(error or "")
    m = __import__("re").search(r"HTTP (\d{3})", text)
    if m:
        code = int(m.group(1))
        if code in (400, 401, 403):
            return "auth"
        if code == 429:
            return "quota"
        if code >= 500:
            return "connection"
        return "other"
    low = text.lower()
    if any(w in low for w in ("api key", "unauthorized", "forbidden",
                              "invalid key", "authentication")):
        return "auth"
    if any(w in low for w in ("quota", "rate limit", "too many")):
        return "quota"
    return "connection"


def parse_openai_tool_calls(message: dict) -> tuple[list[dict], str]:
    """(tool_calls, error) from an OpenAI-shaped message.

    ``tool_calls`` is a list of ``{"name": str, "arguments": dict}``.
    Arguments arrive as a JSON string; a malformed one is an error,
    not a guess — the brain reports it and the model can retry.
    """
    calls: list[dict] = []
    for raw in message.get("tool_calls") or []:
        fn = raw.get("function") or {}
        name = fn.get("name") or ""
        args_raw = fn.get("arguments") or "{}"
        if isinstance(args_raw, dict):
            args = args_raw
        else:
            try:
                args = json.loads(args_raw)
            except ValueError:
                return [], f"Malformed tool arguments for '{name}'."
        if not isinstance(args, dict):
            return [], (f"Tool arguments for '{name}' must be a JSON "
                        "object.")
        calls.append({"name": name, "arguments": args})
    return calls, ""

# Provider names that are LLMs (as opposed to Wikipedia). Used by
# ask_question / ask_with_reasoning to pick the LLM branch — a new
# LLM provider (Gemini, Phase 5) must be added here, not by
# copy-pasting name checks.
LLM_PROVIDER_NAMES = {"env-llm", "ollama", "gemini"}

# Words stripped from the front of a question to find the topic,
# e.g. "what is photosynthesis" -> "photosynthesis".
_QUESTION_PREFIXES = (
    r"^(what is|what are|what was|what were|who is|who was|"
    r"what is the formula for|the formula for|formula for|"
    r"define|explain|tell me about|what does .* mean|"
    r"qué es|que es|qué son|que son|quién es|quien es|"
    r"quién fue|quien fue|cuál es la fórmula de|"
    r"cual es la formula de|la fórmula de|explica|explícame|"
    r"cómo funciona|como funciona|háblame de)\s+"
)


def topic_from_question(question: str) -> str:
    """Guess the Wikipedia topic from a natural question."""
    q = question.strip().rstrip("?").strip()
    q = re.sub(_QUESTION_PREFIXES, "", q, flags=re.IGNORECASE)
    # Drop a trailing "mean" from e.g. "what does X mean" leftovers.
    q = re.sub(r"\s+mean$", "", q, flags=re.IGNORECASE)
    return q.strip()


def _http_get_json(url: str, urlopen=None) -> dict | list:
    """GET *url* and parse the JSON body. ``urlopen`` is injectable
    for tests (defaults to ``urllib.request.urlopen``)."""
    opener = urlopen or urllib.request.urlopen
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _first_sentence(text: str) -> str:
    """First sentence of *text* (naive but good enough for a HUD)."""
    text = " ".join(text.split())
    m = re.search(r"\.\s", text)
    if m:
        return text[: m.start() + 1]
    return text


class WikipediaProvider:
    """Real factual answers from Wikipedia. No key needed."""

    name = "wikipedia"

    def __init__(self, urlopen=None) -> None:
        self._urlopen = urlopen

    def available(self) -> bool:
        return True

    def ask(self, question: str, language: str | None = None) -> dict:
        """Look *question* (or a bare topic) up on Wikipedia.

        Phase 8.2: ``language="es"`` tries Spanish Wikipedia
        FIRST (the knowledge route passes the question's
        language), falling back to the English flow below on a
        miss. Default/``"en"`` keeps the original behaviour:
        English first, Spanish as a second chance.
        """
        topic = topic_from_question(question)
        if not topic:
            return self._no_answer("wikipedia", "No topic in that question.")
        if language == "es":
            es = self._ask_spanish_wikipedia(topic)
            if es.get("found"):
                return es
        try:
            search_url = (
                WIKI_SEARCH_URL + "?"
                + urllib.parse.urlencode({
                    "action": "opensearch", "search": topic,
                    "limit": "5", "format": "json",
                })
            )
            found = _http_get_json(search_url, self._urlopen)
            titles = found[1] if isinstance(found, list) and len(found) > 1 else []
            if not titles:
                # Phase 2 — second-chance resolution, in order:
                # (1) spell-corrected topic, (2) Spanish word
                # translated to English, (3) OpenSearch
                # suggestions for the corrected topic, (4) Spanish
                # Wikipedia itself. Live check (Nov 15): English
                # OpenSearch returns [] for "fotosyntsis" and for
                # "fotosintesis", while Spanish OpenSearch returns
                # "Fotosíntesis" — so spelling + Spanish matter
                # more than suggestions alone, but all four are
                # tried before giving up.
                for cand in self._second_chance_topics(topic):
                    tried = self._ask_topic(cand)
                    if tried.get("found"):
                        tried = dict(tried)
                        tried["corrected_from"] = topic
                        tried["spelling_note"] = (
                            f"Spelling: {topic} -> {cand}.")
                        tried["detail"] = (
                            f"(Spelling: {topic} -> {cand}.)\n"
                            + tried.get("detail", ""))
                        return tried
                es = self._ask_spanish_wikipedia(topic)
                if es.get("found"):
                    return es
                return self._no_answer(
                    "wikipedia", f"No Wikipedia page found for '{topic}'."
                )
            title = titles[0]
            page_url = (
                found[3][0] if isinstance(found, list) and len(found) > 3
                and found[3] else
                f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}"
            )
            summary = _http_get_json(
                WIKI_SUMMARY_URL + urllib.parse.quote(title), self._urlopen
            )
            extract = (summary.get("extract") or "").strip()
            if not extract:
                return self._no_answer(
                    "wikipedia", f"Wikipedia page '{title}' has no summary."
                )
            short = _first_sentence(extract)
            sources = [{"title": title, "url": page_url}]
            sources.extend(self._related_sources(title, page_url))
            return {
                "answer": short,
                "detail": extract,
                "source": f"Wikipedia — {title}",
                "source_url": page_url,
                "sources": sources,
                "provider": "wikipedia",
                "found": True,
                "error": "",
            }
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return self._no_answer(
                    "wikipedia", f"No Wikipedia page found for '{topic}'."
                )
            return self._error("wikipedia", f"Wikipedia error: HTTP {exc.code}.")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return self._error("wikipedia", f"Wikipedia unreachable: {exc}.")
        except (ValueError, KeyError) as exc:
            return self._error("wikipedia", f"Bad Wikipedia reply: {exc}.")

    def _ask_topic(self, topic: str) -> dict:
        """One-shot fetch for *topic*: opensearch + summary, no
        second chances (so second-chance callers cannot recurse)."""
        if not topic or not topic.strip():
            return self._no_answer("wikipedia", "No topic in that question.")
        try:
            search_url = (WIKI_SEARCH_URL + "?"
                          + urllib.parse.urlencode({
                              "action": "opensearch", "search": topic,
                              "limit": "1", "format": "json"}))
            found = _http_get_json(search_url, self._urlopen)
            titles = found[1] if isinstance(found, list) and len(found) > 1 else []
            if not titles:
                return self._no_answer(
                    "wikipedia", f"No Wikipedia page found for '{topic}'.")
            title = titles[0]
            page_url = (found[3][0] if isinstance(found, list)
                        and len(found) > 3 and found[3] else
                        f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title)}")
            summary = _http_get_json(
                WIKI_SUMMARY_URL + urllib.parse.quote(title), self._urlopen)
            extract = (summary.get("extract") or "").strip()
            if not extract:
                return self._no_answer(
                    "wikipedia", f"Wikipedia page '{title}' has no summary.")
            sources = [{"title": title, "url": page_url}]
            sources.extend(self._related_sources(title, page_url))
            return {"answer": _first_sentence(extract), "detail": extract,
                    "source": f"Wikipedia — {title}", "source_url": page_url,
                    "sources": sources, "provider": "wikipedia",
                    "found": True, "error": ""}
        except Exception:
            return self._no_answer(
                "wikipedia", f"No Wikipedia page found for '{topic}'.")

    def _second_chance_topics(self, topic: str) -> list[str]:
        """Candidate topics to try after an English miss, in order."""
        candidates: list[str] = []
        try:
            from spell import correct_text, translate_spanish_word
        except ImportError:
            correct_text = None  # type: ignore
            translate_spanish_word = None  # type: ignore
        if correct_text is not None:
            corrected, changes = correct_text(topic)
            if changes and corrected.lower() != topic.lower():
                candidates.append(corrected)
        # Spanish word-by-word translation, e.g. fotosintesis
        # -> photosynthesis (also handled by correct_text, but
        # explicit here so a Spanish topic works even if the
        # spell corrector changes its mind).
        if translate_spanish_word is not None:
            translated = " ".join(
                translate_spanish_word(w) or w for w in topic.split())
            if translated.lower() != topic.lower():
                candidates.append(translated)
        # OpenSearch suggestions for the original topic (limit 5):
        # "photosyntsis" suggests "Photosynthesis" even though the
        # exact title does not exist.
        try:
            url = (WIKI_SEARCH_URL + "?"
                   + urllib.parse.urlencode({
                       "action": "opensearch", "search": topic,
                       "limit": "5", "format": "json"}))
            found = _http_get_json(url, self._urlopen)
            for title in (found[1] if isinstance(found, list)
                          and len(found) > 1 else []):
                if title and title not in candidates:
                    candidates.append(title)
        except Exception:
            pass
        return candidates

    def _ask_spanish_wikipedia(self, topic: str) -> dict:
        """Try es.wikipedia.org for *topic* (e.g. fotosintesis).

        Returns the Spanish summary, labelled as Spanish, with a
        note that the English page is the translated term when
        known. A Spanish answer is better than "I don't know"."""
        try:
            from spell import translate_spanish_word
            en = " ".join(translate_spanish_word(w) or w
                          for w in topic.split())
        except ImportError:
            en = topic
        try:
            base = "https://es.wikipedia.org"
            url = (base + "/w/api.php?" + urllib.parse.urlencode({
                "action": "opensearch", "search": topic,
                "limit": "1", "format": "json"}))
            found = _http_get_json(url, self._urlopen)
            titles = found[1] if isinstance(found, list) and len(found) > 1 else []
            if not titles:
                return self._no_answer("wikipedia", "No Spanish page either.")
            title = titles[0]
            page_url = (found[3][0] if isinstance(found, list)
                        and len(found) > 3 and found[3] else
                        f"{base}/wiki/{urllib.parse.quote(title)}")
            summary = _http_get_json(
                base + "/api/rest_v1/page/summary/" + urllib.parse.quote(title),
                self._urlopen)
            extract = (summary.get("extract") or "").strip()
            if not extract:
                return self._no_answer("wikipedia", "No Spanish summary.")
            note = (f" (Spanish Wikipedia — English term: {en})"
                    if en.lower() != topic.lower() else
                    " (Spanish Wikipedia)")
            return {"answer": _first_sentence(extract), "detail": extract + note,
                    "source": f"Wikipedia (Spanish) — {title}",
                    "source_url": page_url,
                    "sources": [{"title": title, "url": page_url}],
                    "provider": "wikipedia", "found": True, "error": ""}
        except Exception:
            return self._no_answer("wikipedia", "No Spanish page either.")

    def _related_sources(self, title: str, page_url: str) -> list[dict]:
        """Real 'See also' / related links for *title*, from the API.

        Calls action=query&prop=links and returns up to 4 real
        Wikipedia links (title + URL, both from the API — never
        invented). Any unexpected shape returns [] — a missing
        bibliography is better than a fake one. The fake urlopen in
        tests returns a summary-shaped dict here, which has no
        ``query`` key, so this safely yields [] there.
        """
        try:
            url = (WIKI_SEARCH_URL + "?"
                   + urllib.parse.urlencode({
                       "action": "query", "prop": "links",
                       "titles": title, "pllimit": "8",
                       "plnamespace": "0", "format": "json",
                   }))
            data = _http_get_json(url, self._urlopen)
            pages = (data.get("query") or {}).get("pages") or {}
            seen = {page_url}
            out: list[dict] = []
            for page in pages.values():
                for link in page.get("links") or []:
                    link_title = link.get("title")
                    if not link_title:
                        continue
                    link_url = ("https://en.wikipedia.org/wiki/"
                                + urllib.parse.quote(link_title.replace(" ", "_")))
                    if link_url in seen:
                        continue
                    seen.add(link_url)
                    out.append({"title": link_title, "url": link_url})
                    if len(out) >= 4:
                        return out
            return out
        except Exception:
            return []

    @staticmethod
    def _no_answer(provider: str, detail: str) -> dict:
        return {"answer": None, "detail": detail, "source": "Wikipedia",
                "source_url": "", "sources": [], "provider": provider,
                "found": False, "error": ""}

    @staticmethod
    def _error(provider: str, detail: str) -> dict:
        return {"answer": None, "detail": detail, "source": "Wikipedia",
                "source_url": "", "sources": [], "provider": provider,
                "found": False, "error": detail}


class EnvLLMProvider:
    """Hook for an OpenAI-compatible LLM, configured by env vars only.

    Env vars (never hardcode these):
      OPENAI_API_KEY or LLM_API_KEY — the key (never logged).
      LLM_MODEL — model name, default ``gpt-4o-mini``.
      LLM_BASE_URL — default ``https://api.openai.com/v1``.

    With no key set, ``available()`` is False and the provider is
    never used. This class is a hook: the wiring in
    :func:`ask_question` prefers it when configured, but Phase 1
    works fully without it (Wikipedia fallback).
    """

    name = "env-llm"

    def __init__(self, urlopen=None) -> None:
        self._urlopen = urlopen
        self.api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY") or ""
        self.model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def available(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        return {"Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"}

    def chat(self, messages: list[dict]) -> dict:
        """Send *messages* to the configured chat endpoint.

        Phase 3: the reasoner interface. ``ask()`` builds a
        simple Q&A message list and calls this; the agent's
        reasoning path builds a richer list (persona + intent +
        history + tool results) and calls this directly. The key
        is never logged and is sent only to the configured URL.
        """
        if not self.available():
            return {"answer": None, "detail": "No LLM key configured.",
                    "source": "LLM (not configured)", "source_url": "",
                    "sources": [],
                    "provider": self.name, "found": False, "error": ""}
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "max_tokens": 300,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            opener = self._urlopen or urllib.request.urlopen
            with opener(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            if not text:
                raise ValueError("empty LLM reply")
            return {"answer": _first_sentence(text), "detail": text,
                    "source": f"LLM ({self.model})", "source_url": "",
                    "sources": [],
                    "provider": self.name, "found": True, "error": ""}
        except urllib.error.HTTPError as exc:
            return {"answer": None, "detail": f"LLM error: HTTP {exc.code}.",
                    "source": "LLM", "source_url": "", "sources": [],
                    "provider": self.name,
                    "found": False, "error": f"HTTP {exc.code}"}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"answer": None, "detail": f"LLM unreachable: {exc}.",
                    "source": "LLM", "source_url": "", "sources": [],
                    "provider": self.name, "found": False, "error": str(exc)}
        except (ValueError, KeyError, IndexError) as exc:
            return {"answer": None, "detail": f"Bad LLM reply: {exc}.",
                    "source": "LLM", "source_url": "", "sources": [],
                    "provider": self.name, "found": False, "error": str(exc)}

    def chat_with_tools(self, messages: list[dict],
                          tools: list[dict]) -> dict:
        """Native function calling: POST /chat/completions with a
        ``tools`` array (OpenAI shape, which Gemini's compatible
        endpoint also speaks).

        Returns ``{"found", "content", "tool_calls", "provider",
        "error"}`` — ``tool_calls`` is a list of
        ``{"name", "arguments"}``. ``found`` is False on any
        transport or shape error; the brain then falls back to
        the deterministic components instead of crashing.
        """
        if not self.available():
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": self.name,
                    "error": "No LLM key configured."}
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 300,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            opener = self._urlopen or urllib.request.urlopen
            with opener(req, timeout=llm_timeout()) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            message = data["choices"][0]["message"]
            calls, error = parse_openai_tool_calls(message)
            if error:
                return {"found": False, "content": "",
                        "tool_calls": [], "provider": self.name,
                        "error": error}
            content = (message.get("content") or "").strip()
            return {"found": True, "content": content,
                    "answer": _first_sentence(content) if content else "",
                    "detail": content, "tool_calls": calls,
                    "provider": self.name, "error": ""}
        except urllib.error.HTTPError as exc:
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": self.name,
                    "error": f"HTTP {exc.code}"}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": self.name, "error": str(exc)}
        except (ValueError, KeyError, IndexError) as exc:
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": self.name, "error": str(exc)}

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        """Live OpenAI-compatible chat completion.

        Phase 2: wired live (was a hook in Phase 1). *history* is
        a list of {"role": "user"/"assistant", "content": ...}
        exchanges — the last few turns, so follow-ups work.
        The key comes only from OPENAI_API_KEY / LLM_API_KEY env;
        it is never logged, never committed, never sent anywhere
        except the configured base URL.
        """
        if not self.available():
            return {"answer": None, "detail": "No LLM key configured.",
                    "source": "LLM (not configured)", "source_url": "",
                    "sources": [],
                    "provider": self.name, "found": False, "error": ""}

        messages: list[dict] = [
            {"role": "system",
             "content": "You are Salvino, an AI assistant on smart "
                        "glasses. Answer briefly, in one or two short "
                        "sentences, then give a slightly longer "
                        "explanation. Never invent facts, dates, or "
                        "sources. If you do not know, say so."},
        ]
        for turn in (history or [])[-6:]:
            if isinstance(turn, dict) and turn.get("content"):
                messages.append({"role": turn.get("role", "user"),
                                 "content": str(turn["content"])[:1000]})
        messages.append({"role": "user", "content": question})
        return self.chat(messages)



class OllamaProvider:
    """Free local LLM via Ollama — Phase 3.

    No key needed: Ollama runs on the user's own machine (or
    phone, later). Configure with env vars only::

        OLLAMA_BASE_URL=http://localhost:11434   (default)
        LLM_MODEL=llama3.2:3b                    (default for Ollama)

    Setup on Windows (see README): install Ollama, run
    ``ollama pull llama3.2:3b``, then run Salvino — no account,
    no key, no money. That is the student-budget route to
    ChatGPT-like reasoning. ``available()`` only checks that an
    Ollama URL is configured; a dead server returns an honest
    "unreachable" error from :meth:`chat`, never a fake answer.
    """

    name = "ollama"

    def __init__(self, urlopen=None) -> None:
        self._urlopen = urlopen
        self.base_url = (os.environ.get("OLLAMA_BASE_URL")
                         or os.environ.get("LLM_BASE_URL")
                         or "http://localhost:11434").rstrip("/")
        self.model = os.environ.get("LLM_MODEL", "llama3.2:3b")

    def available(self) -> bool:
        return bool(os.environ.get("OLLAMA_BASE_URL")
                    or os.environ.get("LLM_PROVIDER") == "ollama")

    def chat(self, messages: list[dict]) -> dict:
        """POST *messages* to Ollama's /api/chat (stream: false)."""
        if not self.available():
            return {"answer": None, "detail": "Ollama not configured.",
                    "source": "Ollama (not configured)", "source_url": "",
                    "sources": [],
                    "provider": "ollama", "found": False, "error": ""}
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": 300},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            opener = self._urlopen or urllib.request.urlopen
            with opener(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = (data.get("message") or {}).get("content", "").strip()
            if not text:
                raise ValueError("empty Ollama reply")
            return {"answer": _first_sentence(text), "detail": text,
                    "source": f"Ollama ({self.model})", "source_url": "",
                    "sources": [],
                    "provider": "ollama", "found": True, "error": ""}
        except urllib.error.HTTPError as exc:
            return {"answer": None, "detail": f"Ollama error: HTTP {exc.code}.",
                    "source": "Ollama", "source_url": "", "sources": [],
                    "provider": "ollama",
                    "found": False, "error": f"HTTP {exc.code}"}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"answer": None,
                    "detail": f"Ollama unreachable at {self.base_url}: {exc}. "
                              "Is Ollama running? Try: ollama serve",
                    "source": "Ollama", "source_url": "", "sources": [],
                    "provider": "ollama", "found": False, "error": str(exc)}
        except (ValueError, KeyError, IndexError) as exc:
            return {"answer": None, "detail": f"Bad Ollama reply: {exc}.",
                    "source": "Ollama", "source_url": "", "sources": [],
                    "provider": "ollama", "found": False, "error": str(exc)}

    def chat_with_tools(self, messages: list[dict],
                          tools: list[dict]) -> dict:
        """Native Ollama function calling: POST /api/chat with a
        ``tools`` array. Ollama returns ``message.tool_calls`` as
        ``[{"function": {"name": ..., "arguments": {...}}}]`` —
        arguments already parsed into a dict (older Ollama
        versions send a JSON string; both are handled).

        Same return shape as EnvLLMProvider.chat_with_tools:
        ``{"found", "content", "tool_calls", "provider", "error"}``.
        """
        if not self.available():
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": "ollama",
                    "error": "Ollama not configured."}
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "stream": False,
            "options": {"num_predict": 300},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            opener = self._urlopen or urllib.request.urlopen
            with opener(req, timeout=llm_timeout()) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            message = data.get("message") or {}
            calls, error = parse_openai_tool_calls(message)
            if error:
                return {"found": False, "content": "",
                        "tool_calls": [], "provider": "ollama",
                        "error": error}
            content = (message.get("content") or "").strip()
            return {"found": True, "content": content,
                    "answer": _first_sentence(content) if content else "",
                    "detail": content, "tool_calls": calls,
                    "provider": "ollama", "error": ""}
        except urllib.error.HTTPError as exc:
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": "ollama",
                    "error": f"HTTP {exc.code}"}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": "ollama",
                    "error": str(exc)}
        except (ValueError, KeyError, IndexError) as exc:
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": "ollama", "error": str(exc)}

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        """Q&A through Ollama, same shape as EnvLLMProvider.ask."""
        messages: list[dict] = [
            {"role": "system",
             "content": "You are Salvino, an AI assistant on smart "
                        "glasses. Answer briefly, in one or two short "
                        "sentences, then give a slightly longer "
                        "explanation. Never invent facts, dates, or "
                        "sources. If you do not know, say so."},
        ]
        for turn in (history or [])[-6:]:
            if isinstance(turn, dict) and turn.get("content"):
                messages.append({"role": turn.get("role", "user"),
                                 "content": str(turn["content"])[:1000]})
        messages.append({"role": "user", "content": question})
        return self.chat(messages)


def default_provider(urlopen=None):
    """Ollama when configured, else env LLM with a key, else Wikipedia.

    Order matters: a free local Ollama beats a paid key (no money,
    no account), and either LLM beats Wikipedia for open-ended
    questions. With nothing configured, Wikipedia is the brain —
    and Salvino says so honestly.
    """
    ollama = OllamaProvider(urlopen=urlopen)
    if ollama.available():
        return ollama
    env = EnvLLMProvider(urlopen=urlopen)
    if env.available():
        return env
    return WikipediaProvider(urlopen=urlopen)


class GeminiProvider(EnvLLMProvider):
    """Google Gemini through its OpenAI-compatible endpoint — Phase 5.

    Google documents an OpenAI-shaped Chat Completions endpoint at
    ``https://generativelanguage.googleapis.com/v1beta/openai/``:
    same request body as OpenAI (``POST /chat/completions``),
    ``Authorization: Bearer <Gemini key>``, same response shape.
    So this is the EnvLLMProvider transport with a different base
    URL, key env var, and default model — no new parsing code.

    Env vars (never hardcode these):
      GEMINI_API_KEY — the key from Google AI Studio (the same key
        David already uses for Casper).
      GEMINI_MODEL or LLM_MODEL — default ``gemini-3.5-flash-lite``
        (David's Casper daily tier, Phase 7).

    Caveat, stated honestly: Google calls this compatibility layer
    a beta, and it only covers Chat Completions (not the newer
    Responses API — Salvino only uses Chat Completions, so that
    does not matter here). If Google moves the endpoint, the error
    surfaces instead of a fake answer.
    """

    name = "gemini"

    def __init__(self, urlopen=None) -> None:
        super().__init__(urlopen=urlopen)
        self.api_key = os.environ.get("GEMINI_API_KEY") or ""
        self.model = (os.environ.get("GEMINI_MODEL")
                      or os.environ.get("LLM_MODEL")
                      or "gemini-3.5-flash-lite")
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/openai"

    def available(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        # New AQ. authorization keys (2026) fail as Bearer on the
        # OpenAI-compatible endpoint (HTTP 400 Invalid Auth key);
        # x-goog-api-key plus Bearer together (live-verified Dec 15).
        return {"Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "x-goog-api-key": self.api_key}


class GeminiEmbedder:
    """Gemini text embeddings for semantic memory recall — Phase 9.

    Native ``embedContent`` endpoint (the OpenAI-compatible
    layer is chat-only for Salvino's purposes), same key and
    same both-headers pattern as ``GeminiProvider``: new AQ.
    authorization keys need ``x-goog-api-key`` plus Bearer
    together (live-verified Dec 15, 2026).

    Env vars (never hardcode these):
      GEMINI_API_KEY — same AI Studio key as the daily tier.
      GEMINI_EMBED_MODEL — default ``text-embedding-004``.

    Privacy: episode summaries and recall queries go to Google,
    exactly like personal-route turns already do. They NEVER go
    to NVIDIA. With no key, ``available()`` is False and memory
    recall falls back to keyword/TF-IDF, saying so.
    """

    name = "gemini-embed"

    def __init__(self, urlopen=None) -> None:
        self._urlopen = urlopen
        self.api_key = os.environ.get("GEMINI_API_KEY") or ""
        self.model = (os.environ.get("GEMINI_EMBED_MODEL")
                      or "text-embedding-004").removeprefix("models/")
        self.base_url = ("https://generativelanguage.googleapis.com"
                         "/v1beta")

    def available(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict:
        return {"Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "x-goog-api-key": self.api_key}

    def embed(self, text: str) -> list[float] | None:
        """Embedding vector for *text*, or None on any failure.

        None is honest, not an error to hide: memory.recall
        falls back to keyword search and names the method.
        """
        if not self.available() or not (text or "").strip():
            return None
        body = json.dumps({
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text[:8000]}]},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/models/{self.model}:embedContent",
            data=body, headers=self._headers(), method="POST")
        try:
            opener = self._urlopen or urllib.request.urlopen
            with opener(req, timeout=llm_timeout()) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            values = data["embedding"]["values"]
            if not values:
                return None
            return [float(v) for v in values]
        except Exception:
            return None


class NvidiaProvider(EnvLLMProvider):
    """Nemotron 3 Ultra via NVIDIA NIM — Phase 7 hard tier.

    NVIDIA's hosted NIM endpoint is OpenAI-compatible:
    ``https://integrate.api.nvidia.com/v1/chat/completions`` with
    ``Authorization: Bearer <NVIDIA_API_KEY>``. Same transport as
    EnvLLMProvider; different base URL, key, and model.

    PRIVACY RULE (enforced in brain.py routing, stated here so it
    is never lost): NVIDIA's free tier logs inputs/outputs. This
    provider must only ever receive the CURRENT message — never
    conversation history, never memory facts, never personal
    questions. Personal turns route to Gemini only.

    Env vars (never hardcode these):
      NVIDIA_API_KEY — the key from build.nvidia.com.
      NVIDIA_MODEL — default ``nvidia/nemotron-3-ultra-550b-a55b``
        (Nemotron 3 Ultra, the model Casper uses for hard
        reasoning; override if NVIDIA renames it).
    """

    name = "nemotron"

    def __init__(self, urlopen=None) -> None:
        super().__init__(urlopen=urlopen)
        self.api_key = os.environ.get("NVIDIA_API_KEY") or ""
        self.model = (os.environ.get("NVIDIA_MODEL")
                      or "nvidia/nemotron-3-ultra-550b-a55b")
        self.base_url = "https://integrate.api.nvidia.com/v1"

    def available(self) -> bool:
        return bool(self.api_key)


def tier_providers(urlopen=None) -> dict:
    """Phase 7 tiers by name: gemini (daily/personal), nemotron
    (hard, current-message-only), ollama (offline local), env
    (any other OpenAI-compatible key). Only configured providers
    are included; routing decides which tier a question may use.
    """
    tiers = {}
    for key, provider in (
            ("gemini", GeminiProvider(urlopen=urlopen)),
            ("nemotron", NvidiaProvider(urlopen=urlopen)),
            ("ollama", OllamaProvider(urlopen=urlopen)),
            ("env", EnvLLMProvider(urlopen=urlopen))):
        if provider.available():
            tiers[key] = provider
    return tiers


def default_llm_provider(urlopen=None):
    """The LLM brain, if one is configured — else None.

    Priority: free local Ollama first (no money, no account),
    then Gemini (David already has a key for Casper), then any
    OpenAI-compatible key. Returns None when nothing is
    configured — the caller must fall back to the local
    classifier and say so honestly. This is Phase 5's brain
    selector: ``default_provider`` above is the old ask-path
    selector that falls back to Wikipedia.
    """
    ollama = OllamaProvider(urlopen=urlopen)
    if ollama.available():
        return ollama
    gemini = GeminiProvider(urlopen=urlopen)
    if gemini.available():
        return gemini
    env = EnvLLMProvider(urlopen=urlopen)
    if env.available():
        return env
    return None


def ask_with_reasoning(question: str, history: list[dict] | None = None,
                       urlopen=None) -> dict:
    """Ask *question* with the LLM as the reasoner, tools as backup.

    Phase 3: when an LLM is configured (Ollama or an OpenAI key),
    Wikipedia is a *tool*, not the whole brain. The LLM gets:
    persona + the question + conversation history + the Wikipedia
    result for the same question as context, and reasons over it.
    If the LLM fails, the Wikipedia result is returned instead of
    giving up. With no LLM configured this is exactly the old
    Wikipedia path (``ask_question``) — no behaviour change.
    """
    provider = default_provider(urlopen=urlopen)
    if getattr(provider, "name", "") not in LLM_PROVIDER_NAMES:
        return ask_question(question, provider=provider, history=history)
    wiki = WikipediaProvider(urlopen=urlopen)
    wiki_result = wiki.ask(question)
    context = ""
    if wiki_result.get("found"):
        context = ("Tool result (Wikipedia): "
                   + (wiki_result.get("detail") or "")[:1500])
    system = ("You are Salvino, the AI assistant for a pair of "
              "smart glasses, currently running as a software "
              "prototype on the user's laptop — the physical "
              "glasses are not built yet, so never claim anything "
              "is displayed on a lens or seen through a camera. "
              "Answer briefly, in one or two short sentences, then a "
              "slightly longer explanation. Use the tool result below "
              "when it is relevant and say where facts come from. "
              "Never invent facts, dates, or sources. If you do not "
              "know, say so.")
    if context:
        system += f"\n\n{context}"
    messages: list[dict] = [{"role": "system", "content": system}]
    for turn in (history or [])[-6:]:
        if isinstance(turn, dict) and turn.get("content"):
            messages.append({"role": turn.get("role", "user"),
                             "content": str(turn["content"])[:1000]})
    messages.append({"role": "user", "content": question})
    result = provider.chat(messages)
    if result.get("found"):
        result = dict(result)
        if wiki_result.get("found"):
            result["sources"] = wiki_result.get("sources") or []
            result["source_url"] = wiki_result.get("source_url", "")
        return result
    if wiki_result.get("found"):
        wiki_result = dict(wiki_result)
        wiki_result["detail"] = ("(LLM unavailable, answered from "
                                 "Wikipedia.)\n"
                                 + wiki_result.get("detail", ""))
        return wiki_result
    return result


def ask_question(question: str, provider=None,
                 history: list[dict] | None = None) -> dict:
    """Ask *question* via *provider* (default: env LLM or Wikipedia).

    Never invents an answer: ``found`` is False when nothing real
    came back, and the caller must show that honestly.

    Phase 2: when the provider is the env LLM and it fails
    (no key is handled by default_provider; a live LLM error
    falls back to Wikipedia instead of giving up). When the
    (Wikipedia) provider finds nothing, retry once with the
    spell-corrected question — the provider itself now also
    tries second-chance topics, so this is a belt-and-braces
    retry. When the correction changes the question, the retry
    is labelled in ``detail`` so David sees the guess
    ("Did you mean ...?").
    """
    provider = provider or default_provider()
    try:
        result = provider.ask(question, history=history) \
            if getattr(provider, "name", "") in LLM_PROVIDER_NAMES else provider.ask(question)
    except TypeError:
        result = provider.ask(question)
    if result.get("found"):
        return result
    # LLM failed live — fall back to Wikipedia, don't give up.
    if getattr(provider, "name", "") in LLM_PROVIDER_NAMES:
        wiki = WikipediaProvider()
        result = wiki.ask(question)
        if result.get("found"):
            result = dict(result)
            result["detail"] = ("(LLM unavailable, answered from Wikipedia.)\n"
                                + result.get("detail", ""))
            return result
        return result
    try:
        from spell import correct_text
    except ImportError:
        return result
    corrected, changes = correct_text(question)
    if not changes or corrected.lower() == question.lower():
        return result
    retry = provider.ask(corrected)
    if retry.get("found"):
        retry = dict(retry)
        retry["detail"] = (
            f"Did you mean '{corrected}'? "
            f"(I corrected: {', '.join(f'{a} -> {b}' for a, b in changes)}.)\n"
            + retry.get("detail", "")
        )
        retry["corrected_from"] = question
        retry["spelling_note"] = (
            f"Spelling: {', '.join(f'{a} -> {b}' for a, b in changes)}.")
        return retry
    return result
