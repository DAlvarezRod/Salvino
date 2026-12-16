"""Make the project root importable when pytest runs from anywhere,
and keep the suite hermetic.

Hermeticity (Phase 5 v2c): the suite must pass identically whether
or not a real LLM is installed on the machine running it. David
ran it on Windows after ``setup-llm.bat`` had persisted
``OLLAMA_BASE_URL`` with ``setx``: every ``Agent()`` built a
``ReasoningBrain()`` that picked up the REAL llama3.2:3b, and 40
tests failed in 391 seconds because the model answered in its own
words (often in Spanish) instead of the deterministic strings the
tests assert. The tests never set that up — they just read the
real environment.

So every test runs under this autouse fixture:

* All LLM / network environment variables are removed, so
  ``default_llm_provider()`` can never see a real Ollama, Gemini,
  or OpenAI key. A test that needs an LLM must inject a fake
  provider object (the existing ``WikiOK`` / ``ScriptedNativeLLM``
  doubles) — never via env. Tests that set env themselves with
  ``monkeypatch`` still work: they run after this fixture.
* ``urllib.request.urlopen`` is replaced with a stub that raises
  ``URLError`` ("network disabled in tests"). Every real network
  call in the codebase goes through that one function at call
  time, and every caller already handles ``URLError`` honestly
  (Wikipedia / MyMemory return "unreachable", never a crash).
  Tests that pass their own fake ``urlopen`` are unaffected.
* The shared ``data/`` files (``conversation.json``,
  ``missed.json``, ``captures.json``, ``memory.json``,
  ``intents.json``) are reset to a clean slate before each test
  and restored afterwards. ``Agent()`` defaults to those files,
  so without this, exchanges recorded by one test leak into the
  next test's brain history — that is how "blorp" once answered
  about photosynthesis on David's machine: the brain was fed
  stale photosynthesis exchanges from earlier tests.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

# Every env var the code reads to find an LLM, a vision model, a
# phone, or a network service. If a new one is added to the code,
# add it here — a test must never see the developer's real setup.
_LLM_ENV_VARS = (
    "OLLAMA_BASE_URL",
    "LLM_BASE_URL",
    "LLM_PROVIDER",
    "OLLAMA_MODEL",
    "LLM_MODEL",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_EMBED_MODEL",
    "NVIDIA_API_KEY",
    "NVIDIA_MODEL",
    "OPENAI_API_KEY",
    "LLM_API_KEY",
    "LLM_VISION_MODEL",
    "SALVINO_LLM_TIMEOUT",
    "SALVINO_MAX_TOOL_ITERATIONS",
    "SALVINO_PHONE_URL",
    "SALVINO_TOKEN",
    "SALVINO_WAKE_MODEL",
    "SALVINO_WAKE_THRESHOLD",
    "SALVINO_WHISPER_MODEL",
    "MYMEMORY_EMAIL",
)

# Files under data/ that tests must see empty at the start of every
# test (temporal state, not seed data). memory.json (seeded facts
# about David) and intents.json (training data) are left as they
# are, but still snapshotted + restored because `teach` appends
# to intents.json during its test.
_PRISTINE_DATA = {
    "conversation.json": {"exchanges": []},
    "missed.json": {"misses": []},
    "captures.json": [],
}

_DATA_FILES = (
    "conversation.json",
    "missed.json",
    "captures.json",
    "memory.json",
    "intents.json",
    # Phase 9: the SQLite memory store. Snapshotted/restored
    # like the JSON files and deleted before each test, so
    # episodes/profile from one test never leak into another
    # (and the developer's real salvino.db is never touched).
    "salvino.db",
)


def _data_dirs() -> list[Path]:
    """The data/ dirs the code can read, deduped.

    The code uses paths relative to the working directory
    (``data/conversation.json``), so the CWD one is authoritative;
    the project-root one is included in case pytest was launched
    from elsewhere.
    """
    dirs: list[Path] = []
    for cand in (Path.cwd() / "data", Path(__file__).parent.parent / "data"):
        if cand not in dirs:
            dirs.append(cand)
    return dirs


def _blocked_urlopen(*args, **kwargs):
    """Stand-in for urllib.request.urlopen during tests.

    Raises URLError — the same failure a dead network produces —
    so every caller handles it with its honest "unreachable"
    path. If this ever fires, a test is trying to make a real
    network call: inject a fake urlopen instead.
    """
    raise urllib.error.URLError(
        "network disabled in tests — inject a fake urlopen")


@pytest.fixture(autouse=True)
def _hermetic_salvino(monkeypatch):
    # 1. No real LLM / network config leaks in from the environment.
    saved_env = {var: os.environ[var]
                 for var in _LLM_ENV_VARS
                 if var in os.environ}
    for var in _LLM_ENV_VARS:
        os.environ.pop(var, None)
    # 2. No real network, even if a provider is constructed.
    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)
    # 3. Clean shared data files per test, restored afterwards.
    snapshots: dict[Path, bytes | None] = {}
    for data_dir in _data_dirs():
        for name in _DATA_FILES:
            path = data_dir / name
            snapshots[path] = path.read_bytes() if path.exists() else None
        for name, pristine in _PRISTINE_DATA.items():
            path = data_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(pristine, indent=2),
                            encoding="utf-8")
        # Phase 9: no pre-existing episode store in tests.
        try:
            (data_dir / "salvino.db").unlink()
        except OSError:
            pass
    yield
    for path, content in snapshots.items():
        if content is None:
            try:
                path.unlink()
            except OSError:
                pass
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    for var in _LLM_ENV_VARS:
        os.environ.pop(var, None)
    os.environ.update(saved_env)
