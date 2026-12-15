# Salvino Phase 7 — Tiered brain + deterministic routing

Built Dec 14, 2026, from the design David approved Dec 13 after
live validation exposed two failures: (1) Bitcoin price answered
from memory despite web_search existing; (2) "que dia es mañana?"
answered about Bitcoin (context contamination).

## What changed

- `routing.py` (new): pure deterministic classifier, run before
  any model. Routes: date (EN+ES, relative + explicit shifts),
  current facts, personal, hard (heuristic), daily.
- `brain.py`: ReasoningBrain now holds tier providers
  (gemini/nemotron/ollama/env). Date route executes date tools
  directly (works with no LLM at all). Current route forces
  web_search first, model composes citing source, history not
  passed; search failure = honest failure, never memory.
  Personal route excludes nemotron. Hard route sends ONLY the
  current message to Nemotron (no history/facts). Daily tier may
  reply `[ESCALATE]` to re-route to Nemotron.
- `llm.py`: NvidiaProvider (NVIDIA NIM OpenAI-compatible,
  NVIDIA_API_KEY / NVIDIA_MODEL default
  nvidia/nemotron-3-ultra-550b-a55b), tier_providers(),
  classify_llm_error() fallback policy, Gemini default model
  gemini-3.5-flash-lite.
- Fallback: connection/429 -> next tier with note in detail +
  `fallback_from` metadata. Invalid key 400/401/403 -> stop,
  honest error card, no silent downgrade (multi-tier only; a
  single injected provider keeps pre-Phase-7 failure behaviour
  so the agent's classifier fallback still works).
- `agent.py`: answer label distinguishes deterministic routing
  from model reasoning.
- Tests: tests/test_phase7.py (14 new). Five pre-existing tests
  updated where they asserted the old model-decided date
  behaviour Phase 7 deliberately replaces; one Gemini model-name
  assertion updated. conftest now strips NVIDIA_* env vars.

## Assumptions / open validation

- Nemotron model id `nvidia/nemotron-3-ultra-550b-a55b` from
  Casper memory, not live-verified; NVIDIA_MODEL overrides.
- Gemini default `gemini-3.5-flash-lite` per Casper config.
- Hard-question heuristic is conservative by design; Phase 8
  eval set should measure routing accuracy.
- Live validation still needed on David's Victus with real
  GEMINI_API_KEY / NVIDIA_API_KEY in env (never in chat/repo):
  Bitcoin search+cite, date-after-Bitcoin, latency per tier.
