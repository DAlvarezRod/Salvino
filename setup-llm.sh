#!/bin/sh
# setup-llm.sh — one-command setup for Salvino's LLM brain (Phase 5).
#
# This is the step that makes Salvino think by itself, for free, on
# your own machine: it checks for Ollama (the free local LLM runner),
# pulls the llama3.2:3b model, and prints the env var Salvino reads.
# Run it once, then run Salvino:
#
#   sh setup-llm.sh
#   OLLAMA_BASE_URL=http://localhost:11434 python3 agent.py
#
# If you already have a Gemini key (the one Casper uses), you can skip
# Ollama entirely: export GEMINI_API_KEY instead. Ollama wins when
# both are set, because it is free and local.
#
# Requirements: macOS/Linux, internet for the model download (~2 GB).

echo "Salvino — LLM brain setup"
echo "========================="

if ! command -v ollama >/dev/null 2>&1; then
    echo ""
    echo "Ollama is not installed yet."
    echo "  1. Install it from https://ollama.com/download"
    echo "     (macOS/Linux one-liner: curl -fsSL https://ollama.com/install.sh | sh)"
    echo "  2. Then run this script again."
    echo ""
    echo "Alternative — use your Gemini key instead:"
    echo "  export GEMINI_API_KEY=\"your-key-from-aistudio.google.com\""
    echo "  then run: python3 agent.py"
    exit 1
fi

echo "Ollama found. Pulling the model (llama3.2:3b, ~2 GB, once only)..."
if ! ollama pull llama3.2:3b; then
    echo ""
    echo "The model download failed. Check your internet and try again:"
    echo "  ollama pull llama3.2:3b"
    exit 1
fi

echo ""
if ollama list 2>/dev/null | grep -q "llama3.2:3b"; then
    echo "Model is there."
else
    echo "Could not see llama3.2:3b in 'ollama list'. Try: ollama list"
    exit 1
fi

echo ""
echo "Done. Salvino's LLM brain is ready."
echo "If Salvino ever says \"Ollama unreachable\", start the server first:"
echo "  ollama serve"
echo "(in a second terminal), then run Salvino."
echo ""
echo "Next step:"
echo "  export OLLAMA_BASE_URL=http://localhost:11434"
echo "  python3 agent.py"
echo "  hola Salvino"
echo "  que dia es manana?"
echo "  me siento triste"
