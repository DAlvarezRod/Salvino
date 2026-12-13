@echo off
REM setup-llm.bat — one-command setup for Salvino's LLM brain (Phase 5).
REM
REM This is the step that makes Salvino think by itself, for free, on
REM your own machine: it installs nothing by itself, it checks for
REM Ollama (the free local LLM runner), pulls the llama3.2:3b model,
REM and sets the env var Salvino reads. Run it once, then run Salvino:
REM
REM   setup-llm.bat
REM   python agent.py
REM
REM If you already have a Gemini key (the one Casper uses), you can
REM skip Ollama entirely: set GEMINI_API_KEY instead and Salvino will
REM use Gemini. Ollama wins when both are set, because it is free
REM and local.
REM
REM Requirements: Windows, internet for the model download (~2 GB).

echo Salvino — LLM brain setup
echo =========================

where ollama >nul 2>nul
if errorlevel 1 (
    echo.
    echo Ollama is not installed yet.
    echo   1. Download it from https://ollama.com/download
    echo   2. Install it, then run this script again.
    echo.
    echo Alternative — use your Gemini key instead:
    echo   setx GEMINI_API_KEY "your-key-from-aistudio.google.com"
    echo   then close and reopen this window and run: python agent.py
    exit /b 1
)

echo Ollama found. Pulling the model (llama3.2:3b, ~2 GB, once only)...
ollama pull llama3.2:3b
if errorlevel 1 (
    echo.
    echo The model download failed. Check your internet and try again:
    echo   ollama pull llama3.2:3b
    exit /b 1
)

echo.
echo Setting OLLAMA_BASE_URL for future sessions...
setx OLLAMA_BASE_URL "http://localhost:11434" >nul
set OLLAMA_BASE_URL=http://localhost:11434

echo.
echo Checking the model is there...
ollama list | findstr /C:"llama3.2:3b" >nul
if errorlevel 1 (
    echo Could not see llama3.2:3b in 'ollama list'. Try: ollama list
    exit /b 1
)

echo.
echo Done. Salvino's LLM brain is ready.
echo If Salvino ever says "Ollama unreachable", start the server first:
echo   ollama serve
echo (in a second window), then run Salvino.
echo.
echo Next step:
echo   python agent.py
echo   hola Salvino
echo   que dia es manana?
echo   me siento triste
