# Phase 11 — Voice properly

## What was built

- **PC voice loop** (`voice.py`, `python agent.py --voice`):
  continuous mic frames (sounddevice, 16 kHz mono, 80 ms frames)
  → wake detection → record until silence (energy VAD,
  640 ms trailing silence, 30 s cap) → transcribe
  (faster-whisper local first; SpeechRecognition/Google only as
  a labelled fallback) → normal `Agent.handle()` pipeline →
  spoken reply (pyttsx3; print-only and labelled if absent).
  Listening indicator always printed; `mute` / `unmute` /
  `stop listening` by voice; Ctrl+C stops. **Audio is processed
  in memory and never stored.**
- **Phone mic live** (`static/index.html`): Web Speech API
  recognition with es-CO/en-US toggle, interim transcript in the
  input box, final transcript to `/ask`, `speechSynthesis`
  spoken reply with on/off toggle, both preferences persisted.
  Unsupported browser or insecure origin → honest message, not
  a dead button.
- **Self-signed HTTPS** (`make_cert.py`): browsers block the mic
  on plain `http://<LAN-IP>`. The script generates
  `certs/key.pem` + `certs/cert.pem` (SANs: localhost,
  127.0.0.1, `--host` IPs/hostnames) via `cryptography`, or
  prints exact openssl fallback commands. `certs/` gitignored.
- **`requirements-voice.txt`** separate from base requirements:
  openwakeword, sounddevice, faster-whisper, pyttsx3,
  cryptography. All imports lazy; CI/base install unchanged.
- Phase 1 `listen` command and `listen_once` API preserved.

## The wake-word reality (read this)

openWakeWord ships pretrained models — `hey_jarvis`, `alexa`,
`hey_mycroft`, etc. **There is no pretrained "hey Salvino"
model, and none can be downloaded.** David asked for
openWakeWord now to avoid transcript-fallback latency; what
ships is the honest architecture around that fact:

1. **Custom model** — `SALVINO_WAKE_MODEL=path/to/hey_salvino.onnx`
   (or `.tflite`): the real "hey Salvino", on-device, low
   latency. This is the end state; it needs training (below).
2. **Placeholder** — openwakeword installed, no custom model:
   pretrained `hey_jarvis`, clearly labelled PLACEHOLDER in the
   terminal. Saying "hey Jarvis" wakes Salvino today with true
   on-device wake detection and its latency benefit.
3. **Transcript fallback** — no openwakeword: every utterance
   is transcribed and checked for "hey Salvino" / "oye
   salvino" / "hola salvino". Zero setup, highest latency/CPU,
   labelled as fallback.

A `SALVINO_WAKE_MODEL` pointing at a missing file, or set
without the openwakeword package, produces a loud warning and
falls back — never a silent claim. Threshold tunable via
`SALVINO_WAKE_THRESHOLD` (default 0.5); refractory window
suppresses double-fires on one utterance.

## Training the real "hey Salvino" model (next step, David's)

openWakeWord custom models are trained mostly on synthetic data:

1. **Generate positives**: use openWakeWord's synthetic-data
   pipeline (Piper TTS voices) to render thousands of
   "hey Salvino" clips across voices/speeds/pitches; add
   Spanish-accented variants — the model must fire for David's
   actual voice, so record ~50–100 real samples too and mix
   them in for validation at minimum.
2. **Negatives**: openWakeWord provides large negative/background
   datasets (speech, noise, music); add hard negatives like
   "hey Salvador", "salvino" alone, "hey" + similar names.
3. **Augment**: room impulse responses, background noise,
   volume variation — glasses live in kitchens and streets.
4. **Train** with openWakeWord's training notebook/scripts
   (feature extraction → small classifier head), export `.onnx`.
5. **Validate like an eval**: false accepts per hour on hours of
   background audio (target < 1/hour, the Phase 8 metric),
   false rejects on David's real samples; tune
   `SALVINO_WAKE_THRESHOLD` from that curve, not vibes.
6. **Ship**: `setx SALVINO_WAKE_MODEL "C:\Proyectos\Salvino\models\hey_salvino.onnx"`,
   restart voice mode — placeholder label disappears.

Until step 6, "hey Jarvis" is the placeholder and the UI says so.

## Run it (Windows / PowerShell)

```powershell
cd C:\Proyectos\Salvino
pip install -r requirements-voice.txt
python agent.py --voice
# say "hey Jarvis" (placeholder) — or "hey Salvino" in transcript fallback
```

Phone mic (https required):

```powershell
python make_cert.py --host 192.168.1.145
uvicorn server:app --host 0.0.0.0 --port 8000 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
# iPhone: https://192.168.1.145:8000 — accept the one-time
# self-signed warning, re-enter token (new origin), tap 🎙
```

## Honest limits

- No "hey Salvino" wake model exists yet — placeholder or
  transcript fallback until trained (above).
- Energy VAD is simple: loud rooms can false-trigger recording;
  Silero VAD is the upgrade if that bites.
- faster-whisper `small` on CPU (env `SALVINO_WHISPER_MODEL`)
  takes seconds per utterance; first run downloads the model.
- pyttsx3 uses Windows system voices — functional, not a
  designed Salvino voice identity yet.
- Phone speech recognition quality/availability is the
  browser's (Safari/Chrome); unsupported browsers get an honest
  message and typing still works.
- Self-signed cert = browser warning once per device; the
  token is re-asked on the https origin.
- Voice answers speak the HUD card body (detail when truncated);
  sources/labels are visual-only by design.
