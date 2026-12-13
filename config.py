"""Configuration for the Phase 0 smart-glasses agent.

Concept: in a real pair of glasses every tunable value (wake word,
display size, battery) lives in one place, so the hardware team and
the software team change the same file instead of hunting through
code. That is what this module is.

Nothing here talks to real hardware yet — Phase 0 is a simulation
that runs in a terminal. The values below are the *targets* the
simulation pretends to have.
"""

from __future__ import annotations

# --- Agent identity -------------------------------------------------------
# Salvino — after Salvino D'Armate, Florence c.1286, credited
# inventor of eyeglasses. A historical (not mythical), niche name,
# chosen Nov 15, 2026.
# To rename: change this one string — every HUD card, greeting and
# log line reads it from here, so nothing else needs editing.
AGENT_NAME: str = "Salvino"

# --- Wake word ------------------------------------------------------------
# In Phase 0 the user types instead of speaking, so the wake word is
# just a text prefix that is stripped before the command is parsed:
#   "hey Salvino, take a photo"  ->  "take a photo"
# In Phase 1 this becomes real wake-word detection (on-device, so the
# glasses do not stream audio to the cloud all day).
WAKE_WORD: str = "hey Salvino"

# --- HUD (the lens display) ----------------------------------------------
# Simulates the waveguide MicroLED HUD: monocular, right eye,
# lower corner, glanceable cards — never a full screen.
# The real lens would show at most a few short lines; the terminal
# renderer enforces the same limit so the agent learns to be brief.
HUD_WIDTH: int = 40          # max characters per HUD line
HUD_MAX_LINES: int = 3       # max body lines per card
HUD_AVATAR: str = "◉"        # placeholder avatar glyph for the agent

# --- Simulated hardware ---------------------------------------------------
# No real battery, camera or sensors exist in Phase 0, so we simulate
# the values the HUD would report. The battery drains a little on
# every photo/record so David can see the state machine work.
SIMULATED_BATTERY_PERCENT: int = 87
BATTERY_DRAIN_PER_CAPTURE: int = 1   # percent, simulated

# --- Camera ----------------------------------------------------------------
# Filenames are placeholders: IMG_YYYYMMDD_HHMMSS_001.jpg etc.
# A real camera would write real files; Phase 0 only writes a
# metadata record to data/captures.json (see camera.py).
CAPTURE_FILENAME_PREFIX: str = "IMG"
VIDEO_FILENAME_PREFIX: str = "VID"
