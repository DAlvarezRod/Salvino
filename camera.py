"""Camera state — photo / video without a real camera.

Concept: a camera on glasses is a *state machine*, not just a
button. It is either idle, recording video, or taking a photo, and
every capture is a record: when it happened, what mode, what file
it would be. The UI (HUD) only ever asks this module "take a photo"
or "start/stop recording" and reads the record back.

Phase 0 has no sensor, so no real image bytes exist. Instead every
capture writes a metadata record to ``data/captures.json``::

    {"timestamp": "2026-11-15T17:52:00", "mode": "photo",
     "filename": "IMG_20261115_175200_001.jpg", "recording": false}

That JSON is the contract Phase 1 keeps: when a real camera is
plugged in, it fills the same file with the same fields, plus a real
path — the agent code above it does not change.

Recording is a toggle: ``start_recording`` while already recording
is a no-op with a message, and ``stop_recording`` while idle is
likewise safe. That is deliberate — a button you press by touch on
your temple *will* be double-pressed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from config import CAPTURE_FILENAME_PREFIX, VIDEO_FILENAME_PREFIX


@dataclass
class Camera:
    """Simulated glasses camera. Holds recording state + capture log."""

    data_file: Path = field(
        default_factory=lambda: Path(__file__).parent / "data" / "captures.json"
    )
    recording: bool = False
    recording_started_at: datetime | None = None
    _counter: int = 0

    def __post_init__(self) -> None:
        self.data_file.parent.mkdir(parents=True, exist_ok=True)
        if self.data_file.exists():
            try:
                existing = json.loads(self.data_file.read_text(encoding="utf-8"))
                self._counter = len(existing) if isinstance(existing, list) else 0
            except (json.JSONDecodeError, OSError):
                self._counter = 0

    # -- internal helpers ---------------------------------------------------
    def _next_filename(self, prefix: str, ext: str) -> str:
        self._counter += 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{prefix}_{stamp}_{self._counter:03d}.{ext}"

    def _append_record(self, record: dict) -> dict:
        records = self.list_captures()
        records.append(record)
        self.data_file.write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        return record

    # -- public API -----------------------------------------------------------
    def list_captures(self) -> list[dict]:
        """All capture records saved so far (empty list if none)."""
        if not self.data_file.exists():
            return []
        try:
            data = json.loads(self.data_file.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def take_photo(self) -> dict:
        """Take a photo (simulated). Returns the metadata record."""
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": "photo",
            "filename": self._next_filename(CAPTURE_FILENAME_PREFIX, "jpg"),
            "recording": False,
        }
        return self._append_record(record)

    def start_recording(self) -> str:
        """Start video recording. Safe to call twice."""
        if self.recording:
            return "Already recording."
        self.recording = True
        self.recording_started_at = datetime.now()
        return "Recording started."

    def stop_recording(self) -> dict | str:
        """Stop video recording and save the video record.

        Returns the metadata record, or a message string if nothing
        was recording.
        """
        if not self.recording:
            return "Not recording."
        started = self.recording_started_at or datetime.now()
        duration = int((datetime.now() - started).total_seconds())
        self.recording = False
        self.recording_started_at = None
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mode": "video",
            "filename": self._next_filename(VIDEO_FILENAME_PREFIX, "mp4"),
            "recording": False,
            "duration_seconds": duration,
        }
        return self._append_record(record)

    def toggle_recording(self) -> dict | str:
        """The ``record`` command: start if idle, stop if recording."""
        if self.recording:
            return self.stop_recording()
        return self.start_recording()

    def status(self) -> str:
        """One-line status for the HUD."""
        if self.recording:
            return "● REC — recording video"
        return f"Camera ready — {len(self.list_captures())} capture(s) saved"
