"""Camera tests — photo/record state machine + JSON log."""
import json

from camera import Camera


def test_take_photo_returns_record_and_writes_json(tmp_path):
    cam = Camera(data_file=tmp_path / "captures.json")
    record = cam.take_photo()
    assert record["mode"] == "photo"
    assert record["filename"].startswith("IMG_")
    assert record["filename"].endswith(".jpg")
    saved = json.loads((tmp_path / "captures.json").read_text())
    assert len(saved) == 1
    assert saved[0]["filename"] == record["filename"]


def test_record_toggle_starts_then_stops(tmp_path):
    cam = Camera(data_file=tmp_path / "captures.json")
    assert cam.toggle_recording() == "Recording started."
    assert cam.recording is True
    result = cam.toggle_recording()
    assert isinstance(result, dict)
    assert result["mode"] == "video"
    assert result["filename"].startswith("VID_")
    assert cam.recording is False


def test_stop_recording_when_idle_is_safe(tmp_path):
    cam = Camera(data_file=tmp_path / "captures.json")
    assert cam.stop_recording() == "Not recording."


def test_start_recording_twice_is_safe(tmp_path):
    cam = Camera(data_file=tmp_path / "captures.json")
    assert cam.start_recording() == "Recording started."
    assert cam.start_recording() == "Already recording."
