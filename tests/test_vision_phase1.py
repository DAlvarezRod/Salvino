"""Vision Phase 1 tests — real image files, generated in-test."""
from pathlib import Path

import pytest

from vision import _read_jpeg_dimensions, _read_png_dimensions, describe_scene

pytest.importorskip("PIL", reason="Pillow needed for image tests")
from PIL import Image  # noqa: E402


def make_test_image(tmp_path, name="test.png", size=(120, 80), colour=(255, 0, 0)):
    path = tmp_path / name
    img = Image.new("RGB", size, colour)
    # A white block so a second colour shows up in the histogram.
    for x in range(0, 20):
        for y in range(0, 20):
            img.putpixel((x, y), (255, 255, 255))
    img.save(path)
    return path


def test_real_png_analysis(tmp_path):
    path = make_test_image(tmp_path)
    scene = describe_scene(str(path))
    assert scene["detected"] is True
    assert scene["objects"] == []  # no VLM yet — no objects claimed
    assert "PNG 120x80" in scene["summary"]
    assert "bytes" in scene["summary"]
    assert "#ff0000" in scene["summary"]  # dominant colour, red
    assert "not a VLM yet" in scene["summary"]


def test_real_jpeg_analysis(tmp_path):
    path = make_test_image(tmp_path, name="test.jpg", size=(64, 64))
    scene = describe_scene(str(path))
    assert scene["detected"] is True
    assert "JPEG 64x64" in scene["summary"]


def test_missing_image_file(tmp_path):
    scene = describe_scene(str(tmp_path / "nope.png"))
    assert scene["detected"] is False
    assert "not found" in scene["summary"].lower()


def test_user_described_text_still_not_detection():
    scene = describe_scene("a red bike by a door")
    assert scene["detected"] is False
    assert scene["objects"] == []
    assert "User-described" in scene["summary"]


def test_stdlib_png_dimensions():
    # Minimal 1x1 PNG header bytes (IHDR only, enough for the parser).
    import struct
    import zlib
    ihdr = struct.pack(">IIBBBBB", 3, 2, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    data = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(chunk)) + chunk
            + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF))
    assert _read_png_dimensions(data) == (3, 2)
    assert _read_png_dimensions(b"not a png") is None


def test_stdlib_jpeg_dimensions():
    # Minimal JPEG: SOI + SOF0 with height 5, width 7.
    data = (b"\xff\xd8" + b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            + b"\xff\xc0\x00\x11\x08\x00\x05\x00\x07\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01")
    assert _read_jpeg_dimensions(data) == (7, 5)
