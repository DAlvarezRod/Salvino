"""Vision — real basic image analysis in Phase 1.

Concept: the glasses have a 12MP camera, but a camera is not
vision. Vision is a separate step: something looks at a frame and
returns structured facts. Phase 1 still has NO vision-language
model (VLM), so it does NOT claim to recognise objects or read
text. What it *does* do, for real, is read an image file and
report facts that are actually in the file: format, pixel size,
file size, and dominant colours (when Pillow is installed).

The return shape is unchanged from Phase 0::

    {
        "objects":   list[str],  # detected objects (empty — no VLM yet)
        "text_seen": str,        # text read in the scene ("" — no OCR yet)
        "summary":   str,        # one-line, honest summary
        "source":    str,        # what was actually given
        "detected":  bool,       # True ONLY when real analysis ran
    }

``detected`` is the honesty flag:
- True  — a real image file was opened and measured.
- False — user-described text (not a detection), a missing file,
  or an unreadable file.

Phase 2 hook (TODO in ``describe_scene``): load a VLM, send it
the frame, fill ``objects`` / ``text_seen`` from its reply, and
keep this same dict shape — ``agent.py`` does not need to change.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def is_image_path(source: str) -> bool:
    """Return True if *source* looks like an image file path."""
    return Path(source.strip()).suffix.lower() in IMAGE_SUFFIXES


def _read_png_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse width/height from a PNG IHDR chunk (stdlib only)."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _read_jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """Parse width/height from a JPEG SOF marker (stdlib only)."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):  # SOF0/1/2: precision + H + W
            height, width = struct.unpack(">HH", data[i + 5:i + 9])
            return width, height
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        i += 2 + length
    return None


def _stdlib_dimensions(path: Path) -> tuple[str, tuple[int, int] | None]:
    """Format + dimensions without Pillow (PNG/JPEG only)."""
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "PNG", _read_png_dimensions(data)
    if suffix in (".jpg", ".jpeg"):
        return "JPEG", _read_jpeg_dimensions(data)
    return suffix.lstrip(".").upper(), None


def _dominant_colors(path: Path, limit: int = 3) -> list[tuple[str, int]]:
    """Top dominant colours as (hex, percent). Requires Pillow.

    Downscales to a small thumbnail first (fast, and a 12MP photo
    does not need full resolution for a colour histogram), then
    counts colours. Returns [] when Pillow is missing.
    """
    try:
        from PIL import Image
    except ImportError:
        return []
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((64, 64))
        pixels = list(img.getdata())
    counts: dict[tuple[int, int, int], int] = {}
    for px in pixels:
        counts[px] = counts.get(px, 0) + 1
    total = max(1, len(pixels))
    top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [(f"#{r:02x}{g:02x}{b:02x}", round(100 * n / total))
            for (r, g, b), n in top]


def _analyse_image_file(path: Path) -> dict:
    """Real analysis of an existing image file. ``detected=True``."""
    size_bytes = path.stat().st_size
    colours = _dominant_colors(path)
    try:
        from PIL import Image
        with Image.open(path) as img:
            fmt = (img.format or path.suffix.lstrip(".").upper())
            dims = img.size  # (width, height)
        pil_available = True
    except ImportError:
        fmt, dims = _stdlib_dimensions(path)
        pil_available = False
    except Exception:
        fmt, dims = _stdlib_dimensions(path)
        pil_available = False

    dims_text = f"{dims[0]}x{dims[1]}" if dims else "size unknown"
    parts = [f"{fmt} {dims_text}, {size_bytes:,} bytes"]
    if colours:
        parts.append("colours: " + ", ".join(
            f"{hexcode} {pct}%" for hexcode, pct in colours))
    elif not pil_available:
        parts.append("(install Pillow for colour analysis)")
    parts.append("Basic image analysis — not a VLM yet.")
    return {
        "objects": [],
        "text_seen": "",
        "summary": ". ".join(parts),
        "source": str(path),
        "detected": True,
    }


class VLMProvider:
    """Real vision-language model, Phase 2 hook — live when a key is set.

    Sends the image (base64) to an OpenAI-compatible vision
    endpoint (``/chat/completions`` with an image_url part).
    Key/model/base URL come only from env:
    OPENAI_API_KEY / LLM_API_KEY, LLM_VISION_MODEL (default
    ``gpt-4o-mini``), LLM_BASE_URL (default OpenAI).
    With no key, ``available()`` is False and nothing is sent —
    ``describe_scene`` keeps its Phase 1 basic facts and says
    so. ``objects`` / ``text_seen`` are filled ONLY from a real
    model reply; a failed call returns None and the basic facts
    stand on their own.
    """

    name = "vlm"

    def __init__(self, urlopen=None) -> None:
        self._urlopen = urlopen
        self.api_key = (os.environ.get("OPENAI_API_KEY")
                        or os.environ.get("LLM_API_KEY") or "")
        self.model = os.environ.get("LLM_VISION_MODEL", "gpt-4o-mini")
        self.base_url = os.environ.get(
            "LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def available(self) -> bool:
        return bool(self.api_key)

    def describe(self, path: Path) -> dict | None:
        """Describe *path* with the VLM. None on any failure."""
        if not self.available():
            return None
        try:
            raw = base64.b64encode(path.read_bytes()).decode("ascii")
            suffix = path.suffix.lower().lstrip(".") or "png"
            mime = {"jpg": "jpeg", "jpeg": "jpeg"}.get(suffix, suffix)
            body = json.dumps({
                "model": self.model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text",
                         "text": "Describe this image briefly. List the "
                                 "main objects you see (comma-separated) "
                                 "and any text visible in it. Reply as: "
                                 "Objects: ... | Text: ... | Summary: ..."},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/{mime};base64,{raw}"}},
                    ],
                }],
                "max_tokens": 200,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"},
                method="POST")
            opener = self._urlopen or urllib.request.urlopen
            with opener(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            objects: list[str] = []
            text_seen = ""
            summary = text
            for part in text.split("|"):
                part = part.strip()
                if part.lower().startswith("objects:"):
                    objects = [o.strip() for o in part[8:].split(",") if o.strip()]
                elif part.lower().startswith("text:"):
                    text_seen = part[5:].strip()
                elif part.lower().startswith("summary:"):
                    summary = part[8:].strip()
            return {"objects": objects, "text_seen": text_seen,
                    "summary": summary, "source": "VLM",
                    "detected": True}
        except Exception:
            return None


def describe_scene(source: str, vlm=None) -> dict:
    """Describe a scene — real file analysis, or labelled user text.

    - ``look <image path>``: opens the file, measures it for real.
      ``detected`` is True only when that measurement succeeded.
    - ``look <text description>``: echoes what the USER said,
      labelled user-described, ``detected`` False — not a detection.
    """
    source = source.strip()
    if not source:
        return {
            "objects": [],
            "text_seen": "",
            "summary": "No scene given. Try: look <description or image path>",
            "source": "",
            "detected": False,
        }

    if is_image_path(source):
        path = Path(source).expanduser()
        if not path.exists():
            return {
                "objects": [],
                "text_seen": "",
                "summary": f"Image file not found: '{source}'.",
                "source": source,
                "detected": False,
            }
        try:
            result = _analyse_image_file(path)
        except (OSError, ValueError) as exc:
            return {
                "objects": [],
                "text_seen": "",
                "summary": f"Could not read image '{source}': {exc}.",
                "source": source,
                "detected": False,
            }
        # Phase 2: VLM, when a key is configured. The basic facts
        # above always stand; the VLM only *adds* objects / text
        # from a real reply, and only then is it labelled VLM.
        vlm = vlm if vlm is not None else VLMProvider()
        if vlm.available():
            seen = vlm.describe(path)
            if seen:
                result = dict(result)
                result["objects"] = seen.get("objects") or []
                result["text_seen"] = seen.get("text_seen") or ""
                result["summary"] = (
                    result["summary"] + " VLM: " + seen.get("summary", ""))
                result["source"] = "image + VLM"
        return result

    # Plain-text description: echo what the USER said, labelled as
    # user-described, not camera-detected. We do not parse it into
    # fake "objects" — that would be inventing a detection.
    return {
        "objects": [],
        "text_seen": "",
        "summary": f"User-described scene: {source} (not camera-detected)",
        "source": source,
        "detected": False,
    }


def format_scene_for_hud(scene: dict) -> str:
    """One short line for the HUD from a ``describe_scene`` result."""
    if scene["detected"] and scene["objects"]:
        return "I see: " + ", ".join(scene["objects"])
    return scene["summary"]
