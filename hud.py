"""HUD renderer — what the lens would show.

Concept: a waveguide display is *transparent* and small. You cannot
show a paragraph on it — the wearer still has to see the real world.
Real AR glasses therefore use "glanceable cards": a title, 2-3 short
lines, high contrast, in the lower corner of one eye, and then the
card disappears.

This module simulates that constraint in the terminal:
- every line is truncated to ``HUD_WIDTH`` characters (~40)
- a card holds at most ``HUD_MAX_LINES`` body lines (3)
- anything longer is cut with an ellipsis, never wrapped into a
  fourth line — the agent must learn to answer briefly.

The box is drawn with plain ASCII so it renders the same in any
terminal, the same way a HUD must render the same in any light.
"""

from __future__ import annotations

import textwrap

from config import HUD_AVATAR, HUD_MAX_LINES, HUD_WIDTH


def truncate_line(text: str, width: int = HUD_WIDTH) -> str:
    """Truncate one line to *width* chars, adding '...' if cut.

    A line exactly *width* long is left alone. Anything longer is
    shortened to ``width - 3`` chars plus ``...`` so the total stays
    within the limit.
    """
    text = text.strip()
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def wrap_to_hud_lines(text: str, width: int = HUD_WIDTH,
                      max_lines: int = HUD_MAX_LINES) -> list[str]:
    """Wrap *text* into at most *max_lines* HUD lines.

    Uses :func:`textwrap.wrap` so words are not split mid-word, then
    truncates each line and drops everything past the limit. If text
    was cut, the last visible line ends with ``...``.
    """
    if not text.strip():
        return [""]
    wrapped = textwrap.wrap(text, width=width) or [""]
    lines = [truncate_line(line, width) for line in wrapped[:max_lines]]
    if len(wrapped) > max_lines and lines:
        last = lines[-1]
        # Make room for the ellipsis inside the width limit.
        lines[-1] = truncate_line(last[: max(0, width - 3)], width)
        if not lines[-1].endswith("..."):
            lines[-1] = lines[-1][: max(0, width - 3)] + "..."
    return lines


def render_card(title: str, body_lines: list[str],
                agent_name: str = "Salvino",
                width: int = HUD_WIDTH,
                max_lines: int = HUD_MAX_LINES) -> str:
    """Render a glanceable HUD card.

    Layout (simulated lens, monocular lower-corner card)::

        +------------------------------+
        | ◉ Salvino | TITLE         |
        +------------------------------+
        | line 1                       |
        | line 2                       |
        | line 3                       |
        +------------------------------+

    ``title`` is upper-cased and truncated; ``body_lines`` are
    truncated to *width* and capped at *max_lines*.
    """
    inner = width
    border = "+" + "-" * (inner + 2) + "+"
    header_text = truncate_line(f"{HUD_AVATAR} {agent_name} | {title.upper()}",
                                inner)
    lines = [border, f"| {header_text:<{inner}} |", border]
    for line in body_lines[:max_lines]:
        lines.append(f"| {truncate_line(line, inner):<{inner}} |")
    lines.append(border)
    return "\n".join(lines)


def render_response(agent_name: str, title: str, text: str) -> str:
    """Convenience wrapper: wrap free text into a HUD card."""
    return render_card(title, wrap_to_hud_lines(text), agent_name=agent_name)


def render_error(agent_name: str, text: str) -> str:
    """Render an error / unknown-command card."""
    return render_response(agent_name, "Hmm", text)


def render_detail(card: str, detail: str, source_url: str = "") -> str:
    """Append a DETAIL block below a HUD card.

    HUD discipline (Phase 1): long answers stay OUT of the 3x40
    card. The card shows only the short summary; the full answer
    goes here, under the card, as plain text — the terminal
    equivalent of "tap for more" on the real lens. ``detail`` is
    wrapped at 78 chars, never truncated silently.
    """
    lines = ["", "DETAIL:"]
    if detail:
        # Wrap line by line so intentional line breaks (steps,
        # "Answer / Why / Sources") survive — textwrap.wrap on the
        # whole block would merge them into one paragraph.
        for raw_line in detail.split("\n"):
            if not raw_line.strip():
                lines.append("")
            else:
                lines.extend(textwrap.wrap(raw_line, width=78) or [raw_line])
    if source_url:
        lines.append(f"Source: {source_url}")
    return card + "\n" + "\n".join(lines)


def render_response_with_detail(agent_name: str, title: str, summary: str,
                                detail: str = "", source_url: str = "") -> str:
    """HUD card (short summary) + DETAIL block (full answer)."""
    card = render_response(agent_name, title, summary)
    if not detail and not source_url:
        return card
    return render_detail(card, detail, source_url)
