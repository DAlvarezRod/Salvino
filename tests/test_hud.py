"""HUD tests — the lens must never overflow."""
from hud import render_card, render_response, truncate_line, wrap_to_hud_lines


def test_truncate_short_line_unchanged():
    assert truncate_line("hello", 40) == "hello"


def test_truncate_long_line_adds_ellipsis_within_width():
    line = truncate_line("a" * 50, 40)
    assert len(line) == 40
    assert line.endswith("...")


def test_truncate_exact_width_unchanged():
    assert truncate_line("x" * 40, 40) == "x" * 40


def test_wrap_limits_to_three_lines():
    text = "word " * 40  # far more than 3 lines of 40 chars
    lines = wrap_to_hud_lines(text)
    assert len(lines) <= 3
    assert all(len(line) <= 40 for line in lines)


def test_wrap_long_text_ends_with_ellipsis():
    lines = wrap_to_hud_lines("word " * 40)
    assert lines[-1].endswith("...")


def test_render_card_caps_body_at_three_lines():
    card = render_card("Test", ["one", "two", "three", "four", "five"])
    # 'four' and 'five' must not appear as body lines.
    assert "four" not in card
    assert "five" not in card
    assert "one" in card and "three" in card


def test_render_card_lines_never_exceed_width():
    card = render_response(
        "Salvino", "Test",
        "This is a very long answer that should be wrapped and cut "
        "so it never overflows the simulated waveguide lens display.",
    )
    for line in card.splitlines():
        assert len(line) <= 44  # 40 chars + "| " + " |" border
