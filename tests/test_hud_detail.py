"""HUD DETAIL-rule tests — long answers stay out of the card."""
from hud import render_detail, render_response_with_detail


def test_render_detail_appends_below_card():
    card = "CARD"
    out = render_detail(card, "Full answer goes here.", "https://example.com/x")
    assert out.startswith("CARD\n\nDETAIL:\n")
    assert "Full answer goes here." in out
    assert "Source: https://example.com/x" in out


def test_response_with_detail_card_body_stays_short():
    out = render_response_with_detail(
        "Salvino", "Ask",
        "Photosynthesis is a system of biological processes.",
        "Photosynthesis is a system of biological processes. " * 10,
        "https://en.wikipedia.org/wiki/Photosynthesis")
    card, _, detail = out.partition("\n\nDETAIL:")
    # The card itself must still be a small 3-line HUD card.
    assert card.count("\n") <= 6  # borders + header + up to 3 body lines
    # The long answer lives only in the DETAIL block.
    assert detail.count("Photosynthesis is a system") >= 2


def test_response_without_detail_is_just_a_card():
    out = render_response_with_detail("Salvino", "Time", "12:00")
    assert "DETAIL" not in out
