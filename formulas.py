"""Curated formula database for Salvino — Phase 2.

Concept: "what is the formula for velocity?" is not a
Wikipedia question — it is a lookup. Searching Wikipedia for
the whole phrase "the formula for velocity" finds no page,
so Salvino must (a) recognise the pattern, (b) check a small
hand-written database of real, standard formulas first, and
(c) only if the formula is not in the database, search
Wikipedia for the *topic alone* ("velocity").

Every entry is a standard textbook formula, written by hand
here — never generated, never guessed. Each entry has a name,
the formula itself, what each symbol means, and a real source
URL (usually the Wikipedia page for that concept).

Return shape for :func:`lookup_formula`::

    {"found": bool, "name": str, "formula": str,
     "variables": str, "source": str, "source_url": str,
     "matched_key": str}
"""

from __future__ import annotations

import difflib
import re

# key (normalised, lower-case) -> entry. Keys include common
# aliases so "speed" finds the velocity entry, etc.
FORMULAS: dict[str, dict] = {
    "velocity": {
        "name": "Velocity",
        "formula": "v = d / t",
        "variables": "v = velocity, d = distance (displacement), t = time",
        "source": "Velocity — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Velocity",
    },
    "speed": {
        "name": "Speed (velocity)",
        "formula": "v = d / t",
        "variables": "v = speed, d = distance, t = time",
        "source": "Velocity — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Velocity",
    },
    "acceleration": {
        "name": "Acceleration",
        "formula": "a = Δv / Δt",
        "variables": "a = acceleration, Δv = change in velocity, Δt = change in time",
        "source": "Acceleration — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Acceleration",
    },
    "force": {
        "name": "Force (Newton's second law)",
        "formula": "F = m · a",
        "variables": "F = force (newtons), m = mass, a = acceleration",
        "source": "Newton's laws of motion — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Newton%27s_laws_of_motion",
    },
    "newton's second law": {
        "name": "Force (Newton's second law)",
        "formula": "F = m · a",
        "variables": "F = force (newtons), m = mass, a = acceleration",
        "source": "Newton's laws of motion — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Newton%27s_laws_of_motion",
    },
    "kinetic energy": {
        "name": "Kinetic energy",
        "formula": "KE = ½ · m · v²",
        "variables": "KE = kinetic energy (joules), m = mass, v = velocity",
        "source": "Kinetic energy — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Kinetic_energy",
    },
    "potential energy": {
        "name": "Gravitational potential energy",
        "formula": "PE = m · g · h",
        "variables": "PE = potential energy, m = mass, g = 9.81 m/s², h = height",
        "source": "Potential energy — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Potential_energy",
    },
    "momentum": {
        "name": "Momentum",
        "formula": "p = m · v",
        "variables": "p = momentum, m = mass, v = velocity",
        "source": "Momentum — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Momentum",
    },
    "ohm's law": {
        "name": "Ohm's law",
        "formula": "V = I · R",
        "variables": "V = voltage (volts), I = current (amps), R = resistance (ohms)",
        "source": "Ohm's law — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Ohm%27s_law",
    },
    "ohms law": {
        "name": "Ohm's law",
        "formula": "V = I · R",
        "variables": "V = voltage (volts), I = current (amps), R = resistance (ohms)",
        "source": "Ohm's law — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Ohm%27s_law",
    },
    "power": {
        "name": "Electric power",
        "formula": "P = V · I",
        "variables": "P = power (watts), V = voltage, I = current",
        "source": "Electric power — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Electric_power",
    },
    "work": {
        "name": "Work",
        "formula": "W = F · d",
        "variables": "W = work (joules), F = force, d = distance",
        "source": "Work (physics) — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Work_(physics)",
    },
    "density": {
        "name": "Density",
        "formula": "ρ = m / V",
        "variables": "ρ = density, m = mass, V = volume",
        "source": "Density — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Density",
    },
    "pressure": {
        "name": "Pressure",
        "formula": "P = F / A",
        "variables": "P = pressure, F = force, A = area",
        "source": "Pressure — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Pressure",
    },
    "frequency": {
        "name": "Frequency",
        "formula": "f = 1 / T",
        "variables": "f = frequency (Hz), T = period (seconds)",
        "source": "Frequency — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Frequency",
    },
    "wavelength": {
        "name": "Wavelength",
        "formula": "λ = v / f",
        "variables": "λ = wavelength, v = wave speed, f = frequency",
        "source": "Wavelength — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Wavelength",
    },
    "quadratic formula": {
        "name": "Quadratic formula",
        "formula": "x = (-b ± √(b² - 4ac)) / 2a",
        "variables": "For ax² + bx + c = 0; a, b, c are coefficients",
        "source": "Quadratic formula — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Quadratic_formula",
    },
    "pythagoras": {
        "name": "Pythagoras' theorem",
        "formula": "a² + b² = c²",
        "variables": "a, b = legs of a right triangle, c = hypotenuse",
        "source": "Pythagorean theorem — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Pythagorean_theorem",
    },
    "pythagorean theorem": {
        "name": "Pythagoras' theorem",
        "formula": "a² + b² = c²",
        "variables": "a, b = legs of a right triangle, c = hypotenuse",
        "source": "Pythagorean theorem — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Pythagorean_theorem",
    },
    "area of a circle": {
        "name": "Area of a circle",
        "formula": "A = π · r²",
        "variables": "A = area, r = radius, π ≈ 3.14159",
        "source": "Area of a circle — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Area_of_a_circle",
    },
    "circumference": {
        "name": "Circumference of a circle",
        "formula": "C = 2 · π · r",
        "variables": "C = circumference, r = radius, π ≈ 3.14159",
        "source": "Circumference — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Circumference",
    },
    "volume of a sphere": {
        "name": "Volume of a sphere",
        "formula": "V = (4/3) · π · r³",
        "variables": "V = volume, r = radius, π ≈ 3.14159",
        "source": "Sphere — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Sphere",
    },
    "distance": {
        "name": "Distance (speed × time)",
        "formula": "d = v · t",
        "variables": "d = distance, v = speed, t = time",
        "source": "Velocity — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Velocity",
    },
    "gravitational force": {
        "name": "Universal gravitation",
        "formula": "F = G · (m₁ · m₂) / r²",
        "variables": "F = force, G = 6.674×10⁻¹¹ N·m²/kg², m₁/m₂ = masses, r = distance",
        "source": "Newton's law of universal gravitation — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Newton%27s_law_of_universal_gravitation",
    },
    "einstein": {
        "name": "Mass-energy equivalence",
        "formula": "E = m · c²",
        "variables": "E = energy, m = mass, c = speed of light (299,792,458 m/s)",
        "source": "Mass–energy equivalence — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Mass%E2%80%93energy_equivalence",
    },
    "mass energy": {
        "name": "Mass-energy equivalence",
        "formula": "E = m · c²",
        "variables": "E = energy, m = mass, c = speed of light (299,792,458 m/s)",
        "source": "Mass–energy equivalence — Wikipedia",
        "source_url": "https://en.wikipedia.org/wiki/Mass%E2%80%93energy_equivalence",
    },
}

# "what is the formula for X" / "formula for X" — extract X.
_FORMULA_RE = re.compile(
    r"(?:what is the formula for|what's the formula for|"
    r"formula for|give me the formula for|the formula for)\s+(.+?)\s*\??$",
    re.IGNORECASE)


def extract_formula_topic(text: str) -> str | None:
    """Topic X from 'what is the formula for X?' — None if no match."""
    m = _FORMULA_RE.search(text.strip())
    if not m:
        return None
    topic = m.group(1).strip().rstrip("?").strip()
    # Drop a leading "the" ("the formula for the velocity").
    topic = re.sub(r"^the\s+", "", topic, flags=re.IGNORECASE)
    return topic or None


def _normalise(topic: str) -> str:
    return re.sub(r"\s+", " ", topic.strip().lower().rstrip("?")).strip()


def lookup_formula(topic: str) -> dict:
    """Look *topic* up in the curated DB (exact, then fuzzy).

    Fuzzy: difflib ratio >= 0.6 against a key, or a key contained
    in the topic ("velocity formula" -> velocity). Never invents:
    ``found`` is False when nothing matches.
    """
    key = _normalise(topic)
    if key in FORMULAS:
        entry = dict(FORMULAS[key])
        entry.update({"found": True, "matched_key": key})
        return entry
    # Contained key, e.g. "the velocity" or "velocity formula".
    for k in FORMULAS:
        if k in key or key in k:
            entry = dict(FORMULAS[k])
            entry.update({"found": True, "matched_key": k})
            return entry
    close = difflib.get_close_matches(key, list(FORMULAS), n=1, cutoff=0.6)
    if close:
        entry = dict(FORMULAS[close[0]])
        entry.update({"found": True, "matched_key": close[0]})
        return entry
    return {"found": False, "name": "", "formula": "", "variables": "",
            "source": "", "source_url": "", "matched_key": ""}
