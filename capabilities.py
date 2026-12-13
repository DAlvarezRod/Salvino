"""What Salvino can do — the capabilities tool, Phase 5.

When the user asks "what can you do?" / "que funciones tienes?",
the LLM brain calls this tool instead of Wikipedia (Wikipedia has
no page for that, and guessing is worse than listing). The list is
the real command set — ask, math, formulas, translate, photo/look,
memory, time/date, empathy, teach/missed — in the user's language.
HUD stays short (3 lines max); the full list is the DETAIL.
"""

from __future__ import annotations

_CAPABILITIES_EN = [
    "Answer questions (Wikipedia + sources)",
    "Research the web when I don't know something yet",
    "Solve maths: equations, derivatives, integrals",
    "Formulas: velocity, force, energy, and more",
    "Translate between English and Spanish",
    "Look at images, take photos, record video",
    "Remember facts you tell me",
    "Tell the time and date, in English or Spanish",
    "Listen when you're feeling bad — and talk it through",
    "Learn from misses: 'teach <what you said> -> <intent>'",
]

_CAPABILITIES_ES = [
    "Responder preguntas (Wikipedia + fuentes)",
    "Investigar en internet cuando no sé algo todavía",
    "Resolver matemáticas: ecuaciones, derivadas, integrales",
    "Fórmulas: velocidad, fuerza, energía, y más",
    "Traducir entre inglés y español",
    "Ver imágenes, tomar fotos, grabar video",
    "Recordar datos que me cuentes",
    "Decir la hora y la fecha, en inglés o español",
    "Escuchar cuando te sientes mal — y hablarlo",
    "Aprender de errores: 'teach <lo que dijiste> -> <intent>'",
]


def capabilities_text(lang: str = "en") -> dict:
    """{"hud", "detail", "kind": "capabilities"} in *lang*.

    HUD is the 3-line summary; DETAIL is the full numbered list.
    """
    items = _CAPABILITIES_ES if lang == "es" else _CAPABILITIES_EN
    if lang == "es":
        hud = "Puedo preguntar, calcular y recordar."
        detail = ("Esto es lo que puedo hacer:\n"
                  + "\n".join(f"{i}. {item}"
                              for i, item in enumerate(items, 1))
                  + "\n\nPregúntame algo, o dime 'help' para los comandos.")
    else:
        hud = "I can ask, calculate, and remember."
        detail = ("Here is what I can do:\n"
                  + "\n".join(f"{i}. {item}"
                              for i, item in enumerate(items, 1))
                  + "\n\nAsk me something, or say 'help' for the commands.")
    return {"hud": hud, "detail": detail, "kind": "capabilities"}
