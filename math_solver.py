"""Real maths solver for Salvino — Phase 1.5.

Concept: Wikipedia can tell you *about* maths, but it cannot
*solve* your equation. So Salvino now has a real solver, not a
lookup. The engine is SymPy (a real computer-algebra system):
it manipulates symbols, it does not guess numbers.

- If SymPy is installed, every solve uses it and the DETAIL block
  shows the steps (equation -> factored form -> solutions, or
  integrand -> antiderivative -> value).
- If SymPy is missing, arithmetic only falls back to a safe AST
  calculator (``ast`` parsing, never ``eval()``) and anything
  symbolic says honestly "install sympy".
- If SymPy genuinely cannot solve something, Salvino says so and
  suggests the form — it never invents a number.

Return shape (stable for ``agent.py``)::

    {
        "answer":  str | None,  # short final answer for the HUD
        "detail":  str,         # steps, one per line
        "kind":    str,         # arithmetic / solve / system / derivative
                                # / integral / limit / simplify / matrix
        "found":   bool,
        "error":   str,
    }

Routing (see :func:`is_math_input`): ``calc``, ``solve``,
``derivative of ...``, ``integral of ...``, ``limit ...``,
``simplify ...``, ``determinant``/``inverse``, and bare maths
like ``2+2 * 3`` or ``solve x^2 - 4 = 0`` or ``what is 2+2``.
"""

from __future__ import annotations

import ast
import operator as _op
import re

try:
    import sympy as _sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )
    _HAS_SYMPY = True
except ImportError:  # pragma: no cover - exercised by fallback tests
    _sympy = None  # type: ignore
    _HAS_SYMPY = False

_SYMBOLS = ("x", "y", "z", "t")


def has_sympy() -> bool:
    return _HAS_SYMPY


# --- Safe AST arithmetic fallback (no SymPy) ------------------------------
_AST_OPS = {
    ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul,
    ast.Div: _op.truediv, ast.Mod: _op.mod, ast.Pow: _op.pow,
    ast.USub: _op.neg, ast.UAdd: _op.pos, ast.FloorDiv: _op.floordiv,
}
_AST_FUNCS = {"sqrt": __import__("math").sqrt, "sin": __import__("math").sin,
              "cos": __import__("math").cos, "tan": __import__("math").tan,
              "log": __import__("math").log, "exp": __import__("math").exp,
              "abs": abs}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate an arithmetic AST node. No names, no calls except a
    small allow-list of maths functions. Never ``eval()``."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _AST_OPS:
        return _AST_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _AST_OPS:
        return _AST_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _AST_FUNCS and len(node.args) == 1:
        return _AST_FUNCS[node.func.id](_safe_eval(node.args[0]))
    raise ValueError("not a plain arithmetic expression")


def _arithmetic_fallback(expr: str) -> dict:
    """Arithmetic without SymPy — only when the input is pure numbers."""
    try:
        value = _safe_eval(ast.parse(expr, mode="eval"))
    except Exception as exc:
        return {"answer": None, "detail": f"Could not evaluate '{expr}': {exc}",
                "kind": "arithmetic", "found": False, "error": str(exc)}
    if value == int(value):
        value = int(value)
    return {"answer": str(value), "detail": f"{expr} = {value}",
            "kind": "arithmetic", "found": True, "error": ""}


# --- SymPy helpers ----------------------------------------------------------
def _parse(text: str):
    """Parse a maths expression with SymPy, allowing ``^`` and ``2x``."""
    text = text.replace("^", "**").replace("÷", "/").replace("×", "*")
    text = text.replace("−", "-")
    locals_map = {s: _sympy.Symbol(s) for s in _SYMBOLS}
    locals_map.update({
        "sin": _sympy.sin, "cos": _sympy.cos, "tan": _sympy.tan,
        "sqrt": _sympy.sqrt, "log": _sympy.log, "exp": _sympy.exp,
        "pi": _sympy.pi, "e": _sympy.E, "oo": _sympy.oo,
    })
    transforms = standard_transformations + (convert_xor,
                                             implicit_multiplication_application)
    return parse_expr(text, local_dict=locals_map,
                      transformations=transforms, evaluate=True)


def _sym(expr) -> object:
    return _sympy.Symbol(expr) if isinstance(expr, str) else expr


def _free_symbols(expr) -> list:
    return sorted(expr.free_symbols, key=lambda s: s.name)


def _fmt(value) -> str:
    """Pretty-print a SymPy value: 9.0 -> '9', fractions stay exact."""
    if not _HAS_SYMPY:
        return str(value)
    try:
        v = _sympy.simplify(value)
        if isinstance(v, _sympy.Float) and float(v) == int(float(v)):
            return str(int(float(v)))
        # A float with a long tail that is really a simple number.
        if isinstance(v, _sympy.Float):
            return str(_sympy.N(v, 6))
        return str(v)
    except Exception:
        return str(value)


def _is_pure_arithmetic(text: str) -> bool:
    return bool(re.fullmatch(r"[\d\s\.\+\-\*/\%\(\)\^x×÷]+", text)) \
        and any(c.isdigit() for c in text) and "x" not in text.lower()


# --- Routing ----------------------------------------------------------------
_MATH_KEYWORDS = ("solve", "derivative", "integral", "integrate", "limit",
                  "simplify", "determinant", "inverse", "matrix", "factor")
_QUESTION_WORDS = ("what", "who", "why", "how", "when", "where", "is",
                   "are", "can", "could", "should", "would", "do", "does",
                   "did", "tell", "explain")


def is_math_input(text: str) -> bool:
    """True when *text* looks like maths Salvino should solve."""
    t = text.strip().lower()
    if not t:
        return False
    if any(t.startswith(k + " ") or t == k for k in _MATH_KEYWORDS):
        return True
    if re.search(r"\b(solve|derivative|integral|determinant|inverse)\b", t):
        return True
    # "x^2 - 4 = 0", "2x + 3 = 7", "x^3" — a variable with a power/equation.
    if re.search(r"[xyz]\s*[\^\*\+\-]", t) and ("=" in t or "^" in t or "**" in t):
        return True
    if "=" in t and re.search(r"[xyz]", t):
        return True
    # Bare arithmetic with an operator and digits: "2+2", "what is 12 * 8".
    if re.search(r"\d\s*[\+\-\*/\^%]\s*\d", t):
        return True
    return False


def looks_like_question(text: str) -> bool:
    """True when *text* looks like a natural-language question."""
    t = text.strip().lower()
    if not t:
        return False
    if t.endswith("?"):
        return True
    first = t.split()[0]
    return first in _QUESTION_WORDS


# --- Solver -----------------------------------------------------------------
def solve_math(text: str) -> dict:
    """Solve *text* and return the standard dict. Never invents."""
    raw = text.strip()
    t = raw.lower().strip()

    # Strip a leading "what is / calculate / compute".
    t = re.sub(r"^(what is|calculate|compute|work out)\s+", "", t, flags=re.I)
    raw_work = re.sub(r"^(what is|calculate|compute|work out)\s+", "",
                      raw, flags=re.I)

    if not _HAS_SYMPY:
        if _is_pure_arithmetic(raw_work):
            return _arithmetic_fallback(raw_work)
        return {"answer": None,
                "detail": "Symbolic maths needs SymPy. Install it with: "
                          "pip install sympy — then I can solve equations, "
                          "derivatives and integrals.",
                "kind": "solve", "found": False, "error": "sympy missing"}

    try:
        return _solve_with_sympy(raw_work, t)
    except Exception as exc:  # SymPy could not parse/solve it.
        return {"answer": None,
                "detail": f"I couldn't solve that: {exc}. Try a form like "
                          "'solve x^2 - 4 = 0' or 'derivative of x^3'.",
                "kind": "solve", "found": False, "error": str(exc)}


def _solve_with_sympy(raw_work: str, t: str) -> dict:
    sp = _sympy
    # -- systems of equations: "solve x+y=3 and x-y=1" / comma form --
    if t.startswith("solve") and (" and " in t or t.count("=") >= 2):
        body = re.sub(r"^solve\s+", "", raw_work, flags=re.I)
        parts = re.split(r"\s+and\s+|,\s*", body)
        eqs, syms = [], set()
        for part in parts:
            if "=" not in part:
                continue
            lhs, rhs = part.split("=", 1)
            expr = _parse(lhs) - _parse(rhs)
            eqs.append(expr)
            syms |= set(expr.free_symbols)
        if len(eqs) >= 2 and syms:
            sol = sp.solve(eqs, sorted(syms, key=lambda s: s.name), dict=True)
            if not sol:
                return {"answer": None, "detail": "No solution found for that system.",
                        "kind": "system", "found": False, "error": "no solution"}
            s = sol[0]
            answer = ", ".join(f"{k} = {_fmt(v)}" for k, v in s.items())
            steps = [f"System: {'; '.join(parts)}",
                     f"Solving simultaneously gives: {answer}"]
            return {"answer": answer, "detail": "\n".join(steps),
                    "kind": "system", "found": True, "error": ""}

    # -- single equation: "solve x^2 - 4 = 0" / "x^2 - 4 = 0" --
    if t.startswith("solve") or ("=" in raw_work and re.search(r"[xyz]", raw_work)):
        body = re.sub(r"^solve\s+", "", raw_work, flags=re.I)
        if "=" in body:
            lhs, rhs = body.split("=", 1)
            expr = _parse(lhs) - _parse(rhs)
            syms = _free_symbols(expr)
            if not syms:
                return {"answer": None, "detail": "That equation has no variable to solve for.",
                        "kind": "solve", "found": False, "error": "no variable"}
            var = syms[0]
            sols = sp.solve(expr, var)
            if not sols:
                return {"answer": None,
                        "detail": f"SymPy found no closed-form solution for {expr} = 0. "
                                  "It may need a numeric method.",
                        "kind": "solve", "found": False, "error": "no closed form"}
            factored = sp.factor(expr)
            answer = ", ".join(f"{var} = {_fmt(s)}" for s in sols)
            steps = [f"Equation: {sp.simplify(_parse(lhs))} = {sp.simplify(_parse(rhs))}",
                     f"Rearranged: {expr} = 0",
                     f"Factored: {factored} = 0",
                     f"Solutions: {answer}"]
            return {"answer": answer, "detail": "\n".join(steps),
                    "kind": "solve", "found": True, "error": ""}

    # -- derivative: "derivative of x^3" / "d/dx x^3" / "derivative of x^3 at x=2" --
    m = re.search(r"derivative of (.+?)(?:\s+at\s+([xyz])\s*=\s*([-\d\.]+))?$",
                  raw_work, flags=re.I)
    if m or t.startswith("derivative"):
        body = m.group(1) if m else re.sub(r"^derivative( of)?\s+", "", raw_work, flags=re.I)
        expr = _parse(body)
        syms = _free_symbols(expr)
        var = syms[0] if syms else sp.Symbol("x")
        deriv = sp.diff(expr, var)
        steps = [f"f({var}) = {expr}",
                 f"f'({var}) = d/d{var} [{expr}] = {_fmt(deriv)}"]
        answer = _fmt(deriv)
        if m and m.group(2):
            val = deriv.subs(sp.Symbol(m.group(2)), float(m.group(3)))
            steps.append(f"At {m.group(2)} = {m.group(3)}: f' = {_fmt(val)}")
            answer = _fmt(val)
        return {"answer": answer, "detail": "\n".join(steps),
                "kind": "derivative", "found": True, "error": ""}

    # -- integral: "integral of x^2" / "integral of x^2 from 0 to 3" --
    m = re.search(r"integral of (.+?)(?:\s+from\s+([-\d\.]+)\s+to\s+([-\d\.]+))?$",
                  raw_work, flags=re.I)
    if m or t.startswith(("integral", "integrate")):
        body = m.group(1) if m else re.sub(r"^(integral of|integrate)\s+", "", raw_work, flags=re.I)
        expr = _parse(body)
        syms = _free_symbols(expr)
        var = syms[0] if syms else sp.Symbol("x")
        anti = sp.integrate(expr, var)
        if m and m.group(2):
            lo, hi = float(m.group(2)), float(m.group(3))
            val = sp.integrate(expr, (var, lo, hi))
            steps = [f"∫ {expr} d{var} from {lo} to {hi}",
                     f"Antiderivative: {_fmt(anti)} + C",
                     f"Definite value: F({hi}) - F({lo}) = {_fmt(val)}"]
            return {"answer": _fmt(val), "detail": "\n".join(steps),
                    "kind": "integral", "found": True, "error": ""}
        steps = [f"∫ {expr} d{var}", f"= {_fmt(anti)} + C"]
        return {"answer": f"{_fmt(anti)} + C", "detail": "\n".join(steps),
                "kind": "integral", "found": True, "error": ""}

    # -- limit: "limit of sin(x)/x as x -> 0" --
    m = re.search(r"limit of (.+?)\s+as\s+([xyz])\s*->\s*([-\d\.a-z]+)$",
                  raw_work, flags=re.I)
    if m or t.startswith("limit"):
        body = m.group(1) if m else re.sub(r"^limit( of)?\s+", "", raw_work, flags=re.I)
        expr = _parse(body)
        syms = _free_symbols(expr)
        var = syms[0] if syms else sp.Symbol("x")
        point = sp.oo if (m and m.group(3) in ("oo", "inf", "infinity")) \
            else (sp.Symbol(m.group(3)) if m and re.search(r"[a-z]", m.group(3)) else float(m.group(3)) if m else 0)
        val = sp.limit(expr, var, point)
        steps = [f"lim ({var} -> {point}) {expr}", f"= {_fmt(val)}"]
        return {"answer": _fmt(val), "detail": "\n".join(steps),
                "kind": "limit", "found": True, "error": ""}

    # -- simplify / factor --
    if t.startswith(("simplify", "factor")):
        body = re.sub(r"^(simplify|factor)\s+", "", raw_work, flags=re.I)
        expr = _parse(body)
        out = sp.factor(expr) if t.startswith("factor") else sp.simplify(expr)
        return {"answer": _fmt(out), "detail": f"{body}  ->  {_fmt(out)}",
                "kind": "simplify", "found": True, "error": ""}

    # -- matrix: "determinant of [[1,2],[3,4]]" / "inverse of [[...]]" --
    m = re.search(r"(determinant|inverse) of (\[\[.*\]\])", raw_work, flags=re.I)
    if m:
        mat = sp.Matrix(ast.literal_eval(m.group(2)))
        if m.group(1).lower() == "determinant":
            val = mat.det()
            return {"answer": _fmt(val),
                    "detail": f"det({mat.tolist()}) = {_fmt(val)}",
                    "kind": "matrix", "found": True, "error": ""}
        inv = mat.inv()
        return {"answer": str(inv.tolist()),
                "detail": f"inverse of {mat.tolist()} =\n{inv}",
                "kind": "matrix", "found": True, "error": ""}

    # -- bare arithmetic: "2+2 * 3", "calc 12 * 8" --
    expr_text = re.sub(r"^(calc|calculate|compute)\s+", "", raw_work, flags=re.I)
    if _is_pure_arithmetic(expr_text):
        value = _parse(expr_text)
        if value == int(value):
            value = int(value)
        return {"answer": str(value), "detail": f"{expr_text} = {value}",
                "kind": "arithmetic", "found": True, "error": ""}
    # A bare symbolic expression: simplify it.
    expr = _parse(expr_text)
    return {"answer": _fmt(expr), "detail": f"Simplified: {expr_text}  ->  {_fmt(expr)}",
            "kind": "simplify", "found": True, "error": ""}
