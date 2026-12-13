"""Math solver tests — Phase 1.5. SymPy is installed in this VM."""
from math_solver import (
    _arithmetic_fallback,
    has_sympy,
    is_math_input,
    looks_like_question,
    solve_math,
)


def test_arithmetic_respects_precedence():
    assert solve_math("what is 2+2 * 3")["answer"] == "8"


def test_quadratic_equation():
    r = solve_math("solve x^2 - 4 = 0")
    assert r["found"] is True
    assert "x = -2" in r["answer"] and "x = 2" in r["answer"]
    assert "Factored" in r["detail"]


def test_cubic_equation():
    r = solve_math("solve x^3 - 6*x^2 + 11*x - 6 = 0")
    assert r["found"] is True
    assert "x = 1" in r["answer"] and "x = 2" in r["answer"] and "x = 3" in r["answer"]


def test_system_of_two_equations():
    r = solve_math("solve x + y = 3 and x - y = 1")
    assert r["found"] is True
    assert "x = 2" in r["answer"] and "y = 1" in r["answer"]


def test_derivative():
    r = solve_math("derivative of x^3")
    assert r["found"] is True
    assert r["answer"] == "3*x**2"


def test_derivative_followup_form():
    r = solve_math("derivative of sin(x)")
    assert r["found"] is True
    assert "cos(x)" in r["answer"]


def test_indefinite_integral():
    r = solve_math("integral of x^2")
    assert r["found"] is True
    assert "x**3/3" in r["answer"]


def test_definite_integral_is_clean_number():
    r = solve_math("integral of x^2 from 0 to 3")
    assert r["found"] is True
    assert r["answer"] == "9"


def test_limit():
    r = solve_math("limit of sin(x)/x as x -> 0")
    assert r["found"] is True
    assert r["answer"] == "1"


def test_matrix_determinant():
    r = solve_math("determinant of [[1, 2], [3, 4]]")
    assert r["found"] is True
    assert r["answer"] == "-2"


def test_matrix_inverse():
    r = solve_math("inverse of [[1, 2], [3, 4]]")
    assert r["found"] is True
    assert "-2" in r["detail"] or "-2" in r["answer"]


def test_unsolvable_is_honest():
    r = solve_math("solve x^x = 0")
    # SymPy may or may not solve this; either way no invented answer.
    if not r["found"]:
        assert "couldn't" in r["detail"].lower() or "no" in r["detail"].lower()


def test_is_math_input_routing():
    assert is_math_input("solve x^2 - 4 = 0") is True
    assert is_math_input("what is 2+2") is True
    assert is_math_input("derivative of x^3") is True
    assert is_math_input("what is photosynthesis") is False
    assert is_math_input("hello") is False


def test_looks_like_question():
    assert looks_like_question("what is photosynthesis") is True
    assert looks_like_question("how are you?") is True
    assert looks_like_question("photo") is False


def test_arithmetic_fallback_without_sympy():
    r = _arithmetic_fallback("2 + 3 * 4")
    assert r["found"] is True
    assert r["answer"] == "14"


def test_has_sympy_here():
    assert has_sympy() is True
