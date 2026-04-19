from __future__ import annotations

import ast
import logging
import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import PlainTextResponse

mcp = FastMCP("Bachelorthesis MCP Tool Server")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(message)s",
)

def _env_allowlist(name: str) -> Optional[set[str]]:
    raw = os.getenv(name)
    if not raw:
        return None
    return {x.strip() for x in raw.split(",") if x.strip()}

ALLOWED_TOOLS = _env_allowlist("ALLOWED_TOOLS")

def _tool_enabled(tool_name: str) -> bool:
    return (ALLOWED_TOOLS is None) or (tool_name in ALLOWED_TOOLS)

def _log_tool_call(tool_name: str, start: float, ok: bool, extra: Optional[dict] = None) -> None:
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    payload = {"tool": tool_name, "ok": ok, "ms": round(elapsed_ms, 2)}
    if extra:
        payload.update(extra)
    logging.info("%s", payload)


_ALLOWED_FUNCS: Dict[str, Callable[..., float]] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "exp": math.exp, "log": math.log, "sqrt": math.sqrt,
    "fabs": math.fabs, "floor": math.floor, "ceil": math.ceil,
}

_ALLOWED_CONSTS: Dict[str, float] = {"pi": math.pi, "e": math.e}

_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
    ast.Mod: lambda a, b: a % b,
}

_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}

def _eval_expr(node: ast.AST, names: Dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_expr(node.body, names)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id in names:
            return float(names[node.id])
        if node.id in _ALLOWED_CONSTS:
            return float(_ALLOWED_CONSTS[node.id])
        raise ValueError(f"Unknown name '{node.id}'")

    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        return _BINOPS[type(node.op)](_eval_expr(node.left, names), _eval_expr(node.right, names))

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
        return _UNARYOPS[type(node.op)](_eval_expr(node.operand, names))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed")
        fn = _ALLOWED_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Function '{node.func.id}' not allowed")
        args = [_eval_expr(a, names) for a in node.args]
        return float(fn(*args))

    raise ValueError(f"Disallowed expression node: {type(node).__name__}")

def safe_calc(expression: str, *, x: Optional[float] = None) -> float:
    tree = ast.parse(expression, mode="eval")
    names: Dict[str, float] = {}
    if x is not None:
        names["x"] = float(x)
    return _eval_expr(tree, names)


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> PlainTextResponse:
    return PlainTextResponse("OK")

@mcp.tool
def calc(expression: str) -> float:
    """
    Deterministic calculator for arithmetic / math expressions.
    Allowed: + - * / ** % parentheses, constants pi/e, functions like exp/sin/cos.
    The function uses Python math syntax for all inputs.
    """
    t0 = time.perf_counter()
    try:
        if not _tool_enabled("calc"):
            raise PermissionError("Tool 'calc' is disabled by ALLOWED_TOOLS")
        out = safe_calc(expression)
        _log_tool_call("calc", t0, True)
        return out
    except Exception as e:
        _log_tool_call("calc", t0, False, {"error": type(e).__name__})
        raise

@mcp.tool
def calc_at_x(expression: str, x: float) -> float:
    """
    Evaluate a math expression at a specific value of x.
    Use this when you need to substitute a numeric value into a formula containing the variable 'x'.
    The function uses Python math syntax for all inputs.
    """
    t0 = time.perf_counter()
    try:
        if not _tool_enabled("calc_at_x"):
            raise PermissionError("Tool 'calc_at_x' is disabled by ALLOWED_TOOLS")
        out = safe_calc(expression, x=x)
        _log_tool_call("calc_at_x", t0, True)
        return out
    except Exception as e:
        _log_tool_call("calc_at_x", t0, False, {"error": type(e).__name__})
        raise

@mcp.tool
def replace_words(text: str, replacements: Dict[str, str]) -> Dict[str, Any]:
    """
    Tool to replace specific whole words in a text with new words.
    Accepts a dictionary of replacements where keys are the words to find and values are the new words.
    Example replacements: {"I": "He", "you": "they"}
    """
    t0 = time.perf_counter()
    try:
        if not _tool_enabled("replace_words"):
            raise PermissionError("Tool 'replace_words' is disabled by ALLOWED_TOOLS")

        import re
        modified_text = text

        # Iterate over the dictionary and replace whole words using regex boundaries
        for old_word, new_word in replacements.items():
            pat = re.compile(rf"\b{re.escape(old_word)}\b")
            modified_text = pat.sub(new_word, modified_text)

        out = {
            "modified_text": modified_text,
            "replacements_applied": replacements
        }
        _log_tool_call("replace_words", t0, True, {"rules": len(replacements)})
        return out
    except Exception as e:
        _log_tool_call("replace_words", t0, False, {"error": type(e).__name__})
        raise

def _bisect_root(f: Callable[[float], float], a: float, b: float, tol: float, max_iter: int) -> Tuple[float, int]:
    fa = f(a)
    fb = f(b)
    if fa == 0.0:
        return a, 0
    if fb == 0.0:
        return b, 0
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs for bisection")

    lo, hi = a, b
    flo, fhi = fa, fb
    for i in range(1, max_iter + 1):
        mid = (lo + hi) / 2.0
        fmid = f(mid)
        if abs(fmid) <= tol or (hi - lo) / 2.0 <= tol:
            return mid, i
        if flo * fmid < 0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return (lo + hi) / 2.0, max_iter

@mcp.tool
def root_bisect(function_expr: str, a: float, b: float, tol: float = 1e-6, max_iter: int = 200) -> Dict[str, Any]:
    """
    Numerical root finding (bisection) for f(x)=0 on [a,b].
    The function uses Python math syntax for all inputs.
    """
    t0 = time.perf_counter()
    try:
        if not _tool_enabled("root_bisect"):
            raise PermissionError("Tool 'root_bisect' is disabled by ALLOWED_TOOLS")

        def f(x: float) -> float:
            return safe_calc(function_expr, x=x)

        root, iters = _bisect_root(f, a, b, tol=tol, max_iter=max_iter)
        out = {"root": root, "iterations": iters, "tol": tol, "interval": [a, b]}
        _log_tool_call("root_bisect", t0, True, {"iters": iters})
        return out
    except Exception as e:
        _log_tool_call("root_bisect", t0, False, {"error": type(e).__name__})
        raise

@mcp.tool
def stationary_points_numeric(function_expr: str, xmin: float = -10.0, xmax: float = 10.0, steps: int = 2000) -> Dict[str, Any]:
    """
    Numeric stationary point scan: finds sign changes of f'(x) via finite differences, then bisects; classifies via f''(x).
    The function uses Python math syntax for all inputs.
    """
    t0 = time.perf_counter()
    try:
        if not _tool_enabled("stationary_points_numeric"):
            raise PermissionError("Tool 'stationary_points_numeric' is disabled by ALLOWED_TOOLS")

        if xmax <= xmin:
            raise ValueError("xmax must be > xmin")
        if steps < 50:
            raise ValueError("steps too small")

        def f(x: float) -> float:
            return safe_calc(function_expr, x=x)

        h = (xmax - xmin) / steps

        def d1(x: float) -> float:
            eps = max(1e-6, h * 0.5)
            return (f(x + eps) - f(x - eps)) / (2.0 * eps)

        def d2(x: float) -> float:
            eps = max(1e-4, h)
            return (f(x + eps) - 2.0 * f(x) + f(x - eps)) / (eps * eps)

        xs = [xmin + i * h for i in range(steps + 1)]
        d1s = [d1(x) for x in xs]

        brackets: List[Tuple[float, float]] = []
        for i in range(len(xs) - 1):
            a0, b0 = xs[i], xs[i + 1]
            fa, fb = d1s[i], d1s[i + 1]
            if fa == 0.0:
                brackets.append((max(xmin, a0 - h), min(xmax, a0 + h)))
            elif fa * fb < 0:
                brackets.append((a0, b0))

        points: List[Dict[str, Any]] = []

        def g(x: float) -> float:
            return d1(x)

        for (a0, b0) in brackets[:50]:
            try:
                x_star, iters = _bisect_root(g, a0, b0, tol=1e-6, max_iter=80)
                second = d2(x_star)
                kind = "minimum" if second > 1e-6 else ("maximum" if second < -1e-6 else "saddle/flat")
                points.append({"x": x_star, "f_x": f(x_star), "f2_x": second, "type": kind, "iters": iters})
            except Exception:
                continue

        out = {"function": function_expr, "xmin": xmin, "xmax": xmax, "points": points}
        _log_tool_call("stationary_points_numeric", t0, True, {"found": len(points)})
        return out
    except Exception as e:
        _log_tool_call("stationary_points_numeric", t0, False, {"error": type(e).__name__})
        raise

@mcp.tool
async def open_meteo_current(latitude: float, longitude: float) -> Dict[str, Any]:
    """
    Real-time external data tool: calls Open-Meteo /v1/forecast with current=temperature_2m,wind_speed_10m.
    """
    t0 = time.perf_counter()
    try:
        if not _tool_enabled("open_meteo_current"):
            raise PermissionError("Tool 'open_meteo_current' is disabled by ALLOWED_TOOLS")

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,wind_speed_10m",
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(url, params=params)
            r.raise_for_status()
            data = r.json()

        current = data.get("current", {}) or {}
        out = {
            "latitude": latitude,
            "longitude": longitude,
            "current": {
                "time": current.get("time"),
                "temperature_2m": current.get("temperature_2m"),
                "wind_speed_10m": current.get("wind_speed_10m"),
            },
        }
        _log_tool_call("open_meteo_current", t0, True)
        return out
    except Exception as e:
        _log_tool_call("open_meteo_current", t0, False, {"error": type(e).__name__})
        raise


@mcp.tool
async def geocode_city(city_name: str) -> Dict[str, Any]:
    """
    Geocoding tool: Looks up the latitude, longitude, and timezone of a given city name
    using the Open-Meteo Geocoding API. Useful for finding coordinates to pass to
    other weather tools.
    """
    t0 = time.perf_counter()
    try:
        if not _tool_enabled("geocode_city"):
            raise PermissionError("Tool 'geocode_city' is disabled by ALLOWED_TOOLS")

        url = "https://geocoding-api.open-meteo.com/v1/search"
        params = {
            "name": city_name,
            "count": 1,  # We only need the top match
            "language": "en",
            "format": "json"
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(url, params=params)
            r.raise_for_status()
            data = r.json()

        results = data.get("results", [])
        if not results:
            out = {"error": f"No coordinates found for city: '{city_name}'"}
            _log_tool_call("geocode_city", t0, False, {"error": "not_found"})
            return out

        top_match = results[0]
        out = {
            "city": top_match.get("name"),
            "country": top_match.get("country"),
            "latitude": top_match.get("latitude"),
            "longitude": top_match.get("longitude"),
            "timezone": top_match.get("timezone"),
            "elevation": top_match.get("elevation")
        }

        _log_tool_call("geocode_city", t0, True, {"city": out["city"]})
        return out

    except Exception as e:
        _log_tool_call("geocode_city", t0, False, {"error": type(e).__name__})
        raise


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=8080, path="/mcp")
