"""Guess how hard a prompt is, and notice when a cheap answer is not good enough."""
from __future__ import annotations

import json
import math
import re
from typing import Any

_SIGNALS = [
    (0.30, re.compile(r"```|\bdef |\bclass |=>|\bSELECT\b.*\bFROM\b|traceback|stack trace", re.I | re.S)),
    (0.30, re.compile(r"\b(?:prove|derive|optimi[sz]e|refactor|debug|deadlock|race condition|complexity|theorem|integral|algorithm)\b", re.I)),
    (0.25, re.compile(r"\b(?:step by step|trade-?offs?|compare|evaluate|design|architecture|strategy|root cause|critique|legal|diagnos)\w*", re.I)),
    (0.15, re.compile(r"\b(?:why|explain how|what if|assuming|given that|must|constraints?|at least|at most)\b", re.I)),
]
_EASY = re.compile(r"^\W*(?:translate|what is the capital|define|spell|fix the grammar|summari[sz]e in one|extract|classify|convert|list)\b", re.I)
_GAVE_UP = re.compile(r"^\W*(?:i(?:'m| am) (?:not sure|unable|sorry)|i (?:do not|don't|cannot|can't) (?:know|answer|help|determine))", re.I)


def difficulty(messages: list[dict]) -> float:
    """0 is trivial, 1 is hard. Transparent on purpose, so a surprising route can be explained."""
    last = content(messages[-1]) if messages else ""
    score = sum(weight for weight, pattern in _SIGNALS if pattern.search(last))
    length = sum(len(content(m)) for m in messages)
    score += min(0.35, math.log2(1 + length / 400) * 0.1)
    score += min(0.15, 0.03 * last.count("\n")) + min(0.1, 0.02 * len(messages))
    if _EASY.search(last) and len(last) < 400:
        score -= 0.25
    return max(0.0, min(1.0, score))


def content(message: dict) -> str:
    body = message.get("content") or ""
    if isinstance(body, list):  # multi-part messages
        return " ".join(str(p.get("text", "")) for p in body if isinstance(p, dict))
    return str(body)


def weak(request: dict, response: dict) -> str | None:
    """Why a cheap answer should be retried on a better model, if it should."""
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = content(message)
    if message.get("tool_calls"):
        return None
    if not text.strip():
        return "empty answer"
    if _GAVE_UP.search(text):
        return "the model gave up"
    if choice.get("finish_reason") == "length" and not (request.get("max_tokens") or request.get("max_completion_tokens")):
        return "cut off"
    if _wants_json(request):
        try:
            json.loads(text)
        except ValueError:
            return "invalid JSON"
    return None


def _wants_json(request: dict[str, Any]) -> bool:
    return (request.get("response_format") or {}).get("type") in ("json_object", "json_schema")
