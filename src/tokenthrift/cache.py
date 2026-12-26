"""A semantic cache that refuses to confuse similar questions with equal ones.

"Refund order 41" and "Refund order 42" are nearly identical as text and need
different answers, so similarity alone is never enough: numbers, negations,
names and opposites must agree as well.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Any

_STOP = set("a an the is are was were be to of in on for and or do does did can could would will i me my you your please tell give show how what which "
            "it this that with at by from as so just hey hi hello thanks thank kindly want need know like us we our there have has".split())
_NEGATION = {"not", "no", "never", "without", "cannot", "except", "isn't", "don't", "doesn't", "can't", "won't", "shouldn't", "aren't", "didn't"}
_OPPOSITES = [("increase", "decrease"), ("enable", "disable"), ("start", "stop"), ("buy", "sell"), ("add", "remove"), ("before", "after"),
              ("minimum", "maximum"), ("min", "max"), ("first", "last"), ("encrypt", "decrypt"), ("import", "export"), ("open", "close"),
              ("upgrade", "downgrade"), ("ascending", "descending"), ("best", "worst"), ("cheapest", "priciest"), ("largest", "smallest"),
              ("highest", "lowest"), ("inbound", "outbound"), ("install", "uninstall"), ("subscribe", "unsubscribe"), ("pros", "cons"), ("hot", "cold")]
_SIDE = {w: (i, s) for i, pair in enumerate(_OPPOSITES) for s, w in enumerate(pair)}
_TOKEN = re.compile(r"[^\W_]+(?:'[a-z]+)?", re.UNICODE)


def _stem(word: str) -> str:
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[:-len(ending)]
    return word


def embed(text: str) -> dict[str, float]:
    """A sparse unit vector of word stems and character trigrams."""
    counts: Counter = Counter()
    for word in _TOKEN.findall(text.lower()):
        if word in _STOP:
            continue
        stem = _stem(word)
        counts["w:" + stem] += 2.0
        padded = f"^{stem}$"
        for i in range(len(padded) - 2):
            counts["c:" + padded[i:i + 3]] += 1.2 / (len(padded) - 2)
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {k: v / norm for k, v in counts.items()} if norm else {}


def guard(text: str) -> tuple:
    """The parts that must match exactly for two prompts to share an answer."""
    tokens = _TOKEN.findall(text)
    lowered = [t.lower() for t in tokens]
    numbers = tuple(sorted(re.findall(r"\d+(?:[.,:/-]\d+)*", text)))
    negated = any(t in _NEGATION for t in lowered)
    names = frozenset(t.lower() for i, t in enumerate(tokens) if t[:1].isupper() and not (i == 0 or t == "I") and t.lower() not in _STOP)
    sides = frozenset(_SIDE[t] for t in lowered if t in _SIDE)
    quoted = tuple(sorted(re.findall(r"[\"'`]([^\"'`]{2,})[\"'`]", text)))
    return numbers, negated, names, sides, quoted


@dataclass
class _Entry:
    scope: str
    vector: dict[str, float]
    guard: tuple
    response: Any
    expires: float


class SemanticCache:
    def __init__(self, similarity: float = 0.86, ttl: float = 3600, max_entries: int = 5000, guards: bool = True, clock=time.monotonic) -> None:
        self.similarity, self.ttl, self.max_entries, self.guards, self.clock = similarity, ttl, max_entries, guards, clock
        self.entries: OrderedDict[str, _Entry] = OrderedDict()
        self.lock = threading.Lock()

    @staticmethod
    def _key(scope: str, text: str) -> str:
        return hashlib.sha256(f"{scope}\0{text.strip()}".encode()).hexdigest()

    def get(self, scope: str, text: str) -> tuple[Any, str] | None:
        """Returns (response, "exact" or "similar")."""
        now, key = self.clock(), self._key(scope, text)
        with self.lock:
            while self.entries and next(iter(self.entries.values())).expires <= now:
                self.entries.popitem(last=False)
            if key in self.entries:
                return self.entries[key].response, "exact"
            vector, wanted = embed(text), guard(text)
            best, response = self.similarity, None
            for entry in self.entries.values():
                if entry.scope != scope or self.guards and entry.guard != wanted:
                    continue
                small, large = sorted((vector, entry.vector), key=len)
                score = sum(v * large.get(k, 0.0) for k, v in small.items())
                if score >= best:
                    best, response = score, entry.response
            return (response, "similar") if response is not None else None

    def put(self, scope: str, text: str, response: Any) -> None:
        with self.lock:
            key = self._key(scope, text)
            self.entries.pop(key, None)  # re-inserted at the end, so order stays by expiry
            self.entries[key] = _Entry(scope, embed(text), guard(text), response, self.clock() + self.ttl)
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
