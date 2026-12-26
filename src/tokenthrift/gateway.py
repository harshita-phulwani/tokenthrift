"""Cache, route, call, escalate and fall back. Transport is injected so it can be tested."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from .cache import SemanticCache
from .config import Backend, Config
from .router import content, difficulty, weak


class BackendError(Exception):
    """``retry`` is False when the request itself is at fault, so another backend would refuse it too."""

    def __init__(self, message: str, status: int = 502, retry: bool = True) -> None:
        super().__init__(message)
        self.status, self.retry = status, retry


def open_http(backend: Backend, body: dict):
    headers = {"Content-Type": "application/json"}
    if backend.api_key_env and (key := os.environ.get(backend.api_key_env)):
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(backend.base_url.rstrip("/") + "/chat/completions", json.dumps({**body, "model": backend.model}).encode(), headers)
    try:
        return urllib.request.urlopen(request, timeout=backend.timeout)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(2000).decode(errors="replace")
        raise BackendError(f"{backend.name}: HTTP {exc.code}: {detail}", exc.code, retry=exc.code in (401, 403, 404, 408, 429) or exc.code >= 500) from exc
    except (OSError, ValueError) as exc:
        raise BackendError(f"{backend.name}: {exc}") from exc


def http_transport(backend: Backend, body: dict) -> dict:
    with open_http(backend, body) as response:
        try:
            return json.load(response)
        except (OSError, ValueError) as exc:
            raise BackendError(f"{backend.name}: unreadable reply") from exc


class Breaker:
    """Stop calling a backend that keeps failing, then try it again after a pause."""

    def __init__(self, failures: int = 3, pause: float = 30.0, clock=time.monotonic) -> None:
        self.limit, self.pause, self.clock = failures, pause, clock
        self.failures, self.until = 0, 0.0

    @property
    def open(self) -> bool:
        return self.clock() < self.until

    def record(self, ok: bool) -> None:
        self.failures = 0 if ok else self.failures + 1
        if self.failures >= self.limit:
            self.until = self.clock() + self.pause


@dataclass
class Meta:
    source: str                         # exact, similar, shared or backend
    backend: str | None = None
    cost: float = 0.0
    tried: list[str] = field(default_factory=list)


@dataclass
class _Flight:
    ready: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BackendError | None = None


class Gateway:
    def __init__(self, config: Config, transport: Callable[[Backend, dict], dict] = http_transport, clock=time.monotonic) -> None:
        self.config, self.transport = config, transport
        self.cache = SemanticCache(config.similarity, config.ttl, config.max_entries, clock=clock) if config.cache else None
        self.breakers = {b.name: Breaker(clock=clock) for b in config.backends}
        self.flights: dict[str, _Flight] = {}
        self.lock = threading.Lock()
        self.stats: Counter = Counter()

    # -- routing
    def order(self, messages: list[dict]) -> list[Backend]:
        """The right tier first, then stronger ones, then weaker ones. Broken backends go last."""
        tiers = sorted({b.tier for b in self.config.backends})
        score, limit = difficulty(messages), self.config.threshold
        steps = 0 if score < limit else 1 + int((score - limit) / max(1e-9, 1 - limit) * (len(tiers) - 1))
        start = tiers[min(steps, len(tiers) - 1)]
        ranked = sorted(self.config.backends, key=lambda b: (b.tier < start, abs(b.tier - start), b.price_out))
        return sorted(ranked, key=lambda b: self.breakers[b.name].open)

    # -- caching
    def _scope(self, body: dict, user: str) -> tuple[str, str] | None:
        """What must be identical for two requests to share an answer, or None if they never may."""
        messages = body.get("messages") or []
        if (not self.cache or not messages or messages[-1].get("role") != "user" or not isinstance(messages[-1].get("content"), str)
                or body.get("tools") or body.get("functions") or (body.get("n") or 1) != 1 or (body.get("temperature") or 0) > 0.3):
            return None
        rest = {k: v for k, v in body.items() if k not in ("messages", "stream", "user")}
        fixed = json.dumps([user, rest, messages[:-1]], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(fixed.encode()).hexdigest(), messages[-1]["content"]

    # -- requests
    def complete(self, body: dict, user: str = "") -> tuple[dict, Meta]:
        """Answer a chat completion request. ``user`` keeps callers' cached answers apart."""
        self._count(requests=1)
        scope = self._scope(body, user)
        if scope is None:
            return self._call(body)
        if hit := self.cache.get(*scope):
            self._count(**{hit[1]: 1}, saved=self._price(hit[0], self._best()))
            return hit[0], Meta(hit[1])
        key = "\0".join(scope)
        with self.lock:
            flight = self.flights.get(key)
            leader = flight is None
            if leader:
                flight = self.flights[key] = _Flight()
        if not leader:  # the same question is already on its way
            flight.ready.wait()
            if flight.error:
                raise flight.error
            self._count(shared=1, saved=self._price(flight.result, self._best()))
            return flight.result, Meta("shared")
        try:
            flight.result, meta = self._call(body)
            if weak(body, flight.result) is None:
                self.cache.put(*scope, flight.result)
            return flight.result, meta
        except BackendError as exc:
            flight.error = exc
            raise
        except BaseException:
            flight.error = BackendError("the request that this one was waiting for failed")
            raise
        finally:
            with self.lock:
                self.flights.pop(key, None)
            flight.ready.set()

    def _call(self, body: dict) -> tuple[dict, Meta]:
        meta, last, fallback = Meta("backend"), None, None
        top = max(b.tier for b in self.config.backends)
        for backend in self.order(body.get("messages") or []):
            if fallback and backend.tier <= fallback[1].tier:
                continue  # escalation only goes up
            meta.tried.append(backend.name)
            try:
                response = self.transport(backend, {k: v for k, v in body.items() if k != "stream"})
            except BackendError as exc:
                last = exc
                self._count(errors=1)
                if exc.retry:
                    self.breakers[backend.name].record(False)
                    continue
                if fallback:
                    break
                raise
            self.breakers[backend.name].record(True)
            meta.cost += self._price(response, backend)
            fallback = (response, backend)
            if backend.tier == top or weak(body, response) is None:
                break
            self._count(escalated=1)
        if fallback is None:
            raise last or BackendError("no backend is available", 503)
        response, backend = fallback
        meta.backend = backend.name
        self._count(cost=meta.cost, saved=max(0.0, self._price(response, self._best()) - meta.cost), **{f"backend:{backend.name}": 1})
        return response, meta

    def stream(self, body: dict):
        """Open a streaming reply on the first backend that accepts. Streams are not cached."""
        self._count(requests=1, streamed=1)
        last = None
        for backend in self.order(body.get("messages") or []):
            try:
                response = open_http(backend, body)
            except BackendError as exc:
                last = exc
                self._count(errors=1)
                if not exc.retry:
                    raise
                self.breakers[backend.name].record(False)
                continue
            self.breakers[backend.name].record(True)
            self._count(**{f"backend:{backend.name}": 1})
            return backend, response
        raise last or BackendError("no backend is available", 503)

    # -- money
    def _best(self) -> Backend:
        return max(self.config.backends, key=lambda b: (b.tier, b.price_out))

    @staticmethod
    def _price(response: dict, backend: Backend) -> float:
        usage = response.get("usage") or {}
        return ((usage.get("prompt_tokens") or 0) * backend.price_in + (usage.get("completion_tokens") or 0) * backend.price_out) / 1e6

    def _count(self, **values: float) -> None:
        with self.lock:
            self.stats.update(values)

    def snapshot(self) -> dict:
        with self.lock:
            s = dict(self.stats)
        reused = sum(s.get(k, 0) for k in ("exact", "similar", "shared"))
        return {**s, "reused": reused, "breakers_open": [n for n, b in self.breakers.items() if b.open]}


def prompt_text(body: dict) -> str:
    return content((body.get("messages") or [{}])[-1])
