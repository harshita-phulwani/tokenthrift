from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Backend:
    name: str
    base_url: str                 # for example http://localhost:11434/v1
    model: str
    tier: int = 0                 # 0 is the cheapest; harder prompts go to higher tiers
    price_in: float = 0.0         # per million tokens
    price_out: float = 0.0
    api_key_env: str | None = None
    timeout: float = 60.0


@dataclass(frozen=True)
class Config:
    backends: tuple[Backend, ...]
    threshold: float = 0.45       # difficulty at which a prompt leaves the cheapest tier
    cache: bool = True
    similarity: float = 0.86      # how alike two prompts must be to share an answer
    ttl: float = 3600.0
    max_entries: int = 5000
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backends:
            raise ValueError("configure at least one backend")
        if len({b.name for b in self.backends}) != len(self.backends):
            raise ValueError("backend names must be unique")
        for b in self.backends:
            if not b.base_url.startswith(("http://", "https://")):
                raise ValueError(f"backend {b.name!r}: base_url must start with http:// or https://")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            return cls(tuple(Backend(**b) for b in raw.pop("backends", [])), **raw)
        except TypeError as exc:  # an unknown key, most likely a typo
            raise ValueError(f"{path}: {exc}") from exc


EXAMPLE = {
    "threshold": 0.45,
    "similarity": 0.86,
    "backends": [
        {"name": "small", "base_url": "http://localhost:11434/v1", "model": "your-small-model", "tier": 0},
        {"name": "large", "base_url": "http://localhost:11434/v1", "model": "your-large-model", "tier": 1},
    ],
}
