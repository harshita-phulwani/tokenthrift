"""A simulated workload and two simulated models with known quality."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .config import Backend, Config

SMALL = Backend("small", "http://sim", "small", tier=0, price_in=0.10, price_out=0.40)
LARGE = Backend("large", "http://sim", "large", tier=1, price_in=2.50, price_out=10.00)
CONFIG = Config((SMALL, LARGE))


@dataclass(frozen=True)
class Task:
    intent: str       # two prompts may share an answer only when this matches
    prompt: str
    hard: bool


# The first wording is the usual one; the others are ways people really rephrase.
_EASY = [
    ("reset-password", ["How do I reset my password?", "how can I reset my password", "Please tell me how to reset the password", "I forgot my login, what now?"]),
    ("refund-policy", ["What is the refund policy?", "Tell me the refund policy", "what's your policy on refunds", "Can I get my money back?"]),
    ("change-email", ["How do I change my email address?", "How can I change the email address on my account?", "changing my email address, how?"]),
    ("opening-hours", ["What are the support opening hours?", "what are your support opening hours", "When can I reach someone?"]),
    ("export-data", ["How do I export my data?", "how to export my data please", "Is there a way of exporting my data?"]),
    ("import-data", ["How do I import my data?", "how to import my data please", "Is there a way of importing my data?"]),
    ("enable-2fa", ["How do I enable two factor login?", "how can I enable two factor login"]),
    ("disable-2fa", ["How do I disable two factor login?", "how can I disable two factor login"]),
    ("ship-france", ["Do you deliver to France?", "do you deliver to France please"]),
    ("ship-spain", ["Do you deliver to Spain?", "do you deliver to Spain please"]),
    ("card-works", ["Which cards do work at checkout?", "Tell me which cards work at checkout"]),
    ("card-fails", ["Which cards do not work at checkout?", "Tell me which cards don't work at checkout"]),
]
_HARD = [
    ("race", "Debug this code and explain the race condition:\n```\ncounter += 1\n```\nIt must hold with {n} threads."),
    ("design", "Design an architecture for {n} users and compare the trade-offs step by step."),
    ("proof", "Prove that the algorithm runs in O(n log n) when the depth is at most {n}."),
    ("contract", "Evaluate the legal risk if the notice period is {n} days, given that the constraints conflict."),
    ("quiet", "My numbers for region {n} look off compared with last quarter. Thoughts?"),  # hard, but does not look it
]


def workload(rng: random.Random, size: int) -> list[Task]:
    """A quarter of the traffic is common questions. The rest is mostly one of a kind."""
    tasks = []
    for _ in range(size):
        roll = rng.random()
        if roll < 0.25:
            intent, wordings = rng.choice(_EASY)
            tasks.append(Task(intent, rng.choice(wordings), False))
        elif roll < 0.60:  # looks like a repeat, but the number changes the answer
            n = rng.randint(1, 50_000)
            tasks.append(Task(f"order-{n}", rng.choice(["Where is order {}?", "where is my order {}"]).format(n), False))
        else:
            kind, text = rng.choice(_HARD)
            n = rng.randint(2, 20_000)
            tasks.append(Task(f"{kind}-{n}", text.format(n=n), True))
    return tasks


class Models:
    """Answers carry their intent, so correctness can be checked."""

    def __init__(self, tasks: list[Task], seed: int = 0) -> None:
        self.by_prompt = {t.prompt: t for t in tasks}
        self.rng = random.Random(seed)

    def __call__(self, backend: Backend, body: dict) -> dict:
        task = self.by_prompt[body["messages"][-1]["content"]]
        chance = {("small", False): 0.96, ("small", True): 0.45, ("large", False): 0.985, ("large", True): 0.92}[(backend.name, task.hard)]
        good = self.rng.random() < chance
        # When the small model fails, it admits it about a third of the time.
        gave_up = not good and backend.name == "small" and self.rng.random() < 0.35
        text = "I'm not sure about that." if gave_up else f"{task.intent}|{'good' if good else 'bad'}"
        return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(task.prompt) // 4 + 40, "completion_tokens": 500 if task.hard else 90}}
