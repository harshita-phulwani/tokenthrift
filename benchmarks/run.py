"""Cost per good answer, with each part of the gateway switched on in turn.

The models, their prices and their success rates are simulated.
Run: python benchmarks/run.py [--quick]
"""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from tokenthrift.cache import SemanticCache
from tokenthrift.gateway import Gateway
from tokenthrift.sim import CONFIG, LARGE, SMALL, Models, workload

SETUPS = {
    "always large": replace(CONFIG, backends=(LARGE,), cache=False),
    "always small": replace(CONFIG, backends=(SMALL,), cache=False),
    "routing": replace(CONFIG, cache=False),
    "routing + cache": CONFIG,
    "routing + cache without guards": CONFIG,
}


def play(job):
    name, seed, size = job
    tasks = workload(random.Random(seed), size)
    gateway = Gateway(SETUPS[name], Models(tasks, seed))
    if "without guards" in name:
        gateway.cache = SemanticCache(CONFIG.similarity, guards=False)
    good = mixed = reused = 0
    for task in tasks:
        response, meta = gateway.complete({"messages": [{"role": "user", "content": task.prompt}]})
        text = response["choices"][0]["message"]["content"]
        right_question = text.startswith(task.intent + "|")
        good += right_question and text.endswith("|good")
        if meta.source != "backend":
            reused += 1
            mixed += not right_question
    return name, good, gateway.stats["cost"], reused, mixed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="fewer requests, and do not save results")
    quick = parser.parse_args().quick
    seeds, size = (range(2), 400) if quick else (range(12), 2000)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(play, [(n, s, size) for n in SETUPS for s in seeds]))
    table = {}
    for name in SETUPS:
        mine = [r for r in rows if r[0] == name]
        good, cost, reused, mixed = (sum(r[i] for r in mine) for i in range(1, 5))
        total = len(mine) * size
        table[name] = {"good_answers": round(good / total, 4), "cost_per_1000_good_answers": round(1000 * cost / good, 4),
                       "answered_from_cache": round(reused / total, 4), "wrong_question_answers": mixed}
    results = {"requests": len(seeds) * size, "setups": table,
               "saving_vs_always_large": round(1 - table["routing + cache"]["cost_per_1000_good_answers"] / table["always large"]["cost_per_1000_good_answers"], 4)}
    print(json.dumps(results, indent=2))
    if not quick:
        (Path(__file__).parent / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    assert table["routing + cache"]["wrong_question_answers"] == 0
    assert results["saving_vs_always_large"] > 0.2
