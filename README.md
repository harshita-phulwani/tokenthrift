<p align="center"><img src="docs/hero.svg" alt="tokenthrift: good answers, smaller bills" width="100%"></p>

<p align="center">
<a href="https://github.com/harshita-phulwani/tokenthrift/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/harshita-phulwani/tokenthrift/actions/workflows/ci.yml/badge.svg"></a>
<img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square">
<img alt="dependencies: none" src="https://img.shields.io/badge/dependencies-none-2ea44f?style=flat-square">
<img alt="cost: free" src="https://img.shields.io/badge/cost-free-2ea44f?style=flat-square">
<img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-555?style=flat-square">
</p>

**Most prompts do not need your best model, and some were answered a minute ago.** tokenthrift sits between your app and any OpenAI-compatible server. It sends easy prompts to a small model, retries weak answers on a larger one, and reuses answers only when the question is truly the same.

<p align="center"><img src="docs/dashboard.png" alt="Dashboard showing money saved and where answers came from" width="85%"></p>

## Results

<p align="center"><img src="docs/results.svg" alt="Bar chart: always large costs 2.78 dollars per 1,000 good answers, routing and cache 1.58, always small 0.14 with only 76 percent good answers" width="100%"></p>

**The cache guards matter most.** Similarity alone treats "order 41" and "order 42" as the same question:

| Cache | Answers meant for another question |
|---|---|
| Similarity only | 9,998 of 24,000 requests |
| **With guards** | **0** |

Models, prices and traffic are [simulated](src/tokenthrift/sim.py). A quarter of the traffic is common questions. Your saving depends on your own mix.

## Quick start

```sh
pip install git+https://github.com/harshita-phulwani/tokenthrift
tokenthrift serve --demo
```

Open http://127.0.0.1:8100 for the dashboard with sample traffic. To use real models, for example free local ones through [Ollama](https://ollama.com):

```sh
tokenthrift init > config.json      # put your model names in
tokenthrift serve --config config.json
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8100/v1", api_key="anything")
client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hello"}])
```

## How it works

```mermaid
flowchart LR
  A[Request] --> B{Same question<br/>answered before?}
  B -->|yes| Z[Answer]
  B -->|being answered now| W[Wait and share] --> Z
  B -->|no| C{How hard is it?}
  C -->|easy| S[Small model]
  C -->|hard| L[Large model]
  S -->|empty, gave up, bad JSON| L
  S --> Z
  L --> Z
```

- **Guards.** Numbers, names, negations, quoted text and opposites (enable and disable) must match before an answer is reused.
- **Separation.** Callers with different API keys never share cached answers. Different system prompts or settings never do either.
- **Fallbacks.** A failing server is skipped for 30 seconds after three errors. Bad requests are not retried.

<details>
<summary><b>Configuration</b></summary>

| Key | Default | Meaning |
|---|---|---|
| `threshold` | 0.45 | difficulty at which a prompt leaves the cheapest tier |
| `similarity` | 0.86 | how alike two questions must be |
| `ttl` | 3600 | seconds an answer stays in the cache |
| `backends[].tier` | 0 | 0 is the cheapest |
| `backends[].price_in`, `price_out` | 0 | dollars per million tokens |
| `backends[].api_key_env` | none | environment variable that holds the key |

</details>

## Limits

- Routing costs quality: 90.8% good answers against 95.8% for the large model alone. Raise it by lowering `threshold`.
- Difficulty is judged by simple rules. A hard question in plain words can go to the small model.
- The cache is in memory, for one process. It scans every entry, so keep it to a few thousand. The guards know English opposites only.
- Streamed replies are routed but not cached or counted in dollars.
- It listens on localhost and has no login. Do not expose it to a network as it is.

## Development

```sh
git clone https://github.com/harshita-phulwani/tokenthrift
cd tokenthrift
pip install -e .
python -m unittest discover -s tests
python benchmarks/run.py          # rewrites benchmarks/results.json
```

The parts: [cache](src/tokenthrift/cache.py), [router](src/tokenthrift/router.py), [gateway](src/tokenthrift/gateway.py), [server](src/tokenthrift/server.py).

## License

[MIT](LICENSE)
