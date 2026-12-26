from __future__ import annotations

import argparse
import json
import random
import sys

from .config import EXAMPLE, Config
from .gateway import Gateway
from .server import make_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tokenthrift", description="An OpenAI-compatible gateway that spends less.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="print a starter config")
    p = sub.add_parser("serve", help="start the gateway")
    p.add_argument("--config", help="JSON file; see 'tokenthrift init'")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--demo", action="store_true", help="use simulated models and sample traffic")
    args = parser.parse_args(argv)
    if args.command == "init":
        print(json.dumps(EXAMPLE, indent=2))
        return 0
    try:
        if args.demo:
            from .sim import CONFIG, Models, workload
            tasks = workload(random.Random(1), 400)
            gateway = Gateway(CONFIG, Models(tasks))
            for task in tasks:
                gateway.complete({"messages": [{"role": "user", "content": task.prompt}]})
        elif args.config:
            gateway = Gateway(Config.load(args.config))
        else:
            parser.error("give --config or --demo")
        server = make_server(gateway, args.port)
    except (OSError, ValueError) as exc:
        print(f"tokenthrift: {exc}", file=sys.stderr)
        return 2
    print(f"Gateway: http://127.0.0.1:{args.port}/v1   Dashboard: http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
