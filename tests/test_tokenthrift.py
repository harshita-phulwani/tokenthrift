import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tokenthrift import Backend, Config, Gateway, SemanticCache
from tokenthrift.config import EXAMPLE
from tokenthrift.gateway import BackendError, Breaker
from tokenthrift.router import difficulty, weak
from tokenthrift.server import make_server

SMALL = Backend("small", "http://x", "s", 0, 1, 1)
LARGE = Backend("large", "http://x", "l", 1, 10, 10)


def ask(text, **kw):
    return {"messages": [{"role": "user", "content": text}], **kw}


def answer(text="fine"):
    return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 100}}


class Fake:
    def __init__(self, **replies):
        self.replies, self.calls = replies, []

    def __call__(self, backend, body):
        self.calls.append(backend.name)
        reply = self.replies.get(backend.name, answer())
        if isinstance(reply, Exception):
            raise reply
        return reply


class Cache(unittest.TestCase):
    def pair(self, a, b):
        cache = SemanticCache()
        cache.put("s", a, "A")
        return cache.get("s", b) is not None

    def test_rephrasing_hits(self):
        self.assertTrue(self.pair("How do I reset my password?", "please tell me how I can reset the password"))

    def test_near_misses_do_not(self):
        for a, b in [("Where is order 41?", "Where is order 42?"), ("How do I enable backups?", "How do I disable backups?"),
                     ("Which cards work?", "Which cards do not work?"), ("Do you deliver to France?", "Do you deliver to Spain?"),
                     ("Is version 1.2 supported?", "Is version 1.3 supported?")]:
            self.assertFalse(self.pair(a, b), (a, b))

    def test_expiry_size_and_scope(self):
        now = [0.0]
        cache = SemanticCache(ttl=10, max_entries=2, clock=lambda: now[0])
        for i in range(3):
            cache.put("s", f"question {i}", i)
        self.assertIsNone(cache.get("s", "question 0"))
        self.assertEqual(cache.get("s", "question 2"), (2, "exact"))
        self.assertIsNone(cache.get("other", "question 2"))
        now[0] = 11
        self.assertIsNone(cache.get("s", "question 2"))


class Routing(unittest.TestCase):
    def test_easy_and_hard(self):
        self.assertLess(difficulty(ask("Translate 'cat' to French")["messages"]), 0.2)
        self.assertGreater(difficulty(ask("Debug this and compare the trade-offs:\n```\nx\n```")["messages"]), 0.5)

    def test_weak_answers(self):
        self.assertIsNone(weak({}, answer()))
        self.assertIsNotNone(weak({}, answer("I'm not sure.")))
        self.assertIsNotNone(weak({"response_format": {"type": "json_object"}}, answer("nope")))
        self.assertIsNone(weak({"response_format": {"type": "json_object"}}, answer("{}")))


class Behaviour(unittest.TestCase):
    def gateway(self, fake, **kw):
        return Gateway(Config((SMALL, LARGE), **kw), fake)

    def test_weak_answer_escalates_and_both_calls_are_billed(self):
        fake = Fake(small=answer("I don't know"))
        _, meta = self.gateway(fake).complete(ask("hi"))
        self.assertEqual(fake.calls, ["small", "large"])
        self.assertAlmostEqual(meta.cost, (200 * 1 + 200 * 10) / 1e6)

    def test_failure_falls_back_and_a_weak_answer_beats_none(self):
        fake = Fake(small=BackendError("down"))
        self.assertEqual(self.gateway(fake).complete(ask("hi"))[1].backend, "large")
        fake = Fake(small=answer("I don't know"), large=BackendError("down"))
        self.assertEqual(self.gateway(fake).complete(ask("hi"))[1].backend, "small")

    def test_bad_request_is_not_retried(self):
        fake = Fake(small=BackendError("bad", 400, retry=False))
        with self.assertRaises(BackendError):
            self.gateway(fake).complete(ask("hi"))
        self.assertEqual(fake.calls, ["small"])

    def test_breaker_skips_a_dead_backend(self):
        fake = Fake(small=BackendError("down"))
        gateway = self.gateway(fake, cache=False)
        for _ in range(5):
            gateway.complete(ask("hi"))
        self.assertEqual(fake.calls.count("small"), 3)

    def test_breaker_recovers(self):
        now = [0.0]
        breaker = Breaker(1, 10, lambda: now[0])
        breaker.record(False)
        self.assertTrue(breaker.open)
        now[0] = 11
        self.assertFalse(breaker.open)

    def test_users_contexts_and_settings_do_not_share_answers(self):
        fake = Fake()
        gateway = self.gateway(fake)
        gateway.complete(ask("hello there"), "ann")
        gateway.complete(ask("hello there"), "ann")
        self.assertEqual(len(fake.calls), 1)
        gateway.complete(ask("hello there"), "bob")
        gateway.complete(ask("hello there", max_tokens=5), "ann")
        gateway.complete({"messages": [{"role": "system", "content": "Be rude"}, *ask("hello there")["messages"]]}, "ann")
        gateway.complete(ask("hello there", temperature=1), "ann")
        gateway.complete(ask("hello there", tools=[{}]), "ann")
        self.assertEqual(len(fake.calls), 6)

    def test_simultaneous_twins_share_one_call(self):
        calls, gate = [], threading.Event()

        def slow(backend, body):
            calls.append(1)
            gate.wait(5)
            return answer()
        gateway = self.gateway(slow)
        threads = [threading.Thread(target=gateway.complete, args=(ask("same"),)) for _ in range(6)]
        for t in threads:
            t.start()
        time.sleep(0.2)
        gate.set()
        for t in threads:
            t.join(5)
        self.assertEqual(len(calls), 1)
        self.assertEqual(gateway.snapshot()["reused"], 5)

    def test_config_errors(self):
        for bad in ((), (SMALL, SMALL), (Backend("a", "ftp://x", "m"),)):
            with self.assertRaises(ValueError):
                Config(bad)
        Config(tuple(Backend(**b) for b in EXAMPLE["backends"]))


class Upstream(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        if body.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in ("a", "b"):
                self.wfile.write(f"data: {part}\n\n".encode())
            return
        data = json.dumps(answer(f"from {body['model']}")).encode()
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class Http(unittest.TestCase):
    def run_server(self, server):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_over_real_sockets(self):
        up = self.run_server(ThreadingHTTPServer(("127.0.0.1", 0), Upstream))
        dead = Backend("dead", "http://127.0.0.1:9", "d", 0, timeout=2)
        base = self.run_server(make_server(Gateway(Config((dead, Backend("live", up, "real-model", 1)))), 0))

        def post(body):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            return urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", data), timeout=15)
        for source in ("backend", "exact"):
            with post(ask("hello")) as r:
                self.assertEqual(r.headers["X-Tokenthrift-Source"], source)
                self.assertIn("from real-model", r.read().decode())
        with post(ask("hello", stream=True)) as r:
            self.assertEqual(r.read(), b"data: a\n\ndata: b\n\n")
        with self.assertRaises(urllib.error.HTTPError) as caught:
            post(b"[]")
        self.assertEqual(caught.exception.code, 400)
        caught.exception.close()
        with urllib.request.urlopen(base + "/stats", timeout=5) as r:
            self.assertEqual(json.load(r)["exact"], 1)


if __name__ == "__main__":
    unittest.main()
