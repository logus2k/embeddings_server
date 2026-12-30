"""/embed tells its work when the caller has left (app._watch; Cortex register #936): the real server on a local port,
the model's work replaced by a stand-in that takes 0.3 s a text. Run in the service's image:
  docker run --rm -v "$PWD":/src:ro -w /src -e PYTHONDONTWRITEBYTECODE=1 embeddings-server:1.0 python tests/test_embed_abandoned.py"""
import json
import os
import socket
import sys
import threading
import time
import urllib.request

os.environ.update(RERANK_START="unloaded", RERANK_DEVICE="cpu", EMBED_ENABLED="false", EMBED_DEVICE="cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
import uvicorn  # noqa: E402

done: list = []                                           # (texts finished, stopped because the caller left) per call


def slow(texts, dense, sparse, dense_model, query, gone=None):
    n = 0
    try:
        for _ in texts:
            app._left(gone)
            time.sleep(0.3)
            n += 1
        done.append((n, False))
        return [[0.0, 1.0] for _ in texts], None
    except app.Abandoned:
        done.append((n, True))
        raise


def post(port, texts, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/embed", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"texts": texts, "dense": True, "sparse": False}).encode())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def test_the_work_of_a_caller_who_left_stops_and_the_next_call_is_answered():
    app.EMBED_ENABLED, app._embed_with = True, slow
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app.app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    try:
        assert len(post(port, ["a", "b"], 10)["vectors"]) == 2 and done == [(2, False)]      # a caller that waits: all of it
        try:
            post(port, [str(n) for n in range(40)], 1.0)          # 12 s of work, the caller gives up after 1 s
            raise AssertionError("the call should have timed out")
        except (TimeoutError, socket.timeout, OSError):
            pass
        t0 = time.time()
        assert len(post(port, ["c"], 10)["vectors"]) == 1         # the next call: not behind 11 s of abandoned work
        waited = time.time() - t0
        assert waited < 4, waited
        for _ in range(50):                                       # the abandoned work says so within a few texts
            if any(left for _, left in done):
                break
            time.sleep(0.1)
        stopped = [n for n, left in done if left]
        assert len(stopped) == 1 and stopped[0] < 20, done        # of its 40 texts; the caller's leaving is seen within ~1 s
    finally:
        server.should_exit = True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
