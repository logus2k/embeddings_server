"""The second reranker's scores from its own service (RERANK2_URL, vllm_rerank/): a stand-in service that records what it is
asked, no GPU and no weights. Run in the service's image:
  docker run --rm -v "$PWD":/src:ro -w /src -e PYTHONDONTWRITEBYTECODE=1 embeddings-server:1.0 python tests/test_rerank_service.py"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

asked, answer = [], {"short": False}


class Service(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        asked.append((self.path, self.headers.get("Authorization")))
        out = {"ok": True, "freed_mib": 7}
        if self.path == "/score":
            s = [-3.0 - len(i) / 1000 for i in body["ids"]]
            out = {"scores": s[1:] if answer["short"] else s}
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(out).encode())

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status": "ok"}')

    def log_message(self, *a):
        pass


server = HTTPServer(("127.0.0.1", 0), Service)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ.update(RERANK_START="unloaded", RERANK_DEVICE="cpu", EMBED_ENABLED="false", EMBED_DEVICE="cpu", BGE_ENABLED="false",
                  RERANK2_ENABLED="true", RERANK2_URL=f"http://127.0.0.1:{server.server_port}", ADMIN_TOKEN="t")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402


class Tok:
    def apply_chat_template(self, m, **k):
        return m[0]["content"][0]["text"] + " " + m[1]["content"][0]["text"]

    def __call__(self, texts, **k):
        return {"input_ids": [[1] * len(t) for t in texts]}


def fresh():
    asked.clear()
    answer["short"] = False
    app._rr2_tok, app._rr2_model, app._RR["state"] = Tok(), app._Rr2Remote(), "loaded"
    app._lease.update(state="loaded", until=None)
    app._initialized, app._accelerators, app.DEVICE = lambda: False, lambda: [], "cuda"


def raises(fn) -> str:
    try:
        fn()
    except RuntimeError as e:
        return str(e)
    raise AssertionError("no error")


def test_scores_come_back_in_order():
    fresh()
    assert app._rr_score([["q", "long passage"], ["q", "p"]], True) == [-3.014, -3.003]
    assert [p for p, _ in asked] == ["/score"], asked


def test_a_lease_moves_its_weights_and_a_request_brings_them_back():
    fresh()
    app._lease_release("test", 5, "test")
    app._lease_release("test", 5, "test")                                  # renewed: not asked twice
    assert asked == [("/admin/release", "Bearer t")], asked
    app._rr_score([["q", "p"]], True)
    assert [p for p, _ in asked] == ["/admin/release", "/admin/load", "/score"] and app._lease["state"] == "loaded", asked


def test_a_lease_that_restarts_the_process_moves_them_too():
    fresh()
    app._initialized, app._reexec = lambda: True, lambda *a: None
    out = app._lease_release("test", 5, "test")
    app._restarting[0] = False
    assert out["restarting"] and [p for p, _ in asked] == ["/admin/release"], asked


def test_unloaded_by_the_setting():
    fresh()
    app._rr_set("unloaded")
    assert app._rr2_model is None and [p for p, _ in asked] == ["/admin/release"], asked


def test_missing_scores_are_an_error():
    fresh()
    answer["short"] = True
    assert "1 scores for 2 passages" in raises(lambda: app._rr_score([["q", "a"], ["q", "b"]], True))


def test_down_is_an_error_that_names_it():
    fresh()
    url, app.RR2_URL = app.RR2_URL, "http://127.0.0.1:9"
    try:
        assert "127.0.0.1:9 did not answer /score" in raises(lambda: app._rr_score([["q", "a"]], True))
        assert app._rr2_model.state()["status"] == "down"
        app._lease_release("test", 5, "test")                              # the others still move
        assert app._lease["state"] == "released"
    finally:
        app.RR2_URL = url


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
