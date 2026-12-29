"""Where each model is, through a start, a move of bge-m3 and a lease of the card: stand-in models that record the
device they are sent to, no GPU and no weights. Run in the service's image:
  docker run --rm -v "$PWD":/src:ro -w /src -e PYTHONDONTWRITEBYTECODE=1 embeddings-server:1.0 python tests/test_devices.py"""
import os
import sys
import threading

os.environ.update(RERANK_START="unloaded", RERANK_DEVICE="cpu", EMBED_ENABLED="false", EMBED_DEVICE="cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
import torch  # noqa: E402


class Model:
    def __init__(self, at):
        self.at, self.dtype = at, None

    def to(self, device, dtype=None):
        self.at, self.dtype = device, dtype or self.dtype
        return self


def fresh(em="cuda", dn="cuda"):
    app.DEVICE, app.EM_DEVICE, app.DN_DEVICE = "cuda", em, dn
    app._em_model, app._sparse_linear, app._dn_model, app._rr2_model = Model(em), Model(em), Model(dn), Model("cuda")
    app._rr_model = None
    app._lease.update(state="loaded", until=None)
    app._gpu_busy[0] = app._cpu_busy[0] = 0
    app._gpu = lambda: "cuda"
    app._accelerators = lambda: []
    app._initialized = lambda: False


def at():
    return app._em_model.at, app._sparse_linear.at, app._dn_model.at, app._rr2_model.at


def test_only_bge_m3_moves():
    fresh()
    app._em_set("cpu")
    assert at() == ("cpu", "cpu", "cuda", "cuda") and app._em_model.dtype == torch.float32, at()
    app._em_set("gpu")
    assert at() == ("cuda",) * 4 and app._em_model.dtype == torch.float16, at()


def test_a_lease_brings_each_back_where_it_was():
    fresh()
    app._em_set("cpu")
    app._lease_release("test", 5, "test")
    assert at() == ("cpu",) * 4, at()
    app._lease_load("test")
    assert at() == ("cpu", "cpu", "cuda", "cuda"), at()


def test_moved_while_lent_out():
    fresh(em="cpu")
    app._lease_release("test", 5, "test")
    app._em_set("gpu")
    assert at() == ("cpu",) * 4 and app.EM_DEVICE == "cuda", at()      # nothing on the card while it is lent
    app._lease_load("test")
    assert at() == ("cuda",) * 4, at()


def test_bge_m3_on_the_cpu_leaves_the_card_alone():
    fresh(em="cpu")
    app._lease_release("test", 5, "test")
    seen = []
    app._em_work(lambda: seen.append((app._gpu_busy[0], app._cpu_busy[0])))()
    assert seen == [(0, 1)] and app._cpu_busy[0] == 0 and app._lease["state"] == "released", seen
    app._gpu_work(lambda: None)()                                      # Nemotron's request does bring the card's back
    assert at() == ("cpu", "cpu", "cuda", "cuda") and app._lease["state"] == "loaded", at()


def test_on_the_card_as_before():
    fresh()
    app._lease_release("test", 5, "test")
    seen = []
    app._em_work(lambda: seen.append((app._gpu_busy[0], app._cpu_busy[0])))()
    assert seen == [(1, 0)] and at() == ("cuda",) * 4, (seen, at())


def test_a_release_does_not_restart_over_a_cpu_request():
    fresh(em="cpu")
    app._initialized = lambda: True
    restarts = []
    app._reexec = lambda *a: restarts.append(1)
    app._cpu_busy[0] = 1
    assert app._lease_release("test", 5, "test")["restarting"] is False and at() == ("cpu",) * 4
    fresh(em="cpu")
    app._initialized = lambda: True
    assert app._lease_release("test", 5, "test")["restarting"] is True
    for t in threading.enumerate():
        if t is not threading.current_thread() and t.daemon:
            t.join(2)
    assert restarts == [1] and os.environ["EMBED_DEVICE"] == "cpu"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
