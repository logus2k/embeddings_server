"""embeddings_server — one GPU (torch) service that serves bge models for the
bulário stack, replacing llama.cpp's embedding+rerank duty:

  POST /v1/rerank  {model?, query, documents[], top_n?}
        -> {results:[{index, relevance_score}]}  (sorted desc; Jina/Cohere contract)
        bge-reranker-v2-m3, fp16, DYNAMIC MICRO-BATCHING (coalesces concurrent
        requests into one GPU forward).

  POST /embed      {texts[], dense?=true, sparse?=false}
        -> {vectors:[[...]], sparse:[{indices,weights}]}
        bge-m3 dense (CLS-pooled, L2-normalized) + learned sparse (sparse_linear
        head). Only active when EMBED_ENABLED=true (VRAM: ~1.1 GB fp16). The
        thing llama.cpp CANNOT do is the sparse vectors.

  GET  /health

Env:
  RERANK_DEVICE            cuda / xpu / cpu (default: the GPU PyTorch finds - cuda, then xpu - else cpu)
  RERANK_MODEL_PATH        (default on-disk bge-reranker-v2-m3)
  RERANK_MAX_LENGTH        per-pair token cap (default 512; model max 8192)
  RERANK_MAX_BATCH         pairs at which the batcher stops waiting for more requests to join (default 64); the
                           forwards themselves are bounded by RERANK_TOKEN_BUDGET
  RERANK_BATCH_WINDOW_MS   coalescing window (default 5 ms)
  EMBED_ENABLED            load bge-m3 for /embed (default false)
  EMBED_MODEL_PATH         (default on-disk bge-m3)
  EMBED_MAX_LENGTH         (default 512; model max 8192)
  EMBED_CONCURRENCY        /embed requests computed at once (default 4)
  EMBED_BACKEND            torch (default) or openvino (ov_backend.py: the Intel Arc without PyTorch's xpu runtime - its
                           models the fp32 ONNX exports RERANK_ONNX_PATH / EMBED_ONNX_PATH, compiled into OV_CACHE_DIR)

GPU memory given back when idle: PyTorch keeps the memory a batch needed reserved afterwards, at its peak (measured
2026-10-15: 4,106 MiB held after a day of ingestion, ~1.5 GB of it free blocks). After GPU_RELEASE_IDLE_SECONDS (120)
with no rerank or embed in flight, the free blocks go back to the card (empty_cache() of the device the models run on:
torch.cuda on NVIDIA, torch.xpu on an Intel Arc); the models stay.
GPU_RELEASE_IDLE (true) turns it off. GET /admin/gpu-memory reads it, PUT /admin/gpu-memory {release_when_idle?,
idle_seconds?} sets it (Cortex, from its settings). ADMIN_TOKEN, when set, is the bearer token these two routes need
(as ingestion-server's API_TOKEN: empty = open, a development posture) - the other routes stay open on the internal
networks, but ~30 containers share those, and any of them could change the release.

Threads: the reranker has its own worker thread and /embed its own pool. Both used to go through asyncio's
shared default pool, so a burst of /embed requests (CPU work) made /v1/rerank (GPU work) queue behind it:
64 embeds + 64 reranks at once -> reranks up to 14 s instead of 1.5 s (measured 2026-09-29). Embeds at once,
measured with 32 requests (wall) / the 64+64 burst (rerank worst): 1 -> 17.9 s / 1.8 s, 2 -> 16.4 / 2.7,
4 -> 9.6 / 2.2, 8 -> 9.0 / 2.6, unlimited -> 9.6 / 14.2. 4 keeps the embeds' speed and the rerank's
latency, and leaves CPU for others. A failing rerank batch fails its own requests; the batcher goes on
(before, one exception ended it and every later rerank waited forever).
"""
import os, time, asyncio, gc, threading, faulthandler, signal
# every thread's stack to the log on SIGUSR1 (docker kill -s USR1 embeddings-server): the container allows no ptrace,
# so a hang could not be read (2026-11-05: one thread at 100% CPU, every rerank and embed waiting; Cortex register #332)
faulthandler.register(signal.SIGUSR1, all_threads=True)
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List, Optional
import torch
from fastapi import Body, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# OpenVINO (ov_backend.py, Cortex register #732): the models run without PyTorch's GPU runtime - torch still tokenizes
# nothing and loads only the sparse head's weights; no torch.xpu call is made (one opens the runtime, ~1.4 GB of host
# memory). RERANK_DEVICE / EMBED_DEVICE name the device ("xpu": the Arc, "cpu").
OV = os.getenv("EMBED_BACKEND", "torch").strip().lower() == "openvino"
RR_ONNX = os.getenv("RERANK_ONNX_PATH", "/models/bge-reranker-v2-m3-onnx")
EM_ONNX = os.getenv("EMBED_ONNX_PATH", "/models/bge-m3-onnx")
if OV:
    import numpy as np
    import ov_backend


def _backends() -> list:
    """The engines this process could run: PyTorch always; OpenVINO when its library and the ONNX export are here (the
    Intel image, Dockerfile.xpu - not the NVIDIA one). Cortex offers the choice only when both are (its Settings >
    Knowledge base: less memory with OpenVINO, faster ingestion with PyTorch)."""
    out = ["torch"]
    try:
        import importlib.util
        if importlib.util.find_spec("openvino") and os.path.exists(os.path.join(EM_ONNX, "model.onnx")):
            out.append("openvino")
    except Exception:  # noqa: BLE001
        pass
    return out


_BACKENDS = _backends()


def _gpu() -> str:
    """The GPU PyTorch has here: cuda (an NVIDIA build), xpu (Intel's build: Arc, also under WSL - Dockerfile.xpu),
    else cpu. Under OpenVINO the Arc, without asking PyTorch."""
    if OV:
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def _dtype(device: str):
    return torch.float32 if device == "cpu" else torch.float16


DEVICE = os.getenv("RERANK_DEVICE") or _gpu()
_DTYPE = _dtype(DEVICE)

# ---- reranker -------------------------------------------------------------
RR_PATH = os.getenv("RERANK_MODEL_PATH",
                    "/models/bge-reranker-v2-m3")
RR_MAXLEN = int(os.getenv("RERANK_MAX_LENGTH", "512"))
RR_MAXBATCH = int(os.getenv("RERANK_MAX_BATCH", "64"))
RR_WINDOW = float(os.getenv("RERANK_BATCH_WINDOW_MS", "5")) / 1000.0
# padded tokens per forward pass, at most: a batch runs in groups of similar length that fit it, so a long text no longer
# pads a whole batch to its length (RERANK_MAX_BATCH x RERANK_MAX_LENGTH was the only bound; with the length raised to
# the model's 8192, 64 x 8192 could not fit beside the other models on a shared card). Default: the old worst case,
# 64 x 512 - batches of ordinary texts run exactly as before
RR_TOKEN_BUDGET = int(os.getenv("RERANK_TOKEN_BUDGET", str(64 * 512)))

# ---- embeddings (optional) ------------------------------------------------
EMBED_ENABLED = os.getenv("EMBED_ENABLED", "false").lower() in ("1", "true", "yes")
EM_PATH = os.getenv("EMBED_MODEL_PATH", "/models/bge-m3")
EM_MAXLEN = int(os.getenv("EMBED_MAX_LENGTH", "512"))
# Embeddings can run on a SEPARATE device from the reranker. Default CPU so the
# sparse model adds 0 VRAM (query-time sparse = one short text; the fleet keeps
# dense on llama-vision). Set EMBED_DEVICE=cuda (or xpu) for bulk/ingestion throughput.
EM_DEVICE = os.getenv("EMBED_DEVICE", "cpu")
EMBED_CONCURRENCY = max(1, int(os.getenv("EMBED_CONCURRENCY", "4")))
EM_TOKEN_BUDGET = int(os.getenv("EMBED_TOKEN_BUDGET", str(32 * 512)))   # as RERANK_TOKEN_BUDGET, for /embed
_RR_POOL = ThreadPoolExecutor(1, thread_name_prefix="rerank")
_EM_POOL = ThreadPoolExecutor(EMBED_CONCURRENCY, thread_name_prefix="embed")
_EM_DTYPE = _dtype(EM_DEVICE)

# Started by a lease's release (the process re-executed itself, _reexec): the models stay in host memory and the GPU is
# not touched - a live CUDA context alone holds ~440 MiB of the card (measured 2026-11-17, Cortex register #468), which
# moving the models to the host could not give back. The next request, /admin/load or the lapse brings them to the GPU.
_START_UNTIL = float(os.environ.pop("EMB_LEASE_UNTIL", "0") or 0)
_START_RELEASED = _START_UNTIL > time.time()
# The reranker itself can be off the accelerator while the rest stays (PUT /admin/models {reranker: "unloaded"}): Cortex's
# Settings > Knowledge base > Ranker = Fusion orders without it (its register #725). RERANK_START=unloaded starts so.
_RR = {"state": "unloaded" if os.getenv("RERANK_START", "loaded").strip().lower() == "unloaded" else "loaded"}
_rr_lock = threading.Lock()           # a rerank and a move of the reranker never overlap
# The reranker has run in this process: its first forward on an Intel Arc left ~1.4 GB of host memory with the GPU
# runtime (its compiler and the code it compiled - measured 2026-11-29, Cortex register #740) that dropping the model
# does not give back; unloading it then starts the process again without it (_rr_set)
_RR_RAN = [False]
_RR_START = "cpu" if (_START_RELEASED or _RR["state"] == "unloaded") else DEVICE
_EM_START = "cpu" if _START_RELEASED else EM_DEVICE
print(f"[emb-srv] device={DEVICE} rerank={RR_PATH} embed_enabled={EMBED_ENABLED}"
      f"{' (lease: released, models in host memory)' if _START_RELEASED else ''}", flush=True)


def _trim() -> None:
    """Freed memory handed back to the system: glibc keeps what Python and PyTorch free for reuse, so a model dropped,
    or loaded in host memory then moved to the GPU, still counted in the process (4.4 GB of WSL's memory with only
    bge-m3 in use on the Arc, Cortex register #740)."""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001 - not glibc: nothing to hand back this way
        pass


def _rr_tokenizer():
    """The reranker's tokenizer, loaded with the model and dropped with it: ~357 MB of host memory (measured 2026-11-30),
    held for nothing while the reranker is unloaded (Ranking = Fusion)."""
    global _rr_tok
    if _rr_tok is None:
        _rr_tok = AutoTokenizer.from_pretrained(RR_PATH)
    return _rr_tok


def _rr_build(device: str):
    """The reranker read from disk onto `device` (~4.5 s on the Arc), in its own device's precision (_DTYPE: float16 on a
    GPU) even when that is the host while the GPU is lent out - so it goes back to the card as it was."""
    _rr_tokenizer()
    if OV:
        return ov_backend.Model(RR_ONNX, ov_backend.device_of(device), "logits")
    m = AutoModelForSequenceClassification.from_pretrained(RR_PATH, dtype=_DTYPE).to(device).eval()
    _trim()
    return m


_t = time.time()
_rr_tok = None                        # loaded with the reranker (_rr_tokenizer)
# unloaded (Ranker = Fusion): not loaded at all - read from disk when it is turned on or asked for (_rr_set, _rr_score)
_rr_model = None if _RR["state"] == "unloaded" else _rr_build(_RR_START)
print(f"[emb-srv] reranker {'ready' if _rr_model is not None else 'not loaded (unloaded)'} in {time.time()-_t:.1f}s "
      f"(max_len={RR_MAXLEN} max_batch={RR_MAXBATCH} window={RR_WINDOW*1000:.0f}ms)", flush=True)

_em_tok = _em_model = _sparse_linear = None
if EMBED_ENABLED:
    _t = time.time()
    _em_tok = AutoTokenizer.from_pretrained(EM_PATH)
if EMBED_ENABLED and OV:
    # the same sparse head as PyTorch's (sparse_linear.pt), applied on the CPU to OpenVINO's hidden states
    _em_model = ov_backend.Model(EM_ONNX, ov_backend.device_of(_EM_START), "hidden")
    sd = torch.load(os.path.join(EM_PATH, "sparse_linear.pt"), map_location="cpu")
    _SP_W, _SP_B = sd["weight"].float().numpy(), sd["bias"].float().numpy()          # [1, H], [1]
    _sparse_linear = True
    print(f"[emb-srv] bge-m3 (dense+sparse) ready in {time.time()-_t:.1f}s on {_EM_START} (openvino)", flush=True)
elif EMBED_ENABLED:
    _em_model = AutoModel.from_pretrained(EM_PATH, dtype=_EM_DTYPE).to(_EM_START).eval()
    # learned-sparse head: Linear(hidden, 1); weights in sparse_linear.pt
    sd = torch.load(os.path.join(EM_PATH, "sparse_linear.pt"), map_location=_EM_START)
    _sparse_linear = torch.nn.Linear(_em_model.config.hidden_size, 1)
    _sparse_linear.load_state_dict(sd)
    _sparse_linear = _sparse_linear.to(_EM_START).to(_EM_DTYPE).eval()
    del sd
    _trim()                            # the host copy the weights were read into, now that they are on the GPU
    print(f"[emb-srv] bge-m3 (dense+sparse) ready in {time.time()-_t:.1f}s on {_EM_START}", flush=True)


# ==== GPU memory given back when idle =====================================
_GPU = {"release_when_idle": os.getenv("GPU_RELEASE_IDLE", "true").strip().lower() not in ("0", "false", "no", "off"),
        "idle_seconds": max(10, int(os.getenv("GPU_RELEASE_IDLE_SECONDS", "120")))}
_gpu_lock = threading.Lock()          # held while the work in flight is counted, and while memory is given back
_gpu_busy = [0]
_gpu_last = [time.monotonic()]
_gpu_released = [True]                # nothing used since the last release: nothing to give back
_gpu_freed_total = [0.0]
# The lease (Cortex's GPU ledger, as the speech services' /admin/release): the models moved to host memory for
# `minutes`; the next request, or the lapse of the lease, brings them back.
_lease = ({"state": "released", "until": _START_UNTIL, "reason": os.environ.pop("EMB_LEASE_REASON", ""),
           "by": os.environ.pop("EMB_LEASE_BY", "")} if _START_RELEASED else {"state": "loaded", "until": None, "reason": "", "by": ""})
_restarting = [False]


def _models_to(host: bool) -> None:
    """Every model on an accelerator to the host (host=True) or back to its device. Called under _gpu_lock, nothing in flight."""
    if OV:                                             # no host copy to move to: dropped, compiled again from the cache
        with _rr_lock:
            if _rr_model is not None:
                _rr_model.unload() if host else _rr_model.load()
        if _em_model is not None and EM_DEVICE != "cpu":
            _em_model.unload() if host else _em_model.load()
        _trim()
        return
    with _rr_lock:
        if _rr_model is not None:                      # unloaded: there is no reranker to move
            _rr_model.to("cpu" if host else DEVICE)
    if _em_model is not None and EM_DEVICE != "cpu":
        em_dev = "cpu" if host else EM_DEVICE
        _em_model.to(em_dev)
        _sparse_linear.to(em_dev)
    gc.collect()
    for a in _accelerators():
        a.empty_cache()
    _trim()


def _gpu_work(fn):
    """A function that runs on the GPU: counted while it runs, the idle clock restarted when it ends."""
    def run(*args, **kwargs):
        with _gpu_lock:
            if _lease["state"] == "released":            # lent out: this request brings the models back
                _t = time.time()
                _models_to(host=False)
                _lease.update(state="loaded", until=None, reason="", by="")
                print(f"[emb-srv] gpu lease: models back in {time.time() - _t:.1f}s (a request)", flush=True)
            _gpu_busy[0] += 1
        try:
            return fn(*args, **kwargs)
        finally:
            with _gpu_lock:
                _gpu_busy[0] -= 1
                _gpu_last[0] = time.monotonic()
                _gpu_released[0] = False
    return run


def _accelerators() -> list:
    """The GPU modules the models run on: torch.cuda (NVIDIA) and/or torch.xpu (Intel Arc: Dockerfile.xpu) - the
    reranker's DEVICE and, when /embed is on, EM_DEVICE. Both have the same memory calls (memory_reserved,
    memory_allocated, empty_cache). On the CPU, none."""
    if OV:                                             # its memory is OpenVINO's, never PyTorch's (no torch.xpu call)
        return []
    used = {DEVICE} | ({EM_DEVICE} if EMBED_ENABLED else set())
    return [getattr(torch, d) for d in ("cuda", "xpu") if d in used and hasattr(torch, d) and getattr(torch, d).is_available()]


def _reserved() -> int:
    return sum(a.memory_reserved() for a in _accelerators())


def _gpu_release() -> float:
    """The free blocks handed back, when nothing is in flight; MiB given back (-1: something is running)."""
    accs = _accelerators()
    if not accs:
        _gpu_released[0] = True
        return 0.0
    print(f"[emb-srv] gpu memory: giving back (idle {time.monotonic() - _gpu_last[0]:.0f} s)", flush=True)   # a release
    # that never ends shows as this line without its "given back" one (register #332)
    with _gpu_lock:
        if _gpu_busy[0]:
            return -1.0
        before = _reserved()
        gc.collect()
        for a in accs:
            a.empty_cache()
        after = _reserved()
        _gpu_released[0] = True
    freed = (before - after) / 2**20
    _gpu_freed_total[0] += max(0.0, freed)
    print(f"[emb-srv] gpu memory: idle {time.monotonic() - _gpu_last[0]:.0f} s, {freed:.0f} MiB given back "
          f"({after / 2**20:.0f} MiB still reserved)", flush=True)
    return freed


def _initialized() -> bool:
    """A context is open on an accelerator (it holds ~440 MiB of the card while the process lives)."""
    if OV:
        return False
    return any(getattr(torch, d).is_initialized() for d in ("cuda", "xpu")
               if hasattr(torch, d) and hasattr(getattr(torch, d), "is_initialized"))


def _reexec(why: str = "without the GPU (gpu lease)") -> None:
    """The process started again in its place (same pid, same command), the lease in its environment: it comes up with
    the models in host memory and no context on the card. Holds _gpu_lock from the release on, so no request starts on
    the GPU meanwhile; waits a moment for the release's answer to reach the caller."""
    _gpu_lock.acquire()
    time.sleep(0.5)
    print(f"[emb-srv] the process starts again in its place: {why}", flush=True)
    import sys
    os.execv(sys.executable, [sys.executable, *sys.argv])


def _lease_release(reason: str, minutes: float, by: str) -> dict:
    """The models off the card for `minutes` (1-120); again = the lease renewed. Waits up to 60 s for the work in flight.
    With a context open on the card the process starts again without one (_reexec): moving the models to host memory gave
    back their memory but not the context's ~440 MiB (Cortex register #468); otherwise the models go to host memory."""
    minutes = max(1.0, min(120.0, float(minutes or 10)))
    deadline = time.monotonic() + 60
    while True:
        with _gpu_lock:
            if not _gpu_busy[0]:
                before = _reserved()
                until = time.time() + minutes * 60
                restart = _initialized() and not _restarting[0]
                if restart:
                    os.environ.update(EMB_LEASE_UNTIL=str(until), EMB_LEASE_REASON=str(reason)[:100], EMB_LEASE_BY=str(by)[:60])
                    _restarting[0] = True
                    _lease["state"] = "released"
                    threading.Thread(target=_reexec, daemon=True).start()
                elif _lease["state"] == "loaded":
                    _models_to(host=True)
                    _lease["state"] = "released"
                    _gpu_released[0] = True
                _lease.update(until=until, reason=str(reason)[:100], by=str(by)[:60])
                freed = before / 2**20 if restart else (before - _reserved()) / 2**20
                break
        if time.monotonic() > deadline:
            return {"ok": False, "error": "requests held the GPU for over 60 s", **_lease_state()}
        time.sleep(0.2)
    print(f"[emb-srv] gpu lease: released for {by or '?'} ({reason or 'no reason'}), {minutes:g} min, "
          f"{freed:.0f} MiB given back" + (" and the context: the process starts again" if restart
                                           else f" ({_reserved() / 2**20:.0f} MiB still reserved)"), flush=True)
    return {"ok": True, "freed_mib": round(freed), "restarting": restart, **_lease_state()}


def _lease_load(why: str) -> dict:
    with _gpu_lock:
        if _lease["state"] == "released":
            _t = time.time()
            _models_to(host=False)
            _lease["state"] = "loaded"
            _gpu_released[0] = False
            _gpu_last[0] = time.monotonic()
            print(f"[emb-srv] gpu lease: models back in {time.time() - _t:.1f}s ({why})", flush=True)
        _lease.update(until=None, reason="", by="")
    return {"ok": True, **_lease_state()}


def _rr_set(state: str) -> dict:
    """The reranker read from disk onto its device ("loaded"; into host memory while the GPU is lent out) or dropped
    ("unloaded": neither the card nor host memory holds it - it was moved to host memory until 2026-11-29, ~2 GB of
    the laptop's RAM for a model not in use, Cortex register #740)."""
    global _rr_model, _rr_tok
    with _rr_lock:
        if state != _RR["state"]:
            _t = time.time()
            before = _reserved()
            if state == "loaded":
                _rr_model = _rr_build("cpu" if _lease["state"] == "released" else DEVICE)
            else:
                _rr_model = None
                _rr_tok = None
                gc.collect()
                for a in _accelerators():
                    a.empty_cache()
                _trim()
                if not OV and _RR_RAN[0] and DEVICE == "xpu" and _lease["state"] == "loaded" and not _restarting[0]:
                    # what its runs left with the GPU runtime goes only with the process: it starts again in its place
                    # (~10 s; /embed waits for it) with the reranker not loaded and bge-m3 where it is
                    os.environ.update(RERANK_START="unloaded", EMBED_DEVICE=EM_DEVICE)
                    _restarting[0] = True
                    print("[emb-srv] reranker unloaded after it ran: the process starts again to give back the GPU "
                          "runtime's host memory (~1.4 GB)", flush=True)
                    threading.Thread(target=_reexec, args=("the reranker unloaded after it ran",), daemon=True).start()
            _RR["state"] = state
            moved = (before - _reserved()) / 2**20
            print(f"[emb-srv] reranker {state} in {time.time() - _t:.1f}s ({abs(moved):.0f} MiB of the card "
                  f"{'given back' if moved >= 0 else 'taken'}; {'read from disk' if state == 'loaded' else 'dropped'})",
                  flush=True)
    return _models_state()


def _em_set(where: str) -> dict:
    """bge-m3 on the accelerator ("gpu": cuda or xpu, float16) or the CPU ("cpu", float32), moved at runtime: waits up
    to 60 s for the work in flight, and no request starts meanwhile (_gpu_lock)."""
    global EM_DEVICE, _EM_DTYPE
    target = _gpu() if where == "gpu" else "cpu"
    if _em_model is None or target == EM_DEVICE:
        return _models_state()
    deadline = time.monotonic() + 60
    while True:
        with _gpu_lock:
            if not _gpu_busy[0] and OV:
                _t = time.time()
                _em_model.move(ov_backend.device_of(target))
                was, EM_DEVICE = EM_DEVICE, target
                print(f"[emb-srv] embedder moved {was} -> {target} in {time.time() - _t:.1f}s (openvino)", flush=True)
                return _models_state()
            if not _gpu_busy[0]:
                _t = time.time()
                dtype = _dtype(target)
                _em_model.to(target, dtype=dtype)
                _sparse_linear.to(target, dtype=dtype)
                was, EM_DEVICE, _EM_DTYPE = EM_DEVICE, target, dtype
                gc.collect()
                for a in [getattr(torch, d) for d in ("cuda", "xpu") if hasattr(torch, d) and getattr(torch, d).is_available()]:
                    a.empty_cache()
                print(f"[emb-srv] embedder moved {was} -> {target} in {time.time() - _t:.1f}s", flush=True)
                return _models_state()
        if time.monotonic() > deadline:
            return {"ok": False, "error": "requests held the models for over 60 s", **_models_state()}
        time.sleep(0.2)


def _models_state() -> dict:
    return {"reranker": {"state": _RR["state"], "device": DEVICE}, "embedder": {"device": EM_DEVICE, "enabled": EMBED_ENABLED},
            "accelerator": _gpu(), "backend": "openvino" if OV else "torch", "backends": _BACKENDS,
            "restarting": _restarting[0], "gpu_mib": round(_reserved() / 2**20)}


def _lease_state() -> dict:
    until = _lease["until"]
    return {"state": _lease["state"], "lease": {**_lease, "seconds_left": max(0, round(until - time.time())) if until else None},
            "gpu_mib": round(_reserved() / 2**20)}


async def _gpu_watch():
    while True:
        await asyncio.sleep(15)
        try:
            until = _lease["until"]
            if until and time.time() > until:
                await asyncio.get_running_loop().run_in_executor(None, _lease_load, "the lease lapsed")
            if (_GPU["release_when_idle"] and not _gpu_released[0] and not _gpu_busy[0]
                    and time.monotonic() - _gpu_last[0] >= _GPU["idle_seconds"]):
                await asyncio.get_running_loop().run_in_executor(None, _gpu_release)
        except Exception as e:  # noqa: BLE001 - the watcher never dies
            print(f"[emb-srv] gpu memory: release failed: {type(e).__name__}: {e}", flush=True)


def _gpu_state() -> dict:
    accs = _accelerators()
    return {**_GPU, "lease": _lease_state()["lease"], "models": _lease["state"],
            "devices": [a.__name__.split(".")[-1] for a in accs],
            "reserved_mib": round(_reserved() / 2**20),
            "allocated_mib": round(sum(a.memory_allocated() for a in accs) / 2**20),
            "released_mib": round(_gpu_freed_total[0]), "idle_for_seconds": round(time.monotonic() - _gpu_last[0]),
            # the most allocated at once since the start (the batches' working memory): what a longer limit costs
            "peak_allocated_mib": round(sum(a.max_memory_allocated() for a in accs) / 2**20),
            "max_length": {"rerank": RR_MAXLEN, "embed": EM_MAXLEN},
            "token_budget": {"rerank": RR_TOKEN_BUDGET, "embed": EM_TOKEN_BUDGET}}


def _groups(lengths: List[int], budget: int) -> List[List[int]]:
    """The indices in groups of similar length whose padded size (count x longest) stays within `budget` - a text longer
    than the budget alone in its group."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out: List[List[int]] = []
    group: List[int] = []
    for i in order:
        if group and (len(group) + 1) * lengths[i] > budget:      # sorted: this one is the group's longest
            out.append(group)
            group = []
        group.append(i)
    if group:
        out.append(group)
    return out


# ==== reranker: dynamic micro-batching =====================================
@_gpu_work
@torch.inference_mode()
def _rr_score(pairs: List[List[str]]) -> List[float]:
    global _rr_model
    with _rr_lock:
        if _RR["state"] == "unloaded":               # asked for while unloaded: read from disk onto its device (and
            _t = time.time()                         # said, so a use that still calls it under Fusion shows in the log)
            _rr_model = _rr_build(DEVICE)
            _RR["state"] = "loaded"
            print(f"[emb-srv] reranker loaded back by a request ({time.time() - _t:.1f}s)", flush=True)
        _RR_RAN[0] = True
        enc = _rr_tok(pairs, truncation=True, max_length=RR_MAXLEN)
        scores: List[float] = [0.0] * len(pairs)
        for g in _groups([len(x) for x in enc["input_ids"]], RR_TOKEN_BUDGET):
            if OV:
                inp = _rr_tok.pad({k: [enc[k][i] for i in g] for k in enc.keys()}, return_tensors="np")
                for i, s in zip(g, _rr_model.run(inp["input_ids"], inp["attention_mask"]).reshape(-1).astype(float).tolist()):
                    scores[i] = s
                continue
            inp = _rr_tok.pad({k: [enc[k][i] for i in g] for k in enc.keys()}, return_tensors="pt").to(DEVICE)
            for i, s in zip(g, _rr_model(**inp).logits.view(-1).float().cpu().tolist()):
                scores[i] = s
        return scores


class _Job:
    __slots__ = ("pairs", "future")
    def __init__(self, query, docs, loop):
        self.pairs = [[query, d] for d in docs]
        self.future = loop.create_future()


_queue: "asyncio.Queue[_Job]" = None


async def _batcher():
    loop = asyncio.get_running_loop()
    while True:
        job = await _queue.get()
        jobs = [job]; n = len(job.pairs); deadline = loop.time() + RR_WINDOW
        while n < RR_MAXBATCH:
            timeout = deadline - loop.time()
            if timeout <= 0:
                break
            try:
                nxt = await asyncio.wait_for(_queue.get(), timeout)
            except asyncio.TimeoutError:
                break
            jobs.append(nxt); n += len(nxt.pairs)
        flat: List[List[str]] = []; spans = []
        for j in jobs:
            spans.append((j, len(flat), len(flat) + len(j.pairs))); flat.extend(j.pairs)
        try:
            # every pair at once: _rr_score sorts them all by length and runs them in groups within the token budget.
            # In slices of RERANK_MAX_BATCH, each sorted alone, short and long passages shared padded forwards: a search
            # over 13 domains (6,168 passages, 2.8 M tokens) took 29.7 s that way and 18.2 s sorted together, same
            # scores to half-precision noise (largest difference 0.012, the same first 40 in the same order; 2026-11-15)
            scores = await loop.run_in_executor(_RR_POOL, _rr_score, flat)
        except Exception as e:  # noqa: BLE001 - this batch's requests fail; the batcher carries on
            print(f"[emb-srv] rerank batch failed: {type(e).__name__}: {e}", flush=True)
            for j in jobs:
                if not j.future.done():
                    j.future.set_exception(e)
            continue
        for j, a, b in spans:
            if not j.future.done():
                j.future.set_result(scores[a:b])


# ==== embeddings ===========================================================
@_gpu_work
@torch.inference_mode()
def _embed(texts: List[str], dense: bool, sparse: bool):
    """Dense vectors and/or sparse weights, in the texts' order: run in groups within EM_TOKEN_BUDGET (_groups)."""
    enc = _em_tok(texts, truncation=True, max_length=EM_MAXLEN)
    vectors = [None] * len(texts) if dense else None
    sparse_out = [None] * len(texts) if sparse else None
    for g in _groups([len(x) for x in enc["input_ids"]], EM_TOKEN_BUDGET):
        if OV:
            inp = _em_tok.pad({k: [enc[k][i] for i in g] for k in enc.keys()}, return_tensors="np")
            v, sp = _embed_batch_ov(inp["input_ids"], inp["attention_mask"], dense, sparse)
        else:
            inp = _em_tok.pad({k: [enc[k][i] for i in g] for k in enc.keys()}, return_tensors="pt").to(EM_DEVICE)
            v, sp = _embed_batch(inp, dense, sparse)
        for j, i in enumerate(g):
            if dense:
                vectors[i] = v[j]
            if sparse:
                sparse_out[i] = sp[j]
    return vectors, sparse_out


def _embed_batch_ov(ids, mask, dense: bool, sparse: bool):
    """_embed_batch's computation on OpenVINO's hidden states: dense = the CLS token L2-normalised; sparse =
    relu(sparse_linear(h)) per token, the special tokens dropped, max-pooled per token id."""
    hidden = _em_model.run(ids, mask).astype(np.float32)          # [B, T, H]
    vectors = sparse_out = None
    if dense:
        cls = hidden[:, 0]
        vectors = (cls / np.maximum(np.linalg.norm(cls, axis=1, keepdims=True), 1e-12)).tolist()
    if sparse:
        w = np.maximum(hidden @ _SP_W.T + _SP_B, 0.0)[..., 0] * mask
        special = set(_em_tok.all_special_ids)
        sparse_out = []
        for b in range(ids.shape[0]):
            agg = {}
            for tid, wt in zip(ids[b].tolist(), w[b].tolist()):
                if wt <= 0 or tid in special:
                    continue
                if wt > agg.get(tid, 0.0):
                    agg[tid] = wt
            items = sorted(agg.items())
            sparse_out.append({"indices": [k for k, _ in items], "weights": [round(v, 5) for _, v in items]})
    return vectors, sparse_out


def _embed_batch(inp, dense: bool, sparse: bool):
    out = _em_model(**inp)
    hidden = out.last_hidden_state                       # [B, T, H]
    mask = inp["attention_mask"]                         # [B, T]
    vectors = sparse_out = None
    if dense:
        cls = hidden[:, 0]                               # bge-m3 dense = CLS token
        vectors = torch.nn.functional.normalize(cls.float(), p=2, dim=-1).cpu().tolist()
    if sparse:
        w = torch.relu(_sparse_linear(hidden).squeeze(-1))   # [B, T] token weights
        w = (w * mask).float()
        ids = inp["input_ids"]
        special = set(_em_tok.all_special_ids)
        sparse_out = []
        for b in range(ids.shape[0]):
            agg = {}
            for tid, wt in zip(ids[b].tolist(), w[b].tolist()):
                if wt <= 0 or tid in special:
                    continue
                if wt > agg.get(tid, 0.0):
                    agg[tid] = wt                        # max-pool per token id
            items = sorted(agg.items())
            sparse_out.append({"indices": [k for k, _ in items],
                               "weights": [round(v, 5) for _, v in items]})
    return vectors, sparse_out


# ==== app ==================================================================
@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _queue
    _queue = asyncio.Queue()
    task = asyncio.create_task(_batcher())
    watch = asyncio.create_task(_gpu_watch())
    yield
    task.cancel()
    watch.cancel()


app = FastAPI(lifespan=_lifespan)


class RerankRequest(BaseModel):
    model: Optional[str] = None
    query: str
    documents: List[str]
    top_n: Optional[int] = None


class EmbedRequest(BaseModel):
    texts: List[str]
    dense: bool = True
    sparse: bool = False


@app.post("/v1/rerank")
async def rerank(req: RerankRequest):
    if not req.documents:
        return {"model": req.model or "bge-reranker-v2-m3", "object": "list",
                "usage": {"prompt_tokens": 0, "total_tokens": 0}, "results": []}
    job = _Job(req.query, req.documents, asyncio.get_running_loop())
    await _queue.put(job)
    scores = await job.future
    ranked = sorted(enumerate(scores), key=lambda p: -p[1])
    if req.top_n:
        ranked = ranked[:req.top_n]
    return {"model": req.model or "bge-reranker-v2-m3", "object": "list",
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
            "results": [{"index": i, "relevance_score": s} for i, s in ranked]}


@app.post("/embed")
async def embed(req: EmbedRequest):
    if not EMBED_ENABLED:
        raise HTTPException(503, "embeddings disabled (set EMBED_ENABLED=true)")
    if not req.texts:
        return {"vectors": [], "sparse": []}
    vectors, sparse = await asyncio.get_running_loop().run_in_executor(_EM_POOL, _embed, req.texts, req.dense, req.sparse)
    resp = {}
    if req.dense:
        resp["vectors"] = vectors
    if req.sparse:
        resp["sparse"] = sparse
    return resp


ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()


def admin(authorization: Optional[str] = Header(default=None)) -> None:
    if ADMIN_TOKEN and authorization != f"Bearer {ADMIN_TOKEN}":
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


class GpuMemory(BaseModel):
    release_when_idle: Optional[bool] = None
    idle_seconds: Optional[int] = None


@app.get("/admin/gpu-memory", dependencies=[Depends(admin)])
def gpu_memory_state():
    return _gpu_state()


@app.put("/admin/gpu-memory", dependencies=[Depends(admin)])
def gpu_memory_set(body: GpuMemory):
    if body.release_when_idle is not None:
        _GPU["release_when_idle"] = bool(body.release_when_idle)
    if body.idle_seconds is not None:
        _GPU["idle_seconds"] = max(10, int(body.idle_seconds))
    print(f"[emb-srv] gpu memory: release when idle {_GPU['release_when_idle']}, after {_GPU['idle_seconds']} s", flush=True)
    return _gpu_state()


class Release(BaseModel):
    reason: str = ""
    minutes: float = 10
    by: str = ""


@app.post("/admin/release", dependencies=[Depends(admin)])
async def admin_release(body: Release = Body(default=Release())):
    """{reason, minutes (1-120, default 10), by}: the models to host memory; again = the lease renewed. The next
    request, or the lapse of the lease, brings them back (Cortex's GPU ledger; as the speech services' route)."""
    return await asyncio.get_running_loop().run_in_executor(None, _lease_release, body.reason, body.minutes, body.by)


@app.post("/admin/load", dependencies=[Depends(admin)])
async def admin_load():
    return await asyncio.get_running_loop().run_in_executor(None, _lease_load, "asked")


class Models(BaseModel):
    reranker: Optional[str] = None       # "loaded" | "unloaded"
    embedder: Optional[str] = None       # "gpu" | "cpu"
    backend: Optional[str] = None        # "openvino" | "torch": another one starts the process again with it


@app.get("/admin/models", dependencies=[Depends(admin)])
def models_state():
    return _models_state()


@app.put("/admin/models", dependencies=[Depends(admin)])
async def models_set(body: Models):
    """Where the models are (Cortex, from its settings: the Ranker and the embedder's device)."""
    if body.reranker is not None and body.reranker not in ("loaded", "unloaded"):
        raise HTTPException(400, "reranker: loaded or unloaded")
    if body.embedder is not None and body.embedder not in ("gpu", "cpu"):
        raise HTTPException(400, "embedder: gpu or cpu")
    loop = asyncio.get_running_loop()
    out = _models_state()
    if body.reranker is not None:
        out = await loop.run_in_executor(None, _rr_set, body.reranker)
    if body.embedder is not None:
        out = await loop.run_in_executor(None, _em_set, body.embedder)
    current = "openvino" if OV else "torch"
    if body.backend and body.backend != current and body.backend in _BACKENDS and not _restarting[0]:
        # the engine is chosen when the process starts: it starts again in its place with the other one (~6 s; the
        # first OpenVINO start compiles for up to a minute), the reranker's state and bge-m3's device kept
        os.environ.update(EMBED_BACKEND=body.backend, RERANK_START=_RR["state"], EMBED_DEVICE=EM_DEVICE)
        _restarting[0] = True
        threading.Thread(target=_reexec, args=(f"the engine switched {current} -> {body.backend}",), daemon=True).start()
        out = {**_models_state(), "restarting": True, "backend_next": body.backend}
    return out


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "backend": "openvino" if OV else "torch", "rerank_model": RR_PATH, "rerank_state": _RR["state"],
            "rerank_max_batch": RR_MAXBATCH, "embed_enabled": EMBED_ENABLED,
            "embed_model": EM_PATH if EMBED_ENABLED else None,
            "embed_device": EM_DEVICE if EMBED_ENABLED else None}
