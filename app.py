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
        encoding="base64": the dense vectors as raw numbers instead of JSON lists - {vectors_b64: little-endian
        float32, all rows in one string, dimensions}. For many texts at once: 256 vectors of 2,048 numbers took
        ~700 ms to write as JSON (11 MB) and ~200 to read, against ~40 ms of the model (2026-12-27).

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
  EMBED_CPU_TOKEN_BUDGET   padded tokens of one of bge-m3's forward passes while it runs on the CPU (default 2048, never
                           more than EMBED_TOKEN_BUDGET): padding costs the CPU as much as text. 16 passages of a bank
                           domain, 7,863 tokens, took 28.8 s at 16,384 and 10.6 s at 2,048 (2026-12-28)
  EMBED_CONCURRENCY        /embed requests computed at once (default 4)
  DENSE_ENABLED            load a second, dense-only embedding model beside bge-m3 (default false): /embed with
                           dense_model=<its name> answers its vectors, and bge-m3's sparse weights when asked for both
  DENSE_MODEL_PATH         (default on-disk harrier-oss-v1-0.6b: a decoder - the LAST token is the text's vector, the
                           padding on the left; a question is given DENSE_QUERY_PREFIX, a passage is given as it is)
  DENSE_MODEL_NAME         the name callers ask for (default: the folder's name)
  DENSE_DEVICE             where it runs (default: RERANK_DEVICE's). Its own, not EMBED_DEVICE's: bge-m3 can be on the CPU
                           (EMBED_DEVICE=cpu, or PUT /admin/models {embedder: "cpu"}) while this one stays on the GPU
  DENSE_QUERY_PREFIX       what a question is given first (default: harrier's instruction); DENSE_PASSAGE_PREFIX the
                           same for a passage (default none); DENSE_POOL last (default) or mean (the mean of the
                           text's tokens); DENSE_DTYPE the precision on the GPU when not the embedder's (bfloat16).
                           nvidia/Nemotron-3-Embed-1B-BF16: "query: ", "passage: ", mean, bfloat16 (its card)
  RERANK2_ENABLED          load a second reranker beside the first (default false): /v1/rerank with
                           model=<its name> is scored by it, every other request by the first, as before
  RERANK2_MODEL_PATH       (default on-disk Nemotron-3.5-Rerank-1B-BF16: its own model code, in its folder, is run -
                           trust_remote_code; a pair is written with the checkpoint's chat template)
  RERANK2_MODEL_NAME       the name callers ask for (default: the folder's name)
  RERANK2_URL              the service that computes its scores (vllm_rerank/: vLLM), e.g. http://rerank-vllm:8600;
                           empty (default): this process, on PyTorch
  RERANK2_CALIBRATION      a JSON file {x: [...], y: [...]}: the second reranker's raw score x is answered as y
                           (straight lines between the points) - bge-reranker-v2-m3's logit scale, which every
                           caller's thresholds are set on; the raw score is answered beside it (raw_score). Default
                           calibration/<name>.json beside this file; none = raw scores
  RERANK2_TOKEN_BUDGET     padded tokens of one of its forward passes (default RERANK_TOKEN_BUDGET)
  RERANK2_DTYPE            its precision on the GPU: bfloat16 (default, the checkpoint's) or float32; float16 overflows
  RERANK2_TEXT_ONLY        true (default): its picture encoder is not kept on the card (text pairs never run it)
  RERANK_IDLE_UNLOAD_SECONDS  with a second reranker: the FIRST one is read from disk only when a request asks for it
                           and dropped again after this many seconds without one (0, the default: loaded as always).
                           Its ~1.1 GB of the card is then held only while a caller of it is active; the first
                           request after a drop waits the ~2 s of its load
  DENSE_TOKEN_BUDGET       padded tokens of one of its forward passes (default 12000)
  EMBED_BACKEND            torch (default) or openvino (ov_backend.py: the Intel Arc without PyTorch's xpu runtime - its
                           models the fp32 ONNX exports RERANK_ONNX_PATH / EMBED_ONNX_PATH, compiled into OV_CACHE_DIR)
                           Under openvino the second dense model and the second reranker run from their exports
                           (ov_export.py: DENSE_OV_PATH / RERANK2_OV_PATH, default the checkpoint's path + "-ov"),
                           each proven at every load against what PyTorch answered in float32 (the export's
                           check.json): the device's default precision first, then 32-bit, then the processor -
                           these models overflow in 16-bit. DENSE_OV_PRECISION / RERANK2_OV_PRECISION (f32, f16)
                           name one instead; DENSE_OV_TOLERANCE (0.001, 1 - cosine) / RERANK2_OV_TOLERANCE (0.02, raw
                           score) are the limits. /health says where each runs and what its check found
  EMBED_IDLE_UNLOAD_SECONDS  openvino only: bge-m3 is compiled when a request asks for it and dropped after this many
                           seconds without one (0, the default: loaded at the start and kept)
  DENSE_IDLE_UNLOAD_SECONDS / RERANK2_IDLE_UNLOAD_SECONDS  openvino only: the second dense model / the second
                           reranker dropped after this many seconds without a request to it, compiled again (from
                           OV_CACHE_DIR) by the next one (0, the default: kept). Each is still compiled and proven
                           at the start. For a machine whose accelerator shares the host's memory with a local
                           model (an Intel Arc: ~2.5 GB each)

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
import os, time, asyncio, base64, bisect, gc, json, threading, faulthandler, signal
import urllib.request
# every thread's stack to the log on SIGUSR1 (docker kill -s USR1 embeddings-server): the container allows no ptrace,
# so a hang could not be read (2026-11-05: one thread at 100% CPU, every rerank and embed waiting; Cortex register #332)
faulthandler.register(signal.SIGUSR1, all_threads=True)
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List, Literal, Optional
import numpy as np
import torch
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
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
# BGE_ENABLED=false: neither bge-m3 nor bge-reranker-v2-m3 is loaded; a request for one of them (an /embed without
# `dense_model`, a /v1/rerank without the second reranker's name) gets a 503 that says so, and its caller is logged
# (_bge_off). The second dense model and the second reranker stay. Default true: a machine that still needs bge
BGE_ENABLED = os.getenv("BGE_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")
EM_MAXLEN = int(os.getenv("EMBED_MAX_LENGTH", "512"))
# Embeddings can run on a SEPARATE device from the reranker. Default CPU so the
# sparse model adds 0 VRAM (query-time sparse = one short text; the fleet keeps
# dense on llama-vision). Set EMBED_DEVICE=cuda (or xpu) for bulk/ingestion throughput.
EM_DEVICE = os.getenv("EMBED_DEVICE", "cpu")
EMBED_CONCURRENCY = max(1, int(os.getenv("EMBED_CONCURRENCY", "4")))
EM_TOKEN_BUDGET = int(os.getenv("EMBED_TOKEN_BUDGET", str(32 * 512)))   # as RERANK_TOKEN_BUDGET, for /embed
EM_CPU_TOKEN_BUDGET = min(EM_TOKEN_BUDGET, int(os.getenv("EMBED_CPU_TOKEN_BUDGET", "2048")))
# OpenVINO only: bge-m3 compiled when a request asks for it and dropped after this many seconds without one (0, the
# default: loaded at the start and kept). For a machine whose searches no longer ask bge-m3 (Cortex with the second
# dense model: what still asks is rare) - its memory is then held only around those requests
EM_IDLE_UNLOAD = max(0, int(os.getenv("EMBED_IDLE_UNLOAD_SECONDS") or 0)) if OV else 0
_em_lock = threading.Lock()           # bge-m3's load on demand: one at a time
_em_used = [time.monotonic()]
# OpenVINO only: the second dense model and the second reranker dropped after this many seconds without a request to
# them, compiled again from the cache by the next one (0, the default: kept). Measured on the laptop's Arc 140V
# (2026-12-29, Cortex register #929): each ~2.5 GB of memory the Arc shares with Windows; all four models beside the
# local model left Windows 0.7-1.3 GB and it paged
DN_IDLE_UNLOAD = max(0, int(os.getenv("DENSE_IDLE_UNLOAD_SECONDS") or 0)) if OV else 0
RR2_IDLE_UNLOAD = max(0, int(os.getenv("RERANK2_IDLE_UNLOAD_SECONDS") or 0)) if OV else 0
_dn_used = [time.monotonic()]
_rr2_used = [time.monotonic()]
# ---- a second dense model (optional): Cortex's dense leg since 2026-12-26 (microsoft/harrier-oss-v1-0.6b, 1,024
# dimensions as bge-m3's; bge-m3 stays for the sparse leg). PyTorch only: no OpenVINO export of it yet.
DENSE_PATH = os.getenv("DENSE_MODEL_PATH", "/models/harrier-oss-v1-0.6b")
DENSE_NAME = os.getenv("DENSE_MODEL_NAME") or os.path.basename(DENSE_PATH.rstrip("/"))
# under OpenVINO: its export (ov_export.py embed), in DENSE_OV_PATH - default the checkpoint's folder name + "-ov"
DENSE_OV = os.getenv("DENSE_OV_PATH") or DENSE_PATH.rstrip("/") + "-ov"
DENSE_OV_PRECISION = os.getenv("DENSE_OV_PRECISION", "").strip().lower()       # "" (found by the check), f32, f16
DENSE_OV_TOLERANCE = float(os.getenv("DENSE_OV_TOLERANCE") or 0.001)           # 1 - cosine against PyTorch float32
DENSE_ENABLED = EMBED_ENABLED and os.getenv("DENSE_ENABLED", "false").lower() in ("1", "true", "yes")
if DENSE_ENABLED and OV and not os.path.exists(os.path.join(DENSE_OV, "model.xml")):
    print(f"[emb-srv] DENSE_ENABLED, but {DENSE_OV}/model.xml is missing (ov_export.py embed): the second dense model "
          "is NOT loaded", flush=True)
    DENSE_ENABLED = False
# the model card's own instruction for a search question (its web_search_query prompt); a passage gets none
DENSE_QUERY_PREFIX = os.getenv("DENSE_QUERY_PREFIX") or "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
DENSE_TOKEN_BUDGET = int(os.getenv("DENSE_TOKEN_BUDGET", "12000"))
# A device that refuses one allocation above a size (an Intel Arc: 1 GiB) is bound by a group's attention, count x
# longest^2 x heads x bytes a number, not by its padded tokens: the Arc's refusals were exactly 24 heads x 2 bytes x
# count x longest^2 (2,894,916,288 bytes for one text of 7,766 tokens; register #936). DENSE_SQUARE_BUDGET bounds count x
# longest^2 of a group (0: no such bound; 22,000,000 keeps 16-bit under 1 GiB) - a text above it alone is still tried.
DENSE_SQUARE_BUDGET = int(os.getenv("DENSE_SQUARE_BUDGET") or 0)
# A text the card refuses alone, run on the processor by a second copy of the model: OFF unless asked for. That copy
# and its 32-bit attention take memory the machine may not have - 5.4 GB more for a text of 7,766 tokens on the laptop,
# which starved everything else in its 11 GB (2026-12-29). Off: the request fails and says the text's length.
DENSE_CPU_FALLBACK = os.getenv("DENSE_CPU_FALLBACK", "false").strip().lower() in ("1", "true", "yes")
# another model's own way (nvidia/Nemotron-3-Embed-1B-BF16, 2026-12-27: "query: " / "passage: ", the mean of the text's
# tokens, bfloat16 as its weights are stored); unset, everything is harrier's
DENSE_PASSAGE_PREFIX = os.getenv("DENSE_PASSAGE_PREFIX", "")
DENSE_POOL = "mean" if os.getenv("DENSE_POOL", "last").strip().lower() == "mean" else "last"
DENSE_DTYPE = os.getenv("DENSE_DTYPE", "").strip()
# where it runs: with the rerankers, not with bge-m3 (2026-12-28: Cortex's search needs this one on the card and bge-m3
# no longer; until then EMBED_DEVICE and /admin/models' `embedder` moved both)
DN_DEVICE = os.getenv("DENSE_DEVICE", "").strip() or DEVICE
# ---- a second reranker (optional): asked for by its name in /v1/rerank's `model`; the first answers everything else
RR2_PATH = os.getenv("RERANK2_MODEL_PATH", "/models/Nemotron-3.5-Rerank-1B-BF16")
RR2_NAME = os.getenv("RERANK2_MODEL_NAME") or os.path.basename(RR2_PATH.rstrip("/"))
RR2_OV = os.getenv("RERANK2_OV_PATH") or RR2_PATH.rstrip("/") + "-ov"             # ov_export.py rerank
RR2_OV_PRECISION = os.getenv("RERANK2_OV_PRECISION", "").strip().lower()
RR2_OV_TOLERANCE = float(os.getenv("RERANK2_OV_TOLERANCE") or 0.02)              # raw score against PyTorch float32:
# bfloat16 on the NVIDIA card moves a score by ~0.005 (RERANK2_DTYPE below); an overflow is far beyond this
RR2_ENABLED = os.getenv("RERANK2_ENABLED", "false").lower() in ("1", "true", "yes")
if RR2_ENABLED and OV and not os.path.exists(os.path.join(RR2_OV, "model.xml")):
    print(f"[emb-srv] RERANK2_ENABLED, but {RR2_OV}/model.xml is missing (ov_export.py rerank): the second reranker "
          "is NOT loaded", flush=True)
    RR2_ENABLED = False
RR2_TOKEN_BUDGET = int(os.getenv("RERANK2_TOKEN_BUDGET") or RR_TOKEN_BUDGET)
# its precision on the GPU: the checkpoint's own is bfloat16, whose 8 significant bits move a score by ~0.005 against
# float32 - in a model whose scores of a question's passages lie within ~0.6 of each other, enough to change which 8
# of 40 come first (the same 8 as float32 in 195 of 414 questions) - but not how many questions get every passage
# they need (320 against float32's 321), so bfloat16 stays. NOT float16: 195 of 15,041 pairs of Cortex's domains came
# out infinite (overflow), though it agrees with float32 elsewhere; float32 itself is 3.7x slower and 7-9 GB.
# Measured 2026-12-27, the ArcadeDB lab
RR2_DTYPE = (os.getenv("RERANK2_DTYPE") or "bfloat16").strip()
RR2_TEXT_ONLY = os.getenv("RERANK2_TEXT_ONLY", "true").strip().lower() not in ("0", "false", "no", "off")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "").strip()          # the /admin routes', here and at RERANK2_URL
# RERANK2_URL: the second reranker's scores computed by the service there (vllm_rerank/server.py: vLLM, faster than the
# PyTorch here - cortex register #963) instead of in this process; everything else about it stays here. Empty: here
RR2_URL = "" if OV else os.getenv("RERANK2_URL", "").strip().rstrip("/")
RR_IDLE_UNLOAD = max(0, int(os.getenv("RERANK_IDLE_UNLOAD_SECONDS") or 0)) if RR2_ENABLED else 0
_rr_used = [time.monotonic()]         # when the first reranker last scored (RERANK_IDLE_UNLOAD_SECONDS)
RR2_CAL_PATH = os.getenv("RERANK2_CALIBRATION") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration", RR2_NAME + ".json")
_RR_POOL = ThreadPoolExecutor(1, thread_name_prefix="rerank")
_EM_POOL = ThreadPoolExecutor(EMBED_CONCURRENCY, thread_name_prefix="embed")
# the second dense model has its own worker: a domain being filled with its vectors (Cortex kbase/legs.py) must not
# hold up the searches' requests to bge-m3 when EMBED_CONCURRENCY is 1; each model still runs one request at a time
_DN_POOL = ThreadPoolExecutor(1, thread_name_prefix="dense")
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
_DN_START = "cpu" if _START_RELEASED else DN_DEVICE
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


def _rr2_dtype(device: str):
    return torch.float32 if device == "cpu" and DEVICE == "cpu" else getattr(torch, RR2_DTYPE)


class _Rr2Remote:
    """The second reranker in its own service (RERANK2_URL), where a model of this process is expected: `to` moves its
    weights between the card and host memory (the lease, the Ranker setting), `scores` asks for a batch's."""

    def __init__(self):
        self.on_host = None                    # where the weights are; None: not known, asked for on the next move

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        req = urllib.request.Request(RR2_URL + path, json.dumps(body).encode(), method="POST", headers={
            "Content-Type": "application/json", **({"Authorization": f"Bearer {ADMIN_TOKEN}"} if ADMIN_TOKEN else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except OSError as e:                   # refused, timed out, or an HTTP error: said with the service's name
            raise RuntimeError(f"the reranker's service at {RR2_URL} did not answer {path}: {e}") from e

    def to(self, device: str):
        host = device == "cpu"
        if host != self.on_host:
            try:
                out = self._post("/admin/release" if host else "/admin/load", {}, 60)
                self.on_host = host
                print(f"[emb-srv] {RR2_NAME} at {RR2_URL}: weights {'in host memory' if host else 'on the card'}"
                      f"{', %s MiB given back' % out['freed_mib'] if 'freed_mib' in out else ''}", flush=True)
            except RuntimeError as e:          # the other models still move; its own next request says it is down
                print(f"[emb-srv] {e}", flush=True)
        return self

    def scores(self, ids: List[List[int]]) -> List[float]:
        out = self._post("/score", {"ids": ids}, 120)["scores"]
        self.on_host = False                   # a request brings its weights back
        if len(out) != len(ids):
            raise RuntimeError(f"the reranker's service gave {len(out)} scores for {len(ids)} passages")
        return out

    def state(self) -> dict:
        try:
            with urllib.request.urlopen(RR2_URL + "/health", timeout=3) as r:
                return json.load(r)
        except OSError as e:
            return {"status": "down", "error": str(e)}


def _rr2_build(device: str):
    """The second reranker and its tokenizer read from disk onto `device`, in bfloat16 as its weights are stored (also
    in host memory while the GPU is lent out, so it goes back to the card as it was). Its model code is the folder's own
    (trust_remote_code: the checkpoint's classification head); the tokenizer alone, not the card's processor, which
    also wants an image library for the pictures this service never scores."""
    global _rr2_tok
    if OV:                             # its export and the tokenizer saved beside it; proven on its check.json
        if _rr2_tok is None:
            _rr2_tok = AutoTokenizer.from_pretrained(RR2_OV)
        return ov_backend.checked(RR2_OV, ov_backend.device_of(device), "logits", RR2_OV_PRECISION, RR2_OV_TOLERANCE)
    if _rr2_tok is None:
        _rr2_tok = AutoTokenizer.from_pretrained(RR2_PATH)
    if RR2_URL:
        return _Rr2Remote().to(device)
    m = AutoModelForSequenceClassification.from_pretrained(RR2_PATH, trust_remote_code=True, dtype=_rr2_dtype(device))
    if RR2_TEXT_ONLY:
        # the picture encoder and its projector, which a text pair never runs: ~790 MiB of the card, no score changed
        # (measured on 120 questions of Cortex's domains, 2026-12-27)
        for part in ("vision_tower", "multi_modal_projector"):
            if getattr(getattr(m, "model", None), part, None) is not None:
                setattr(m.model, part, None)
    m = m.to(device).eval()
    _trim()
    return m


def _rr2_calibration():
    """(xs, ys) of RERANK2_CALIBRATION, or None: no file, raw scores answered."""
    if not (RR2_ENABLED and os.path.isfile(RR2_CAL_PATH)):
        return None
    d = json.load(open(RR2_CAL_PATH, encoding="utf-8"))
    xs, ys = [float(v) for v in d["x"]], [float(v) for v in d["y"]]
    if len(xs) < 2 or len(xs) != len(ys) or any(a >= b for a, b in zip(xs, xs[1:])) or any(a >= b for a, b in zip(ys, ys[1:])):
        raise ValueError(f"{RR2_CAL_PATH}: x and y must both rise, the same number of each")
    return xs, ys


_RR2_CAL = _rr2_calibration()


def _calibrated(score: float) -> float:
    """The second reranker's raw score on the first's scale (RERANK2_CALIBRATION): straight lines between the points,
    the first and the last line carried on beyond the ends. Two different scores never become the same one, so the
    order is kept (a caller sorts by this number)."""
    if _RR2_CAL is None:
        return score
    xs, ys = _RR2_CAL
    k = min(max(bisect.bisect_right(xs, score), 1), len(xs) - 1)
    return ys[k - 1] + (ys[k] - ys[k - 1]) * (score - xs[k - 1]) / (xs[k] - xs[k - 1])


_t = time.time()
_rr_tok = None                        # loaded with the reranker (_rr_tokenizer)
# unloaded (Ranker = Fusion): not loaded at all - read from disk when it is turned on or asked for (_rr_set, _rr_score)
_rr_model = None if (_RR["state"] == "unloaded" or RR_IDLE_UNLOAD or not BGE_ENABLED) else _rr_build(_RR_START)
print(f"[emb-srv] reranker {'ready' if _rr_model is not None else 'not loaded (' + ('read when asked for' if RR_IDLE_UNLOAD and _RR['state'] != 'unloaded' else 'unloaded') + ')'} in {time.time()-_t:.1f}s "
      f"(max_len={RR_MAXLEN} max_batch={RR_MAXBATCH} window={RR_WINDOW*1000:.0f}ms)", flush=True)
_rr2_tok = _rr2_model = None          # the second reranker: loaded and dropped with the first (_rr_set)
# RERANK2_IDLE_UNLOAD_SECONDS: compiled by the first request that asks for it, never ahead of one (_rr_score) - at
# start or when Cortex's Ranker turns the rerankers on it took ~2.5 GB of the laptop's shared memory beside the chat
# model before any question (measured there, 2026-12-29)
if RR2_ENABLED and _RR["state"] != "unloaded" and not RR2_IDLE_UNLOAD:
    _t = time.time()
    _rr2_model = _rr2_build(_RR_START)
    print(f"[emb-srv] second reranker {RR2_NAME} ready in {time.time()-_t:.1f}s on {_RR_START} "
          f"({'scores on the first reranker scale: ' + RR2_CAL_PATH if _RR2_CAL else 'raw scores: no calibration file'})", flush=True)

_em_tok = _em_model = _sparse_linear = None
if EMBED_ENABLED and BGE_ENABLED:
    _t = time.time()
    _em_tok = AutoTokenizer.from_pretrained(EM_PATH)
if EMBED_ENABLED and BGE_ENABLED and OV:
    # the same sparse head as PyTorch's (sparse_linear.pt), applied on the CPU to OpenVINO's hidden states
    if not EM_IDLE_UNLOAD:
        _em_model = ov_backend.Model(EM_ONNX, ov_backend.device_of(_EM_START), "hidden")
    sd = torch.load(os.path.join(EM_PATH, "sparse_linear.pt"), map_location="cpu")
    _SP_W, _SP_B = sd["weight"].float().numpy(), sd["bias"].float().numpy()          # [1, H], [1]
    _sparse_linear = True
    print(f"[emb-srv] bge-m3 (dense+sparse) " + (f"compiled when asked for, dropped after {EM_IDLE_UNLOAD} s unused"
          if EM_IDLE_UNLOAD else f"ready in {time.time()-_t:.1f}s on {_EM_START}") + " (openvino)", flush=True)
elif EMBED_ENABLED and BGE_ENABLED:
    _em_model = AutoModel.from_pretrained(EM_PATH, dtype=_EM_DTYPE).to(_EM_START).eval()
    # learned-sparse head: Linear(hidden, 1); weights in sparse_linear.pt
    sd = torch.load(os.path.join(EM_PATH, "sparse_linear.pt"), map_location=_EM_START)
    _sparse_linear = torch.nn.Linear(_em_model.config.hidden_size, 1)
    _sparse_linear.load_state_dict(sd)
    _sparse_linear = _sparse_linear.to(_EM_START).to(_EM_DTYPE).eval()
    del sd
    _trim()                            # the host copy the weights were read into, now that they are on the GPU
    print(f"[emb-srv] bge-m3 (dense+sparse) ready in {time.time()-_t:.1f}s on {_EM_START}", flush=True)


def _dn_dtype(device: str):
    """The second dense model's precision on `device`: DENSE_DTYPE on a GPU when set, else the embedder's."""
    return getattr(torch, DENSE_DTYPE) if DENSE_DTYPE and device != "cpu" else _dtype(device)


_dn_tok = _dn_model = None
if DENSE_ENABLED and OV:
    _t = time.time()
    _dn_tok = AutoTokenizer.from_pretrained(DENSE_OV, padding_side="left")
    _dn_model = ov_backend.checked(DENSE_OV, ov_backend.device_of(_DN_START), "pooled", DENSE_OV_PRECISION, DENSE_OV_TOLERANCE)
    print(f"[emb-srv] {DENSE_NAME} (dense, mean pooling) ready in {time.time()-_t:.1f}s on {_dn_model.device} (openvino)", flush=True)
elif DENSE_ENABLED:
    _t = time.time()
    _dn_tok = AutoTokenizer.from_pretrained(DENSE_PATH, padding_side="left")
    _dn_model = AutoModel.from_pretrained(DENSE_PATH, dtype=_dn_dtype(DN_DEVICE)).to(_DN_START).eval()
    _trim()
    print(f"[emb-srv] {DENSE_NAME} (dense, {DENSE_POOL} pooling, {str(_dn_dtype(DN_DEVICE)).split('.')[-1]}) ready in "
          f"{time.time()-_t:.1f}s on {_DN_START}", flush=True)


# ==== GPU memory given back when idle =====================================
_GPU = {"release_when_idle": os.getenv("GPU_RELEASE_IDLE", "true").strip().lower() not in ("0", "false", "no", "off"),
        "idle_seconds": max(10, int(os.getenv("GPU_RELEASE_IDLE_SECONDS", "120")))}
_gpu_lock = threading.Lock()          # held while the work in flight is counted, and while memory is given back
_gpu_busy = [0]
_cpu_busy = [0]                       # bge-m3's requests in flight while it runs on the CPU (_em_work): not the card's work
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
            if _rr2_model is not None and (host or not RR2_IDLE_UNLOAD):     # dropped when idle: the next request compiles it
                _rr2_model.unload() if host else _rr2_model.load()
        if _em_model is not None and EM_DEVICE != "cpu":
            _em_model.unload() if host else _em_model.load()
        if _dn_model is not None and _dn_model.device != "CPU" and (host or not DN_IDLE_UNLOAD):
            _dn_model.unload() if host else _dn_model.load()
        _trim()
        return
    with _rr_lock:
        if _rr_model is not None:                      # unloaded: there is no reranker to move
            _rr_model.to("cpu" if host else DEVICE)
        if _rr2_model is not None:
            _rr2_model.to("cpu" if host else DEVICE)
    if _em_model is not None and EM_DEVICE != "cpu":
        em_dev = "cpu" if host else EM_DEVICE
        _em_model.to(em_dev)
        _sparse_linear.to(em_dev)
    if _dn_model is not None and DN_DEVICE != "cpu":
        _dn_model.to("cpu" if host else DN_DEVICE)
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


def _em_work(fn):
    """bge-m3's work: the card's (_gpu_work) while it runs there. On the CPU it is counted apart: it neither brings the
    other models back from a lease, nor keeps the card from being lent or its free memory from being given back - an
    ingestion's batch takes long there."""
    on_card = _gpu_work(fn)
    def run(*args, **kwargs):
        with _gpu_lock:                                  # the device is read, and the work counted, in one step (_em_set)
            on_cpu = EM_DEVICE == "cpu"
            if on_cpu:
                _cpu_busy[0] += 1
        if not on_cpu:
            return on_card(*args, **kwargs)
        try:
            return fn(*args, **kwargs)
        finally:
            with _gpu_lock:
                _cpu_busy[0] -= 1
    return run


def _accelerators() -> list:
    """The GPU modules the models run on: torch.cuda (NVIDIA) and/or torch.xpu (Intel Arc: Dockerfile.xpu) - the
    reranker's DEVICE and, when /embed is on, EM_DEVICE and DN_DEVICE. Both have the same memory calls (memory_reserved,
    memory_allocated, empty_cache). On the CPU, none."""
    if OV:                                             # its memory is OpenVINO's, never PyTorch's (no torch.xpu call)
        return []
    used = {DEVICE} | ({EM_DEVICE} if EMBED_ENABLED else set()) | ({DN_DEVICE} if DENSE_ENABLED else set())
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
                # bge-m3 answering on the CPU: its request would be lost with the process - the models are moved instead
                restart = _initialized() and not _restarting[0] and not _cpu_busy[0]
                if restart:
                    if RR2_URL and _rr2_model is not None:       # its weights are another process's, which stays
                        _rr2_model.to("cpu")
                    os.environ.update(EMB_LEASE_UNTIL=str(until), EMB_LEASE_REASON=str(reason)[:100], EMB_LEASE_BY=str(by)[:60],
                                      EMBED_DEVICE=EM_DEVICE)              # where it was put since the start (_em_set)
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
    global _rr_model, _rr_tok, _rr2_model, _rr2_tok
    with _rr_lock:
        if state != _RR["state"]:
            _t = time.time()
            before = _reserved()
            if state == "loaded":
                if not RR_IDLE_UNLOAD and BGE_ENABLED:  # else read when a request asks for it (_rr_score)
                    _rr_model = _rr_build("cpu" if _lease["state"] == "released" else DEVICE)
                if RR2_ENABLED and not RR2_IDLE_UNLOAD:     # else compiled when a request asks for it (_rr_score)
                    _rr2_model = _rr2_build("cpu" if _lease["state"] == "released" else DEVICE)
            else:
                _rr_model = None
                _rr_tok = None
                if RR2_URL and _rr2_model is not None:
                    _rr2_model.to("cpu")
                _rr2_model = _rr2_tok = None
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
    to 60 s for the work in flight, and no request starts meanwhile (_gpu_lock). bge-m3 alone: the second dense model
    stays on its own device (DN_DEVICE)."""
    global EM_DEVICE, _EM_DTYPE
    target = _gpu() if where == "gpu" else "cpu"
    if _em_model is None and EM_IDLE_UNLOAD and EMBED_ENABLED and BGE_ENABLED:     # not compiled now: the next request compiles it there
        with _gpu_lock:
            EM_DEVICE = target
        return _models_state()
    if _em_model is None or target == EM_DEVICE:
        return _models_state()
    deadline = time.monotonic() + 60
    while True:
        with _gpu_lock:
            free = not _gpu_busy[0] and not _cpu_busy[0]
            if free and OV:
                _t = time.time()
                _em_model.move(ov_backend.device_of(target))
                was, EM_DEVICE = EM_DEVICE, target
                print(f"[emb-srv] embedder moved {was} -> {target} in {time.time() - _t:.1f}s (openvino)", flush=True)
                return _models_state()
            if free:
                _t = time.time()
                dtype = _dtype(target)
                at = "cpu" if _lease["state"] == "released" else target      # lent out: the lease's end takes it there
                _em_model.to(at, dtype=dtype)
                _sparse_linear.to(at, dtype=dtype)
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
    return {"reranker": {"state": _RR["state"], "device": DEVICE}, "embedder": {"device": EM_DEVICE, "enabled": EMBED_ENABLED and BGE_ENABLED},
            "dense_model": DENSE_NAME if DENSE_ENABLED else None, "dense_device": DN_DEVICE if DENSE_ENABLED else None,
            "reranker2": RR2_NAME if RR2_ENABLED else None,
            "accelerator": _gpu(), "backend": "openvino" if OV else "torch", "backends": _BACKENDS,
            "restarting": _restarting[0], "gpu_mib": round(_reserved() / 2**20)}


def _ov_state() -> dict:
    """Under OpenVINO: where each Nemotron model really runs and what its check found (ov_backend.checked)."""
    if not OV:
        return {}
    def of(m):
        return None if m is None else {"device": m.device, "precision": m.precision or "default", "check": m.checked,
                                       "loaded": m.compiled is not None}
    return {"openvino": {"dense": of(_dn_model), "rerank2": of(_rr2_model),
                         "embed_loaded": _em_model is not None, "embed_idle_unload_seconds": EM_IDLE_UNLOAD,
                         "dense_idle_unload_seconds": DN_IDLE_UNLOAD, "rerank2_idle_unload_seconds": RR2_IDLE_UNLOAD}}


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
            if RR_IDLE_UNLOAD and _rr_model is not None and time.monotonic() - _rr_used[0] >= RR_IDLE_UNLOAD:
                await asyncio.get_running_loop().run_in_executor(None, _rr_idle_drop)
            if EM_IDLE_UNLOAD and _em_model is not None and time.monotonic() - _em_used[0] >= EM_IDLE_UNLOAD:
                await asyncio.get_running_loop().run_in_executor(None, _em_idle_drop)
            if DN_IDLE_UNLOAD and _dn_model is not None and time.monotonic() - _dn_used[0] >= DN_IDLE_UNLOAD:
                await asyncio.get_running_loop().run_in_executor(None, _dn_idle_drop)
            if _dn_cpu_model is not None and time.monotonic() - _dn_cpu_used[0] >= DN_CPU_IDLE:
                await asyncio.get_running_loop().run_in_executor(None, _dn_cpu_drop)
            if RR2_IDLE_UNLOAD and _rr2_model is not None and time.monotonic() - _rr2_used[0] >= RR2_IDLE_UNLOAD:
                await asyncio.get_running_loop().run_in_executor(None, _rr2_idle_drop)
            if (_GPU["release_when_idle"] and not _gpu_released[0] and not _gpu_busy[0]
                    and time.monotonic() - _gpu_last[0] >= _GPU["idle_seconds"]):
                await asyncio.get_running_loop().run_in_executor(None, _gpu_release)
        except Exception as e:  # noqa: BLE001 - the watcher never dies
            print(f"[emb-srv] gpu memory: release failed: {type(e).__name__}: {e}", flush=True)


def _em_idle_drop() -> None:
    """bge-m3 dropped after EMBED_IDLE_UNLOAD_SECONDS without a request to it (OpenVINO); the next one compiles it
    again from the cache. Never while a request is in flight."""
    global _em_model
    with _gpu_lock:
        if _em_model is None or _gpu_busy[0] or _cpu_busy[0] or time.monotonic() - _em_used[0] < EM_IDLE_UNLOAD:
            return
        _em_model.unload()
        _em_model = None
    _trim()
    print(f"[emb-srv] bge-m3 dropped after {EM_IDLE_UNLOAD} s without a request", flush=True)


def _em_ready() -> None:
    """bge-m3 compiled when it is not (EMBED_IDLE_UNLOAD_SECONDS); called inside a counted request, so it is not
    dropped under it."""
    global _em_model
    _em_used[0] = time.monotonic()
    if _em_model is not None:
        return
    with _em_lock:
        if _em_model is None:
            _t = time.time()
            _em_model = ov_backend.Model(EM_ONNX, ov_backend.device_of(EM_DEVICE), "hidden")
            print(f"[emb-srv] bge-m3 compiled for a request ({time.time() - _t:.1f}s)", flush=True)


def _dn_idle_drop() -> None:
    """The second dense model dropped after DENSE_IDLE_UNLOAD_SECONDS without a request to it (OpenVINO): the model stays
    known and proven, its compiled form goes; the next request compiles it again from the cache (ov_backend.Model.run).
    Never while a request is in flight."""
    with _gpu_lock:
        if (_dn_model is None or _dn_model.compiled is None or _gpu_busy[0] or _lease["state"] == "released"
                or time.monotonic() - _dn_used[0] < DN_IDLE_UNLOAD):
            return
        _dn_model.unload()
    _trim()
    print(f"[emb-srv] {DENSE_NAME} dropped after {DN_IDLE_UNLOAD} s without a request", flush=True)


def _rr2_idle_drop() -> None:
    """The second reranker dropped after RERANK2_IDLE_UNLOAD_SECONDS without a request to it (OpenVINO), as the second
    dense model is."""
    with _rr_lock:
        if _rr2_model is None or _rr2_model.compiled is None or time.monotonic() - _rr2_used[0] < RR2_IDLE_UNLOAD:
            return
        _rr2_model.unload()
    _trim()
    print(f"[emb-srv] {RR2_NAME} dropped after {RR2_IDLE_UNLOAD} s without a request", flush=True)


def _rr_idle_drop() -> None:
    """The first reranker dropped after RERANK_IDLE_UNLOAD_SECONDS without a request to it; the next one reads it back."""
    global _rr_model, _rr_tok
    with _rr_lock:
        if _rr_model is None or time.monotonic() - _rr_used[0] < RR_IDLE_UNLOAD:
            return
        before = _reserved()
        _rr_model = None
        _rr_tok = None
        gc.collect()
        for a in _accelerators():
            a.empty_cache()
        _trim()
        print(f"[emb-srv] first reranker dropped after {RR_IDLE_UNLOAD} s without a request "
              f"({(before - _reserved()) / 2**20:.0f} MiB of the card given back)", flush=True)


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


def _groups(lengths: List[int], budget: int, square: int = 0) -> List[List[int]]:
    """The indices in groups of similar length whose padded size (count x longest) stays within `budget` - a text longer
    than the budget alone in its group. square: count x longest^2 stays within it too (DENSE_SQUARE_BUDGET)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    out: List[List[int]] = []
    group: List[int] = []
    for i in order:
        n = len(group) + 1                                        # sorted: this one is the group's longest
        if group and (n * lengths[i] > budget or (square and n * lengths[i] * lengths[i] > square)):
            out.append(group)
            group = []
        group.append(i)
    if group:
        out.append(group)
    return out


# ==== reranker: dynamic micro-batching =====================================
@_gpu_work
@torch.inference_mode()
def _rr_score(pairs: List[List[str]], second: bool = False) -> List[float]:
    """Each pair's score by the first reranker, or by the second (`second`): its raw scores - the caller calibrates."""
    global _rr_model, _rr2_model
    with _rr_lock:
        if _RR["state"] == "unloaded":               # asked for while unloaded: read from disk onto its device (and
            _t = time.time()                         # said, so a use that still calls it under Fusion shows in the log)
            if not RR_IDLE_UNLOAD and BGE_ENABLED:
                _rr_model = _rr_build(DEVICE)
            if RR2_ENABLED and not RR2_IDLE_UNLOAD:
                _rr2_model = _rr2_build(DEVICE)
            _RR["state"] = "loaded"
            print(f"[emb-srv] reranker loaded back by a request ({time.time() - _t:.1f}s)", flush=True)
        if not second and _rr_model is None:         # RERANK_IDLE_UNLOAD_SECONDS: the first reranker, read when asked for
            _t = time.time()
            _rr_model = _rr_build(DEVICE)
            print(f"[emb-srv] first reranker read from disk for a request ({time.time() - _t:.1f}s)", flush=True)
        if second and _rr2_model is None:            # RERANK2_IDLE_UNLOAD_SECONDS: the second one, when asked for
            _t = time.time()
            _rr2_model = _rr2_build(DEVICE)
            print(f"[emb-srv] second reranker {RR2_NAME} read from disk for a request ({time.time() - _t:.1f}s)", flush=True)
        if not second:
            _rr_used[0] = time.monotonic()
        else:
            _rr2_used[0] = time.monotonic()
        _RR_RAN[0] = True
        if second:
            # a pair as the checkpoint's own template writes it ("query: ..", then "passage: .."), without start or
            # end token, as that template says: the card's two example scores are reproduced this way (-3.5283 and
            # -3.7472 against the card's -3.5257 and -3.7509, the ArcadeDB lab, 2026-12-27)
            texts = [_rr2_tok.apply_chat_template([{"role": "query", "content": [{"type": "text", "text": q}]},
                                                   {"role": "document", "content": [{"type": "text", "text": d}]}],
                                                  tokenize=False, add_generation_prompt=False) for q, d in pairs]
            ids = _rr2_tok(texts, add_special_tokens=False, truncation=True, max_length=RR_MAXLEN)["input_ids"]
            if RR2_URL:
                return _rr2_model.scores(ids)
            scores2: List[float] = [0.0] * len(pairs)
            for g in _groups([len(x) for x in ids], RR2_TOKEN_BUDGET):
                if OV:
                    inp = _rr2_tok.pad({"input_ids": [ids[i] for i in g]}, return_tensors="np")
                    for i, sc in zip(g, _rr2_model.run(inp["input_ids"], inp["attention_mask"]).reshape(-1).astype(float).tolist()):
                        scores2[i] = sc
                    continue
                inp = _rr2_tok.pad({"input_ids": [ids[i] for i in g]}, return_tensors="pt").to(DEVICE)
                for i, s in zip(g, _rr2_model(**inp).logits.view(-1).float().cpu().tolist()):
                    scores2[i] = s
            return scores2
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
    __slots__ = ("pairs", "future", "second")
    def __init__(self, query, docs, loop, second=False):
        self.pairs = [[query, d] for d in docs]
        self.second = second             # scored by the second reranker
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
        for second in (False, True):               # each reranker scores the requests that asked for it
            mine = [j for j in jobs if j.second == second]
            if not mine:
                continue
            flat: List[List[str]] = []; spans = []
            for j in mine:
                spans.append((j, len(flat), len(flat) + len(j.pairs))); flat.extend(j.pairs)
            try:
                # every pair at once: _rr_score sorts them all by length and runs them in groups within the token budget.
                # In slices of RERANK_MAX_BATCH, each sorted alone, short and long passages shared padded forwards: a search
                # over 13 domains (6,168 passages, 2.8 M tokens) took 29.7 s that way and 18.2 s sorted together, same
                # scores to half-precision noise (largest difference 0.012, the same first 40 in the same order; 2026-11-15)
                scores = await loop.run_in_executor(_RR_POOL, _rr_score, flat, second)
            except Exception as e:  # noqa: BLE001 - this batch's requests fail; the batcher carries on
                print(f"[emb-srv] rerank batch failed: {type(e).__name__}: {e}", flush=True)
                for j in mine:
                    if not j.future.done():
                        j.future.set_exception(e)
                continue
            for j, a, b in spans:
                if not j.future.done():
                    j.future.set_result(scores[a:b])


# ==== embeddings ===========================================================
@_em_work
@torch.inference_mode()
def _embed(texts: List[str], dense: bool, sparse: bool):
    """Dense vectors and/or sparse weights, in the texts' order: run in groups within EM_TOKEN_BUDGET, on the CPU
    EM_CPU_TOKEN_BUDGET (_groups)."""
    if EM_IDLE_UNLOAD:
        _em_ready()
    enc = _em_tok(texts, truncation=True, max_length=EM_MAXLEN)
    vectors = [None] * len(texts) if dense else None
    sparse_out = [None] * len(texts) if sparse else None
    for g in _groups([len(x) for x in enc["input_ids"]], EM_CPU_TOKEN_BUDGET if EM_DEVICE == "cpu" and not OV else EM_TOKEN_BUDGET):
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


def _dn_run_ov(ids: list, g: List[int]):
    """(indices, pooled rows) for the group `g`, in one run when the device takes it. An Intel Arc refuses a single
    allocation above ~1 GB, whatever memory is free, and the size asked grows with the texts' length (register #936):
    a group the device refuses is run again in halves, and a text it refuses alone is run by the same export compiled
    for the processor (_dn_cpu_model) - the same model in 32-bit, so its vector is the one a larger card would give.
    On the processor already, the refusal is the caller's."""
    inp = _dn_tok.pad({"input_ids": [ids[i] for i in g]}, return_tensors="np")
    width = inp["input_ids"].shape[1]
    # A text the square law says the card refuses (DENSE_SQUARE_BUDGET) is never sent to it: three refused runs with no
    # good one between them left the Arc's compiled model answering every later run with a shape error, until the
    # server was started again (the Intel laptop, 2026-12-30; register #936). The try below stays for a refusal the
    # law did not foresee.
    foreseen = _dn_model.device != "CPU" and len(g) == 1 and DENSE_SQUARE_BUDGET and width * width > DENSE_SQUARE_BUDGET
    try:
        if not foreseen:
            yield g, _dn_model.run(inp["input_ids"], inp["attention_mask"])
            return
        why = f"{width} x {width} tokens is above DENSE_SQUARE_BUDGET {DENSE_SQUARE_BUDGET}: not sent to it"
    except RuntimeError as e:                            # that refusal alone: any other error is the caller's
        if _dn_model.device == "CPU" or OV_TOO_LARGE not in str(e):
            raise
        why = " ".join(str(e).split())
        print(f"[emb-srv] {DENSE_NAME}: {_dn_model.device} refused {len(g)} text(s), longest {inp['input_ids'].shape[1]} "
              f"tokens ({why[:300]}): {'in halves' if len(g) > 1 else 'on the processor'}", flush=True)
    if len(g) > 1:
        half = len(g) // 2
        yield from _dn_run_ov(ids, g[:half])
        yield from _dn_run_ov(ids, g[half:])
        return
    if not DENSE_CPU_FALLBACK:
        raise RuntimeError(f"{DENSE_NAME}: a text of {inp['input_ids'].shape[1]} tokens is more than {_dn_model.device} takes in "
                           f"one piece ({why[:200]}); DENSE_CPU_FALLBACK=true runs such a text on the processor, at the cost "
                           f"of several GB of memory while it does")
    yield g, _dn_cpu_run(inp["input_ids"], inp["attention_mask"])


OV_TOO_LARGE = "Exceeded max size of memory object allocation"     # the Intel GPU plugin's words (ocl_engine.cpp)
_dn_cpu_model = None                                     # the dense export on the processor, for what the card refuses
_dn_cpu_lock = threading.Lock()
_dn_cpu_used = [time.monotonic()]
DN_CPU_IDLE = DN_IDLE_UNLOAD or 300                      # seconds without such a text before it is dropped


def _dn_cpu_run(ids, mask):
    global _dn_cpu_model
    with _dn_cpu_lock:
        if _dn_cpu_model is None:
            _t = time.time()
            _dn_cpu_model = ov_backend.checked(DENSE_OV, "CPU", "pooled", "", DENSE_OV_TOLERANCE)
            print(f"[emb-srv] {DENSE_NAME} on the processor too, for texts the card refuses ({time.time() - _t:.1f}s)", flush=True)
        _t = time.time()
        out = _dn_cpu_model.run(ids, mask)
        _dn_cpu_used[0] = time.monotonic()
        print(f"[emb-srv] {DENSE_NAME}: 1 text of {ids.shape[1]} tokens on the processor in {time.time() - _t:.1f}s", flush=True)
        return out


def _dn_cpu_drop() -> None:
    """The processor's copy dropped after DN_CPU_IDLE seconds without a text for it."""
    global _dn_cpu_model
    with _dn_cpu_lock:
        if _dn_cpu_model is None or time.monotonic() - _dn_cpu_used[0] < DN_CPU_IDLE:
            return
        _dn_cpu_model.unload()
        _dn_cpu_model = None
    _trim()
    print(f"[emb-srv] {DENSE_NAME}: the processor's copy dropped after {DN_CPU_IDLE} s without a text for it", flush=True)


@_gpu_work
@torch.inference_mode()
def _dense(texts: List[str], query: bool, gone: Optional[threading.Event] = None) -> List[List[float]]:
    """The second model's vectors, in the texts' order: the last token's state, L2-normalised (the padding is on the
    left, so that token is the last position of every row) - or the mean of the text's tokens (DENSE_POOL=mean); a
    question is given the model's instruction first, a passage DENSE_PASSAGE_PREFIX when one is set. In groups of
    similar length within DENSE_TOKEN_BUDGET padded tokens. gone: set when the caller has left (/embed): the work stops
    before its next run (Abandoned)."""
    _left(gone)
    _dn_used[0] = time.monotonic()
    prefix = DENSE_QUERY_PREFIX if query else DENSE_PASSAGE_PREFIX
    if prefix:
        texts = [prefix + x for x in texts]
    ids = _dn_tok(texts, truncation=True, max_length=EM_MAXLEN)["input_ids"]
    vectors = [None] * len(texts)
    for g in _groups([len(x) for x in ids], DENSE_TOKEN_BUDGET, DENSE_SQUARE_BUDGET if OV else 0):
        _left(gone)
        if OV:                                           # the export answers the mean of each text's tokens (ov_export.py)
            for part, pooled in _dn_run_ov(ids, g):
                pooled = pooled.astype(np.float32)
                for i, v in zip(part, (pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)).tolist()):
                    vectors[i] = v
                _left(gone)                              # between a refused group's parts: each can be a minute on the processor
            continue
        inp = _dn_tok.pad({"input_ids": [ids[i] for i in g]}, return_tensors="pt").to(DN_DEVICE)
        hidden = _dn_model(**inp).last_hidden_state
        if DENSE_POOL == "mean":                         # the mean of the text's own tokens, the padding left out
            mask = inp["attention_mask"][..., None].bool()
            last = hidden.float().masked_fill(~mask, 0.0).sum(dim=1) / mask.sum(dim=1)
        else:
            last = hidden[:, -1]
        for i, v in zip(g, torch.nn.functional.normalize(last.float(), p=2, dim=-1).cpu().tolist()):
            vectors[i] = v
    return vectors


class Abandoned(Exception):
    """The caller of this work has left: nothing is waiting for its answer."""


def _left(gone: Optional[threading.Event]) -> None:
    if gone is not None and gone.is_set():
        raise Abandoned()


def _embed_with(texts: List[str], dense: bool, sparse: bool, dense_model: Optional[str], query: bool,
                gone: Optional[threading.Event] = None):
    """/embed's work: bge-m3's dense and sparse, or - `dense_model` naming the second model - its dense vectors with
    bge-m3's sparse weights. gone: set when the caller has left - work still waiting its turn then never starts, and
    the second model's stops before its next run. A caller that timed out left its 64 texts running, 18 of them over a
    minute each on the processor, and the calls of its rerun waited their whole 600 s behind them (the Intel laptop,
    2026-12-30; Cortex register #936)."""
    _left(gone)
    if not dense_model or dense_model == "bge-m3":
        return _embed(texts, dense, sparse)
    vectors = _dense(texts, query, gone) if dense else None
    return vectors, (_embed(texts, False, True)[1] if sparse else None)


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
    dense_model: Optional[str] = None    # the second dense model's name (DENSE_MODEL_NAME); none or "bge-m3": bge-m3's
    query: bool = False                  # the texts are search questions: the second model gives them its instruction
    encoding: Literal["float", "base64"] = "float"    # how the dense vectors are answered: JSON lists, or raw float32


def _bge_off(request: Request, what: str) -> None:
    """BGE_ENABLED=false: the request refused, and who asked said in the log (the list of what still needs bge)."""
    if BGE_ENABLED:
        return
    who = request.client.host if request.client else "?"
    print(f"[emb-srv] BGE OFF: {what} asked for by {who} ({request.headers.get('user-agent', '?')})", flush=True)
    raise HTTPException(503, f"{what} is switched off here (BGE_ENABLED=false): name the model, "
                             f"{'model=' + RR2_NAME if 'reranker' in what else 'dense_model=' + DENSE_NAME}")


@app.post("/v1/rerank")
async def rerank(req: RerankRequest, request: Request):
    if req.model != RR2_NAME:
        _bge_off(request, "bge-reranker-v2-m3")
    if not req.documents:
        return {"model": req.model or "bge-reranker-v2-m3", "object": "list",
                "usage": {"prompt_tokens": 0, "total_tokens": 0}, "results": []}
    second = req.model == RR2_NAME
    if second and not RR2_ENABLED:
        raise HTTPException(503, f"{RR2_NAME} is not loaded (set RERANK2_ENABLED=true; under OpenVINO its export too: ov_export.py)")
    job = _Job(req.query, req.documents, asyncio.get_running_loop(), second)
    await _queue.put(job)
    scores = await job.future
    if second:
        # the second reranker's scores on the first's scale (_calibrated): what callers compare with their numbers
        ranked = sorted(enumerate(scores), key=lambda p: -p[1])
        if req.top_n:
            ranked = ranked[:req.top_n]
        return {"model": RR2_NAME, "object": "list", "usage": {"prompt_tokens": 0, "total_tokens": 0},
                "calibrated": _RR2_CAL is not None,
                "results": [{"index": i, "relevance_score": _calibrated(s), "raw_score": s} for i, s in ranked]}
    ranked = sorted(enumerate(scores), key=lambda p: -p[1])
    if req.top_n:
        ranked = ranked[:req.top_n]
    return {"model": req.model or "bge-reranker-v2-m3", "object": "list",
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
            "results": [{"index": i, "relevance_score": s} for i, s in ranked]}


async def _watch(request: Request, work: asyncio.Future, gone: threading.Event) -> None:
    """Sets `gone` when the caller disconnects while its work waits or runs; ends with the work."""
    while not work.done():
        if await request.is_disconnected():
            gone.set()
            print("[emb-srv] /embed: the caller left; its work stops before its next run", flush=True)
            return
        await asyncio.sleep(1.0)


@app.post("/embed")
async def embed(req: EmbedRequest, request: Request):
    if not EMBED_ENABLED:
        raise HTTPException(503, "embeddings disabled (set EMBED_ENABLED=true)")
    if not req.dense_model or req.dense_model == "bge-m3":
        _bge_off(request, "bge-m3")
    if not req.texts:
        return {"vectors": [], "sparse": []}
    if req.dense_model and req.dense_model != "bge-m3":
        if req.dense_model != DENSE_NAME:
            raise HTTPException(400, f"dense_model: bge-m3{' or ' + DENSE_NAME if DENSE_ENABLED else ''}")
        if not DENSE_ENABLED:
            raise HTTPException(503, f"{DENSE_NAME} is not loaded (set DENSE_ENABLED=true; under OpenVINO its export too: ov_export.py)")
    second = bool(req.dense_model) and req.dense_model != "bge-m3"
    gone = threading.Event()
    work = asyncio.get_running_loop().run_in_executor(_DN_POOL if second else _EM_POOL, _embed_with, req.texts,
                                                      req.dense, req.sparse, req.dense_model, req.query, gone)
    watch = asyncio.create_task(_watch(request, work, gone))
    try:
        vectors, sparse = await work
    except Abandoned:
        raise HTTPException(499, "the caller left before the answer")
    except asyncio.CancelledError:                       # a server that cancels the handler of a caller who left
        gone.set()
        raise
    finally:
        watch.cancel()
    # which model the dense vectors are of: a caller that asked for the second model checks it (a server from before
    # it ignores the field and answers with bge-m3's - Cortex kbase/legs.py)
    resp = {"dense_model": DENSE_NAME if second else "bge-m3"}
    if req.dense and req.encoding == "base64":
        m = np.asarray(vectors, dtype="<f4")
        resp["vectors_b64"], resp["dimensions"] = base64.b64encode(m.tobytes()).decode("ascii"), int(m.shape[1])
    elif req.dense:
        resp["vectors"] = vectors
    if req.sparse:
        resp["sparse"] = sparse
    return JSONResponse(resp)            # plain lists and numbers already: FastAPI's own walk over each number left out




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
    embedder: Optional[str] = None       # "gpu" | "cpu": bge-m3 alone (the second dense model: DENSE_DEVICE)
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
    return {"status": "ok", "device": DEVICE, "backend": "openvino" if OV else "torch", "rerank_model": RR_PATH if BGE_ENABLED else None, "rerank_state": _RR["state"],
            "rerank_max_batch": RR_MAXBATCH, "embed_enabled": EMBED_ENABLED, "bge_enabled": BGE_ENABLED,
            "embed_model": EM_PATH if EMBED_ENABLED and BGE_ENABLED else None, "dense_model": DENSE_NAME if DENSE_ENABLED else None,
            "rerank2_model": RR2_NAME if RR2_ENABLED else None, "rerank2_service": _Rr2Remote().state() if RR2_ENABLED and RR2_URL else None, "rerank2_calibrated": _RR2_CAL is not None,
            "rerank_on_card": _rr_model is not None, "rerank_idle_unload_seconds": RR_IDLE_UNLOAD,
            "embed_device": EM_DEVICE if EMBED_ENABLED and BGE_ENABLED else None, "dense_device": DN_DEVICE if DENSE_ENABLED else None,
            **_ov_state()}
