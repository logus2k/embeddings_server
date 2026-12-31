"""The second reranker's engine, on vLLM: token ids in, raw scores out. embeddings-server (app.py, RERANK2_URL) is its only
caller and keeps everything else - the queue, the checkpoint's template, the tokenizer, the score scale. A service of its
own because vLLM needs a newer torch and transformers than embeddings-server is measured with.

  POST /score          {"ids": [[int, ...], ...]} -> {"scores": [float, ...]}, in the same order
  POST /admin/release  the weights to host memory and the freed blocks back to the card (a movie rendering)
  POST /admin/load     the weights back on the card; a /score while released does it too
  GET  /health         200 once the model answers

Environment: MODEL_PATH; VLLM_ARGS (JSON over the defaults below, how a setting is changed without a build);
IDLE_SECONDS (120: free blocks given back to the card after so long without a request); ADMIN_TOKEN (the /admin routes'
bearer token, embeddings-server's own; empty = open)."""
import gc
import json
import math
import os
import threading
import time
from typing import List, Optional

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")      # one process: 10% faster, 350 MiB less (2026-12-31), and
# this process can give the free blocks back

import torch  # noqa: E402
from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402

MODEL = os.getenv("MODEL_PATH", "/models/Nemotron-3.5-Rerank-1B-BF16")
IDLE = max(10, int(os.getenv("IDLE_SECONDS") or 120))
TOKEN = os.getenv("ADMIN_TOKEN", "")
ARGS = {
    "model": MODEL, "runner": "pooling",
    "dtype": "bfloat16",                 # the checkpoint's own; float16 overflows on this model (app.py RR2_DTYPE)
    "pooler_config": {"seq_pooling_type": "MEAN", "use_activation": False},        # the raw score, as app.py answers it
    "limit_mm_per_prompt": {"image": 0}, "language_model_only": True,              # no picture encoder on the card
    # no precomputed graphs: made for up to 512 tokens a batch, ours are ~8,000 - the same speed without them, 200 MiB less
    # (12 questions of 30 passages: 1,321 ms and 3.6 GB at most like this; vLLM's defaults 1,466 ms and 4.0 GB, 2026-12-31)
    "compilation_config": {"cudagraph_mode": "NONE"},
    "max_model_len": 8192, "max_num_batched_tokens": 8192, "max_num_seqs": 256,
    "gpu_memory_utilization": 0.2, "kv_cache_memory_bytes": 64 << 20,              # a reranker keeps no answers going
    "enable_sleep_mode": True,           # /admin/release
    "disable_log_stats": True,
    **json.loads(os.getenv("VLLM_ARGS") or "{}"),
}

lock = threading.Lock()                  # one batch, or one move of the weights, at a time
state = {"asleep": False, "used": time.monotonic(), "trimmed": True}


def say(text: str) -> None:
    print(f"[rerank-vllm] {text}", flush=True)


def used_mib() -> int:
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / 2**20)                                           # the whole card's, every program


def trim() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def wake() -> None:
    if state["asleep"]:
        t = time.time()
        llm.wake_up()
        state["asleep"] = False
        say(f"weights back on the card in {time.time() - t:.1f}s")


def score(ids: List[List[int]]) -> List[float]:
    with lock:
        wake()
        try:
            out = llm.encode([{"prompt_token_ids": i} for i in ids], pooling_task="classify", use_tqdm=False)
        finally:
            state.update(used=time.monotonic(), trimmed=False)
    scores = [float(o.outputs.data.item()) for o in out]
    if len(scores) != len(ids) or not all(map(math.isfinite, scores)):
        raise RuntimeError(f"{len(ids)} passages, {len(scores)} scores, {sum(not math.isfinite(s) for s in scores)} not finite")
    return scores


def watch() -> None:
    while True:
        time.sleep(15)
        with lock:
            if not state["trimmed"] and time.monotonic() - state["used"] >= IDLE:
                before = torch.cuda.memory_reserved()
                trim()
                state["trimmed"] = True
                say(f"idle {IDLE} s: {(before - torch.cuda.memory_reserved()) / 2**20:.0f} MiB given back")


from vllm import LLM  # noqa: E402

_t = time.time()
llm = LLM(**ARGS)
score([[1, 2, 3, 4]])                    # the first batch compiles what is left to compile
trim()
say(f"{os.path.basename(MODEL)} ready in {time.time() - _t:.0f}s: " + json.dumps({k: v for k, v in ARGS.items() if k != "model"}))
threading.Thread(target=watch, daemon=True).start()

app = FastAPI()


class Batch(BaseModel):
    ids: List[List[int]]


def admin(authorization: Optional[str] = Header(default=None)) -> None:
    if TOKEN and authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, "invalid or missing bearer token")


@app.post("/score")
def post_score(b: Batch):
    return {"scores": score(b.ids) if b.ids else []}


@app.post("/admin/release", dependencies=[Depends(admin)])
def release():
    with lock:
        before = used_mib()
        if not state["asleep"]:
            t = time.time()
            llm.sleep(level=1)
            state["asleep"] = True
            trim()
            say(f"weights to host memory in {time.time() - t:.1f}s: {before - used_mib()} MiB of the card given back")
        return {"ok": True, "asleep": True, "freed_mib": before - used_mib()}


@app.post("/admin/load", dependencies=[Depends(admin)])
def load():
    with lock:
        wake()
    return {"ok": True, "asleep": False}


@app.get("/health")
def health():
    return {"status": "ok", "model": os.path.basename(MODEL), "asleep": state["asleep"],
            "reserved_mib": round(torch.cuda.memory_reserved() / 2**20)}
