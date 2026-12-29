"""How this machine runs the Nemotron exports (ov_export.py): for each device and precision, does the model answer as
PyTorch did (the export's check.json), and how long do a question, a batch of passages and a question's 40 pairs take.

    python ov_bench.py <embed export folder> <rerank export folder> [GPU:default GPU:f32 CPU:default ...]

Default: GPU:default GPU:f32 CPU:default. One line of JSON a model and try. Nothing is kept loaded between tries, so
the device's memory while a try runs is that model's alone (read it from outside: this script cannot see an Arc's).
PAUSE=<seconds> waits that long with each model loaded, to read the memory.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from transformers import AutoTokenizer

import ov_backend
from ov_export import CHECK_TEXTS

PAUSE = float(os.getenv("PAUSE") or 0)
BUDGET = int(os.getenv("TOKEN_BUDGET") or 2048)          # padded tokens a forward, as the laptop's RERANK_TOKEN_BUDGET
LONG = CHECK_TEXTS[1][1]                                 # ~300 tokens of Portuguese


def groups(lengths: list[int], budget: int) -> list[list[int]]:
    order, out, g = sorted(range(len(lengths)), key=lambda i: lengths[i]), [], []
    for i in order:
        if g and (len(g) + 1) * lengths[i] > budget:
            out.append(g)
            g = []
        g.append(i)
    return out + ([g] if g else [])


def run(model: ov_backend.Model, tok, rows: list[list[int]]) -> float:
    t = time.time()
    for g in groups([len(r) for r in rows], BUDGET):
        inp = tok.pad({"input_ids": [rows[i] for i in g]}, return_tensors="np")
        out = model.run(inp["input_ids"], inp["attention_mask"])
        if not np.isfinite(out).all():
            raise ValueError("an answer is not finite")
    return round(time.time() - t, 2)


def bench(kind: str, folder: str, device: str, precision: str) -> dict:
    res = {"model": os.path.basename(folder.rstrip("/")), "device": device, "precision": precision or "default"}
    try:
        t = time.time()
        m = ov_backend.Model(folder, device, "pooled" if kind == "embed" else "logits", precision)
        res["compile s"] = round(time.time() - t, 1)
        res["check"] = m.check()
        if kind == "embed":
            tok = AutoTokenizer.from_pretrained(folder, padding_side="left")
            question = tok(["query: " + CHECK_TEXTS[1][0]])["input_ids"]
            passages = tok(["passage: " + LONG[:900 + 40 * i] for i in range(16)])["input_ids"]
            res["question s"] = [run(m, tok, question) for _ in range(4)]
            res["16 passages s"] = [run(m, tok, passages) for _ in range(2)]
            res["passage tokens"] = sum(len(r) for r in passages)
        else:
            tok = AutoTokenizer.from_pretrained(folder)
            texts = [tok.apply_chat_template([{"role": "query", "content": [{"type": "text", "text": CHECK_TEXTS[1][0]}]},
                                              {"role": "document", "content": [{"type": "text", "text": LONG[:700 + 25 * i]}]}],
                                             tokenize=False, add_generation_prompt=False) for i in range(40)]
            pairs = tok(texts, add_special_tokens=False)["input_ids"]
            res["40 pairs s"] = [run(m, tok, pairs) for _ in range(2)]
            res["pair tokens"] = sum(len(r) for r in pairs)
        if PAUSE:
            print(f"loaded: {res['model']} on {device} {precision or 'default'} - {PAUSE:g} s to read the memory", flush=True)
            time.sleep(PAUSE)
        m.unload()
    except Exception as e:  # noqa: BLE001 - this try's line says why; the next try runs
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    return res


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    tries = [t.partition(":") for t in (sys.argv[3:] or ["GPU:default", "GPU:f32", "CPU:default"])]
    for kind, folder in (("embed", sys.argv[1]), ("rerank", sys.argv[2])):
        for device, _, precision in tries:
            print(json.dumps(bench(kind, folder, device, "" if precision in ("", "default") else precision)), flush=True)
