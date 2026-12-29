"""The models on OpenVINO (EMBED_BACKEND=openvino; Dockerfile.xpu): the Intel Arc path without PyTorch's xpu runtime.

Measured on the laptop's Arc 140V (2026-11-30, Cortex register #732), bge-m3 dense + sparse in a fresh process: one
question 14.8 ms (PyTorch xpu 19.1), 16 passages 0.56 s (0.37), host memory after use 200 MB (1,707 - Intel's runtime
under PyTorch keeps ~1.4 GB of host memory per model that ran), the same vectors (dense cosine >= 0.99996, the same
sparse tokens). The models are the full-precision ONNX exports (data/models/*-onnx: model.onnx + model.onnx.data),
compiled for the device - "GPU" (f16 there by OpenVINO's default) or "CPU" - with the compiled blob kept in CACHE_DIR
so only the first start pays the compile (12 s on the Arc).

A model here is what app.py's PyTorch models are to it: run(ids, mask) -> its output as numpy; unload() drops it (its
memory, host and card, back - the process keeps no runtime share of it); load() compiles it again (from the cache).
"""
from __future__ import annotations

import gc
import json
import os
import threading
import time

import numpy as np
import openvino as ov

CACHE_DIR = os.getenv("OV_CACHE_DIR", "/ov_cache")
_core: ov.Core | None = None
_core_lock = threading.Lock()


def core() -> ov.Core:
    global _core
    with _core_lock:
        if _core is None:
            _core = ov.Core()
            os.makedirs(CACHE_DIR, exist_ok=True)
            _core.set_property({"CACHE_DIR": CACHE_DIR})
        return _core


def device_of(torch_device: str) -> str:
    """app.py's device names ("xpu", "cuda", "cpu") as OpenVINO's ("GPU", "CPU")."""
    return "CPU" if torch_device == "cpu" else "GPU"


class Model:
    """`folder` holds model.xml (ov_export.py) or model.onnx. `precision` ("f32", "f16"; none = the device's own
    default, f16 on a GPU) is what the device computes in: the Nemotron models overflow in 16-bit (app.py RERANK2_DTYPE)."""

    def __init__(self, folder: str, device: str, output: str, precision: str = ""):
        xml = os.path.join(folder, "model.xml")
        self.folder = folder
        self.path = xml if os.path.exists(xml) else os.path.join(folder, "model.onnx")
        self.device, self.output, self.precision = device, output, precision
        self.compiled = None
        self.checked: dict | None = None       # check()'s result, when checked() proved it
        self.load()

    def load(self) -> None:
        if self.compiled is not None:
            return
        t = time.time()
        props = {"INFERENCE_PRECISION_HINT": self.precision} if self.precision else {}
        self.compiled = core().compile_model(self.path, self.device, props)
        print(f"[emb-srv] openvino: {os.path.basename(os.path.dirname(self.path))} compiled for {self.device}"
              f"{' in ' + self.precision if self.precision else ''} in {time.time() - t:.1f}s", flush=True)

    def check(self) -> dict | None:
        """The compiled model against what PyTorch answered in float32 for the folder's check.json (ov_export.py): each
        row alone and the rows padded together (those named in "together_rows" when it is there: a very long row is
        checked alone). {"worst": the largest difference, "measure": what it is, "finite":
        every number finite} - an embedder's difference is 1 - cosine, a reranker's is between raw scores. None: no
        check.json in the folder."""
        path = os.path.join(self.folder, "check.json")
        if not os.path.exists(path):
            return None
        c = json.load(open(path, encoding="utf-8"))
        got_alone = [self.run(np.array([r]), np.ones((1, len(r)), dtype=np.int64))[0] for r in c["rows"]]
        rows = [c["rows"][i] for i in c["together_rows"]] if "together_rows" in c else c["rows"]   # ov_export.py
        width = max(len(r) for r in rows)
        left = c.get("padding_side") == "left"
        ids = np.full((len(rows), width), c["pad_token_id"], dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for i, r in enumerate(rows):
            where = slice(width - len(r), width) if left else slice(0, len(r))
            ids[i, where], mask[i, where] = r, 1
        got_together = list(self.run(ids, mask))
        worst, finite = 0.0, True
        for got, want in ((got_alone, c["alone"]), (got_together, c["together"])):
            for g, w in zip(got, want):
                g, w = np.asarray(g, dtype=np.float64).reshape(-1), np.asarray(w, dtype=np.float64).reshape(-1)
                if not np.isfinite(g).all():
                    finite = False
                    continue
                if c["kind"] == "embed":
                    d = 1.0 - float(g @ w / max(np.linalg.norm(g) * np.linalg.norm(w), 1e-12))
                else:
                    d = float(np.abs(g - w).max())
                worst = max(worst, d)
        return {"worst": round(worst, 6), "measure": "1 - cosine" if c["kind"] == "embed" else "raw score", "finite": finite}

    def unload(self) -> None:
        self.compiled = None
        gc.collect()

    def move(self, device: str) -> None:
        if device != self.device:
            self.unload()
            self.device = device
            self.load()

    def run(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """One request of its own per call: the /embed pool runs several at once (EMBED_CONCURRENCY)."""
        if self.compiled is None:
            self.load()
        req = self.compiled.create_infer_request()
        req.infer({"input_ids": ids.astype(np.int64), "attention_mask": mask.astype(np.int64)})
        return req.get_tensor(self.output).data.copy()


def checked(folder: str, device: str, output: str, precision: str = "", tolerance: float = 0.0) -> Model:
    """The model compiled for `device` and proven on the folder's check.json: as asked first, then in 32-bit, then on
    the processor - the first whose answers are finite and within `tolerance` of PyTorch's is kept, and the log says
    which. `precision` set ("f32", "f16"): that one alone on the device, then the processor. Why: the Nemotron models
    overflow in 16-bit, a GPU's default (app.py RERANK2_DTYPE), and a wrong score looks like any other. A folder
    without check.json is taken as compiled; none passing: the last one is kept and the log says so."""
    tries = [(device, precision)] if precision else [(device, ""), (device, "f32")]
    if device != "CPU":
        tries.append(("CPU", ""))
    name, m = os.path.basename(folder.rstrip("/")), None
    for dev, prec in tries:
        if m is not None:
            m.unload()
        try:
            m = Model(folder, dev, output, prec)
            res = m.check()
        except Exception as e:  # noqa: BLE001 - this device or precision cannot run it: the next one
            print(f"[emb-srv] openvino: {name} on {dev}{' ' + prec if prec else ''} failed: {type(e).__name__}: {e}", flush=True)
            m = None
            continue
        if res is None:
            print(f"[emb-srv] openvino: {name}: no check.json, not checked", flush=True)
            return m
        ok = res["finite"] and res["worst"] <= tolerance
        print(f"[emb-srv] openvino: {name} on {dev}{' ' + prec if prec else ''}: check {'passed' if ok else 'FAILED'} "
              f"(largest difference {res['worst']} {res['measure']}, limit {tolerance}, finite {res['finite']})", flush=True)
        if ok:
            m.checked = res
            return m
    if m is None:
        raise RuntimeError(f"{name}: no device could run it")
    print(f"[emb-srv] openvino: {name}: NO device passed the check - its answers are not to be trusted", flush=True)
    m.checked = {**res, "failed": True}
    return m
