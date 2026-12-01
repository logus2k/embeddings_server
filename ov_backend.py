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
    def __init__(self, folder: str, device: str, output: str):
        self.path = os.path.join(folder, "model.onnx")
        self.device, self.output = device, output
        self.compiled = None
        self.load()

    def load(self) -> None:
        if self.compiled is not None:
            return
        t = time.time()
        self.compiled = core().compile_model(self.path, self.device)
        print(f"[emb-srv] openvino: {os.path.basename(os.path.dirname(self.path))} compiled for {self.device} in "
              f"{time.time() - t:.1f}s", flush=True)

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
