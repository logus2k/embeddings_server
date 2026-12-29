"""The two Nemotron models as OpenVINO files, for EMBED_BACKEND=openvino (ov_backend.py; the Intel laptop).

    python ov_export.py embed  /models/Nemotron-3-Embed-1B-BF16    /models/Nemotron-3-Embed-1B-BF16-ov
    python ov_export.py rerank /models/Nemotron-3.5-Rerank-1B-BF16 /models/Nemotron-3.5-Rerank-1B-BF16-ov

Each reads the checkpoint with PyTorch on the processor in float32, converts it with OpenVINO's PyTorch reader and
writes model.xml + model.bin (the weights stored as 16-bit: half the size on disk; what the device computes in is
ov_backend's choice), the tokenizer's files (the folder serves alone) and check.json: a few texts' token ids with what
PyTorch answered for them in float32, which ov_backend compares with the compiled model's answers at every load (a
device that computes it wrongly is refused).

  embed    inputs input_ids, attention_mask -> "pooled": the mean of each text's token states (not normalised)
  rerank   inputs input_ids, attention_mask -> "logits": one raw score a pair (its picture encoder left out: a text
           pair never runs it)

Needs ~3x the checkpoint's size of memory for a few minutes (10 GB for the reranker).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import openvino as ov
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

# what the check runs: short, long, very long, Portuguese, English - nobody's data
CHECK_TEXTS = [
    ("How do I close a savings account?",
     "A savings account is closed at any branch or in the app: the balance is moved to the current account first."),
    ("Qual é o prazo para reclamar de um movimento não autorizado?",
     "O titular deve comunicar o movimento não autorizado logo que dele tenha conhecimento, e em qualquer caso no "
     "prazo de treze meses a contar da data do débito. " * 6),
    ("capital of Australia",
     "Canberra is the capital city of Australia. Founded following the federation of the colonies of Australia as "
     "the seat of government for the new nation, it is Australia's largest inland city."),
    ("capital of Australia", "The recipe needs two eggs, flour and a pinch of salt."),
    # a long pair (~3,000 tokens): a mean summed before it is divided overflows 16-bit from ~2,260 tokens (#934), and
    # a check of short texts alone lets such a device through
    ("Which city is the capital of Australia, and why was it founded? Selected document 1: " +
     "Canberra is the capital city of Australia. Founded following the federation of the colonies of Australia as "
     "the seat of government for the new nation, it is Australia's largest inland city. " * 12,
     "Canberra is the capital city of Australia. Founded following the federation of the colonies of Australia as "
     "the seat of government for the new nation, it is Australia's largest inland city. The city lies at the northern "
     "end of the Australian Capital Territory, and its design followed an international competition. " * 45),
]


TOGETHER_MOST = 1024                          # tokens: a longer row is checked alone only
LIMIT = {"embed": 1e-4, "rerank": 1e-3}       # the files against PyTorch on the same processor, both float32


def _mean(hidden, attention_mask):
    """The mean of each text's own token states, each state divided by the count BEFORE the sum: the same number, and
    the running sum never leaves the range of the states themselves. Summed first, a long text overflows 16-bit
    (65,504): the reranker's largest dimension adds ~29 a token (register #934, measured in float32 on a processor);
    the embedder's ~4 a token, 26,787 at 6,715 tokens - inside the range, with little to spare at 8,192."""
    mask = attention_mask[..., None].bool()
    return (hidden.masked_fill(~mask, 0.0) / mask.sum(dim=1, keepdim=True)).sum(dim=1)


class _Embed(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        # use_cache off: the cache of past states (none here) is joined to each layer's as an empty tensor, which the
        # converter cannot read
        hidden = self.m(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        return _mean(hidden, attention_mask)


class _Rerank(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        # the model's own forward (model.py) with its mean taken by _mean: summed first, as written there, one of the
        # 2,048 dimensions passes 65,504 at about 2,260 tokens and a device computing in 16-bit answers inf (#934)
        hidden = self.m.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        return torch.nn.functional.linear(_mean(hidden, attention_mask).float(), self.m.score.weight.float())


def _load(kind: str, src: str):
    """(tokenizer, wrapped model, the check's token id rows) - app.py's own reading of each model."""
    if kind == "embed":
        tok = AutoTokenizer.from_pretrained(src, padding_side="left")
        m = AutoModel.from_pretrained(src, dtype=torch.float32).eval()
        texts = ["query: " + q for q, _ in CHECK_TEXTS] + ["passage: " + d for _, d in CHECK_TEXTS]
        rows = tok(texts, truncation=True, max_length=8192)["input_ids"]
        return tok, _Embed(m), rows
    tok = AutoTokenizer.from_pretrained(src)
    m = AutoModelForSequenceClassification.from_pretrained(src, trust_remote_code=True, dtype=torch.float32)
    for part in ("vision_tower", "multi_modal_projector"):
        if getattr(getattr(m, "model", None), part, None) is not None:
            setattr(m.model, part, None)
    texts = [tok.apply_chat_template([{"role": "query", "content": [{"type": "text", "text": q}]},
                                      {"role": "document", "content": [{"type": "text", "text": d}]}],
                                     tokenize=False, add_generation_prompt=False) for q, d in CHECK_TEXTS]
    rows = tok(texts, add_special_tokens=False, truncation=True, max_length=8192)["input_ids"]
    return tok, _Rerank(m.eval()), rows


def main(kind: str, src: str, dst: str) -> None:
    t = time.time()
    tok, model, rows = _load(kind, src)
    print(f"read {src} in {time.time() - t:.0f}s", flush=True)
    # the reference: each row alone (no padding) and all together (padded), PyTorch float32
    with torch.inference_mode():
        alone = [model(torch.tensor([r]), torch.ones(1, len(r), dtype=torch.long))[0].tolist() for r in rows]
        # together: the rows of ordinary length only - the long one padded onto all would ask a small card for
        # more than it gives in one piece (#936), and it is checked alone
        short = [i for i, r in enumerate(rows) if len(r) <= TOGETHER_MOST]
        pad = tok.pad({"input_ids": [rows[i] for i in short]}, return_tensors="pt")
        together = model(pad["input_ids"], pad["attention_mask"]).tolist()
    t = time.time()
    example = {"input_ids": pad["input_ids"][:2], "attention_mask": pad["attention_mask"][:2]}
    with torch.no_grad():
        om = ov.convert_model(model, example_input=example)
    om.outputs[0].get_tensor().set_names({"pooled" if kind == "embed" else "logits"})
    os.makedirs(dst, exist_ok=True)
    ov.save_model(om, os.path.join(dst, "model.xml"), compress_to_fp16=True)
    print(f"converted and written to {dst} in {time.time() - t:.0f}s", flush=True)
    tok.save_pretrained(dst)             # the folder serves alone: the checkpoint is not needed to run it
    json.dump({"kind": kind, "source": os.path.basename(src.rstrip("/")), "output": "pooled" if kind == "embed" else "logits",
               "padding_side": tok.padding_side, "pad_token_id": tok.pad_token_id,
               "rows": rows, "alone": alone, "together": together, "together_rows": short},
              open(os.path.join(dst, "check.json"), "w", encoding="utf-8"))
    # read back and run on this machine's processor: the files are good before anything is said
    import ov_backend
    res = ov_backend.Model(dst, "CPU", "pooled" if kind == "embed" else "logits").check()
    print(f"CPU: {res}", flush=True)
    if not res["finite"] or res["worst"] > LIMIT[kind]:
        sys.exit(f"the files written do not answer as PyTorch did (limit {LIMIT[kind]}): not to be used")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("embed", "rerank"):
        sys.exit(__doc__)
    main(*sys.argv[1:])
