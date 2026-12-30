"""A group the card refuses is run in halves, a text it refuses alone on the processor (app._dn_run_ov, register
#936): stand-in models, no GPU and no weights. Run in the service's image:
  docker run --rm -v "$PWD":/src:ro -w /src -e PYTHONDONTWRITEBYTECODE=1 embeddings-server:1.0 python tests/test_dense_refusal.py"""
import os
import sys

os.environ.update(RERANK_START="unloaded", RERANK_DEVICE="cpu", EMBED_ENABLED="false", EMBED_DEVICE="cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
import numpy as np  # noqa: E402


class Tok:
    def pad(self, enc, return_tensors=None):
        rows = enc["input_ids"]
        width = max(len(r) for r in rows)
        ids = np.array([[0] * (width - len(r)) + r for r in rows])
        return {"input_ids": ids, "attention_mask": (ids > 0).astype(np.int64)}


class Card:
    """Refuses a run whose padded size is above `most`; a row's answer is its own token sum, whoever runs it."""
    def __init__(self, device, most):
        self.device, self.most, self.runs = device, most, []

    def run(self, ids, mask):
        self.runs.append(ids.shape)
        if ids.size > self.most:
            raise RuntimeError("[GPU] Exceeded max size of memory object allocation: requested %d bytes" % ids.size)
        return ids.sum(axis=1, keepdims=True).astype(np.float32)


def fresh(most, cpu_most=10 ** 9, fallback=True):
    app.DENSE_CPU_FALLBACK = fallback
    app._dn_tok, app._dn_model = Tok(), Card("GPU", most)
    app._dn_cpu_model = Card("CPU", cpu_most)
    return app._dn_model, app._dn_cpu_model


def answers(ids, g):
    out = {}
    for part, pooled in app._dn_run_ov(ids, g):
        for i, row in zip(part, pooled):
            out[i] = float(row[0])
    return out


IDS = [[1, 1], [2, 2, 2], [3] * 4, [4] * 40]


def test_taken_whole():
    card, cpu = fresh(most=1000)
    assert answers(IDS, [0, 1, 2, 3]) == {0: 2.0, 1: 6.0, 2: 12.0, 3: 160.0}
    assert len(card.runs) == 1 and cpu.runs == []


def test_halves_then_the_processor():
    card, cpu = fresh(most=20)                           # the long text (40 tokens) is refused even alone
    assert answers(IDS, [0, 1, 2, 3]) == {0: 2.0, 1: 6.0, 2: 12.0, 3: 160.0}
    assert cpu.runs == [(1, 40)]                         # only that text went to the processor
    assert (2, 3) in card.runs                           # the short ones stayed on the card, together


def test_a_refusal_on_the_processor_is_raised():
    fresh(most=20, cpu_most=20)
    try:
        answers(IDS, [3])
    except RuntimeError:
        pass
    else:
        raise AssertionError("no error")
    app._dn_tok, app._dn_model = Tok(), Card("CPU", 20)  # the dense model itself on the processor: no second try
    try:
        answers(IDS, [0, 3])
    except RuntimeError:
        assert len(app._dn_model.runs) == 1
    else:
        raise AssertionError("no error")


def test_without_the_fallback_a_long_text_is_an_error_that_says_its_length():
    card, cpu = fresh(most=20, fallback=False)
    try:
        answers(IDS, [0, 1, 2, 3])
    except RuntimeError as e:
        assert "40 tokens" in str(e) and "DENSE_CPU_FALLBACK" in str(e) and cpu.runs == []
    else:
        raise AssertionError("no error")


def test_a_text_the_square_law_refuses_never_reaches_the_card():
    card, cpu = fresh(most=10 ** 9)                      # this card would take it: the law alone keeps it away
    app.DENSE_SQUARE_BUDGET = 1000                       # 40 x 40 is above it, 3 x 4 x 4 is not
    try:
        assert answers(IDS, [3]) == {3: 160.0}
        assert card.runs == [] and cpu.runs == [(1, 40)]
        assert answers(IDS, [0, 1, 2]) == {0: 2.0, 1: 6.0, 2: 12.0} and len(card.runs) == 1
        card, cpu = fresh(most=10 ** 9, fallback=False)
        try:
            answers(IDS, [3])
        except RuntimeError as e:
            assert "40 tokens" in str(e) and "DENSE_SQUARE_BUDGET" in str(e) and card.runs == [] and cpu.runs == []
        else:
            raise AssertionError("no error")
        app._dn_tok, app._dn_model = Tok(), Card("CPU", 10 ** 9)   # the dense model on the processor: the law is the card's
        assert answers(IDS, [3]) == {3: 160.0} and len(app._dn_model.runs) == 1
    finally:
        app.DENSE_SQUARE_BUDGET = 0


def test_groups_within_the_square():
    lengths = [10, 10, 10, 10, 100, 100, 300]
    assert app._groups(lengths, 10 ** 6) == [[0, 1, 2, 3, 4, 5, 6]]
    got = app._groups(lengths, 10 ** 6, square=20000)            # 2 x 100^2 fits, 3 x 300^2 does not
    assert got == [[0, 1, 2, 3], [4, 5], [6]], got
    assert all(len(g) * max(lengths[i] for i in g) ** 2 <= 20000 or len(g) == 1 for g in got)


def test_another_error_is_not_retried():
    card, cpu = fresh(most=1000)
    def broken(ids, mask):
        card.runs.append(ids.shape)
        raise RuntimeError("device lost")
    card.run = broken
    try:
        answers(IDS, [0, 1])
    except RuntimeError:
        assert len(card.runs) == 1 and cpu.runs == []
    else:
        raise AssertionError("no error")




def test_work_whose_caller_left_stops_before_its_next_run():
    """Register #936: a call abandoned by its caller went on for 18 long texts and held the next run's calls."""
    import threading
    card, cpu = fresh(most=20)
    gone = threading.Event()
    real = app._dn_cpu_run

    def cpu_run(ids, mask):                               # the caller leaves while the first long text is on the processor
        gone.set()
        return cpu.run(ids, mask)
    app._dn_cpu_run = cpu_run

    class Words:
        def __call__(self, texts, truncation=True, max_length=None):
            return {"input_ids": [[4] * 40, [5] * 40, [6] * 40]}
        pad = Tok.pad
    budgets = app.DENSE_TOKEN_BUDGET, app.DENSE_SQUARE_BUDGET, app.OV
    app._dn_tok, app.OV, app.DENSE_QUERY_PREFIX, app.DENSE_PASSAGE_PREFIX = Words(), True, "", ""
    app.DENSE_TOKEN_BUDGET, app.DENSE_SQUARE_BUDGET = 40, 0          # one long text a group
    try:
        try:
            app._dense(["a", "b", "c"], False, gone)
            raise AssertionError("the work went on")
        except app.Abandoned:
            pass
        assert cpu.runs == [(1, 40)]                      # the text in hand finished; the other two never started
        gone = threading.Event()
        gone.set()
        try:
            app._embed_with(["a"], True, False, app.DENSE_NAME, False, gone)
            raise AssertionError("work started for a caller who had left")
        except app.Abandoned:
            pass
        cpu.runs.clear()
        assert len(app._dense(["a", "b", "c"], False)) == 3 and len(cpu.runs) == 3      # no flag: all of it, as before
    finally:
        app._dn_cpu_run = real
        app.DENSE_TOKEN_BUDGET, app.DENSE_SQUARE_BUDGET, app.OV = budgets


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
