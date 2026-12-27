"""Where the stream engine's time and GPU memory go: phases, layers and operations with the GPU synchronised, sweeps of the
chunk length, and torch's operator table. ``profile_predict(predictor, args, kwargs)`` takes one ``predict`` call."""
import json
import time
from collections import defaultdict

import torch

from . import sparse as SP
from . import stream as ST

GB = 2**30


def _sync():
    torch.cuda.synchronize()
    return time.perf_counter()


class Spans:
    """Synchronised times of the wrapped functions, exclusive of wrapped ones inside, by (part, operation)."""

    def __init__(self):
        self.t, self.n, self.stack, self.part, self.undo = defaultdict(float), defaultdict(int), [], "other", []

    def wrap(self, owners, name, op, part=None):
        orig = getattr(owners[0], name)

        def f(*a, **k):
            old = self.part
            if part is not None:
                self.part = part(*a) if callable(part) else part
            self.stack.append(0.0)
            t0 = _sync()
            try:
                return orig(*a, **k)
            finally:
                dt = _sync() - t0
                inner = self.stack.pop()
                self.t[self.part, op] += dt - inner
                self.n[self.part, op] += 1
                if self.stack:
                    self.stack[-1] += dt
                self.part = old
        for o in owners:
            self.undo.append((o, name, getattr(o, name)))
            setattr(o, name, f)

    def close(self):
        for o, name, orig in reversed(self.undo):
            setattr(o, name, orig)


def _spans(sp):
    s = Spans()
    names = {}
    for br, m in (("past", sp.m.past), ("future", sp.m.future)):
        for i, b in enumerate(list(m.full) + list(m.low)):
            names[id(b)] = f"{br}.{i}"
    for k, m in enumerate(sp.m.hp_views or ()):
        for i, b in enumerate(list(m.full) + list(m.low)):
            names[id(b)] = f"half.{i}"
    s.wrap([ST.StreamPredictor], "_head_cl", "rest", "fusion")
    s.wrap([SP.SparsePlan], "__init__", "setup", "setup")
    s.wrap([SP.SparseCausal], "__init__", "setup", "setup")
    s.wrap([SP.SparseHalfPlane], "__init__", "setup", "setup")
    s.wrap([SP.SparsePlan], "inputs", "make inputs", "inputs")
    s.wrap([SP.SparsePlan], "window", "make inputs", "pooled")
    s.wrap([ST], "pooled_features_at", "box sums", "pooled")
    s.wrap([ST], "blind_window_stats", "window stats", "stats")
    s.wrap([SP.SparseCausal], "step", "rest", lambda q, x: "past.io" if q.b is sp.m.past else "future.io")
    s.wrap([SP.SparseHalfPlane], "step", "rest", "half.io")
    s.wrap([ST, SP], "_causal_block_from", "rest", lambda b, *a: names[id(b)])
    s.wrap([ST, SP], "_sym_block_from", "rest", lambda st, *a: names[id(st.blk)])
    s.wrap([SP._ListConv], "__call__", "space conv")
    s.wrap([ST], "_conv_t", "time conv")
    s.wrap([ST, SP], "_gelu_cat", "gelu+cat")
    s.wrap([ST], "_gelu_residual", "gelu+residual")
    s.wrap([ST], "_pointwise_cl", "mlp")
    s.wrap([ST, SP], "_apply_mod_cl", "modulation")
    return s


def _run(sp, args, kwargs, frames=0):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = _sync()
    out = sp.predict(*args, **kwargs)
    return _sync() - t, out


def _phases(sp):
    return {k: round(v, 2) for k, v in sp.timings.items() if isinstance(v, float)}


def _mem():
    return {"alloc_gb": round(torch.cuda.max_memory_allocated() / GB, 2), "reserved_gb": round(torch.cuda.max_memory_reserved() / GB, 2)}


def profile_predict(sp, args, kwargs, rects=True, chunks=(16, 32, 64, 128, 256), rows=(60_000, 1_000_000), ops=True, layers=True):
    say = lambda k, **v: print("NETPROF " + json.dumps({"what": k, **v}), flush=True)  # noqa: E731
    say("device", name=torch.cuda.get_device_name(), torch=torch.__version__, free_gb=round(torch.cuda.mem_get_info()[0] / GB, 2),
        compile=ST.COMPILE, fused=ST.FUSED, amp=str(sp.amp), chunk=sp.chunk, max_px=sp.max_px)
    keep = sp.chunk, sp.sparse, SP.GATHER_ROWS, sp.max_px
    _run(sp, args, kwargs)  # compiles the kernels, fills the caches
    dt, _ = _run(sp, args, kwargs)
    say("list", s=round(dt, 2), phases=_phases(sp), L=sp.timings["chunks_used"], active=sp.timings.get("active_px"), **_mem())
    real = time.time
    for sparse in ((True, False) if rects else (True,)):  # the same phases, with the GPU waited for
        sp.sparse = sparse
        time.time = _sync
        try:
            dt, _ = _run(sp, args, kwargs)
        finally:
            time.time = real
        say("list, synced" if sparse else "rectangles, synced", s=round(dt, 2), phases=_phases(sp), L=sp.timings["chunks_used"], **_mem())
    sp.sparse = True
    for c in chunks:
        sp.chunk = c
        dt, _ = _run(sp, args, kwargs)
        say("chunk", chunk=c, s=round(dt, 2), L=sp.timings["chunks_used"], **_mem())
    sp.chunk = keep[0]
    for r in rows:
        SP.GATHER_ROWS = r
        dt, _ = _run(sp, args, kwargs)
        say("gather rows", rows=r, s=round(dt, 2), L=sp.timings["chunks_used"], **_mem())
    SP.GATHER_ROWS = keep[2]
    if layers:
        s = _spans(sp)
        try:
            dt, _ = _run(sp, args, kwargs)
        finally:
            s.close()
        say("layers", s=round(dt, 2), covered=round(sum(s.t.values()), 2),
            t={f"{p}|{o}": [round(v, 3), s.n[p, o]] for (p, o), v in sorted(s.t.items())})
    if ops:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as pr:
            _run(sp, args, kwargs)
        ka = pr.key_averages()
        by = "self_device_time_total" if hasattr(ka[0], "self_device_time_total") else "self_cuda_time_total"
        print(ka.table(sort_by=by, row_limit=22, max_name_column_width=44), flush=True)


def profile_unit(sp, tr, st, rows, cols, movie, maps, frames=600):
    """The whole trial with the default and with short chunks, then everything else on its first frames."""
    import copy
    real = time.time
    keep = sp.chunk
    kw = dict(movie=movie, masked=True, maps=maps)
    _run(sp, (copy.copy(tr), st, rows, cols), kw)
    for c in (keep, 32):
        sp.chunk = c
        time.time = _sync
        try:
            dt, _ = _run(sp, (copy.copy(tr), st, rows, cols), kw)
        finally:
            time.time = real
        print("NETPROF " + json.dumps({"what": "whole trial, synced", "chunk": c, "frames": movie.shape[0], "s": round(dt, 2), "phases": _phases(sp),
                                       "L": sp.timings["chunks_used"], **_mem()}), flush=True)
    sp.chunk = keep
    q, n = copy.copy(tr), movie.shape[0]
    q.discard = tr.discard[:frames]
    q.subpixel = tr.subpixel[..., :frames] if tr.subpixel.shape[-1] == n else tr.subpixel[:frames]
    kw["movie"] = movie[:frames].copy()
    profile_predict(sp, (q, st, rows, cols), kw)
