"""Weighted averages of saved checkpoints' weights.

Two uses (docs/plan.md, "Fine-tuning trade-off", 2026-11-21):
    soup     the uniform average of a run's kept steps (``train --keep_every``),
             stochastic weight averaging after the fact:
             ``slap2-f0 average soup.pt "run/finetune/steps/step_00[01]*.pt"``
    WiSE-FT  an interpolation between the pretrained and the fine-tuned model:
             ``slap2-f0 average wise.pt pre.pt=0.5 ft.pt=0.5``

``motion_gate_add=A`` among the checkpoints also lets through more (A > 0) of
the fitted motion: F0 times exp(A * motion) for a network with ``field_fit``,
whose gates came out of the training about 0.1 too low (docs/plan.md, "Results
of `fit`"): ``slap2-f0 average calibrated.pt fit.pt motion_gate_add=0.1``.

The network has no normalization statistics or other buffers, so the averaged
weights are a complete model. All checkpoints must share the model
configuration; the window settings are the first checkpoint's.
"""

from __future__ import annotations

import glob
import math
import re
from pathlib import Path

import torch

from .checkpoints import agreed_indicator
from .sharedchange import FIT_FIELDS

MOTION_GATE = "motion_gate_add"


def average_states(states: list[dict], weights: list[float]) -> dict:
    """The weighted mean of state dicts (weights normalized to sum 1), each
    tensor in float64 and cast back to its dtype."""
    if not states or len(states) != len(weights):
        raise ValueError("need one weight per state dict")
    keys = list(states[0])
    if any(list(s) != keys for s in states[1:]):
        raise ValueError("state dicts hold different tensors")
    weights = [float(w) for w in weights]
    tot = sum(weights)
    if not all(math.isfinite(w) for w in weights) or not (math.isfinite(tot) and tot > 0):
        raise ValueError(f"weights must be finite and sum to a positive number, not {weights}")
    out = {}
    for k in keys:
        acc = sum(w / tot * s[k].double() for w, s in zip(weights, states))
        out[k] = acc.to(states[0][k].dtype)
    return out


def add_to_motion_gate(state: dict, add: float) -> dict:
    """The weights with ``add`` on the gate of the fitted motion, everywhere:
    F0 of this network is F0 of the given one times exp(add * motion), but for
    the soft cap of large corrections (``max_log_correction``)."""
    if "head_fit.bias" not in state:
        raise ValueError("this network has no gates on fitted fields (train --field_fit)")
    if not math.isfinite(add):
        raise ValueError(f"the addition must be finite, not {add}")
    bias = state["head_fit.bias"].clone()
    bias[FIT_FIELDS.index("fit_motion")] += add
    return {**state, "head_fit.bias": bias}


def parse_specs(specs: list[str]) -> list[tuple[str, float]]:
    """path, path=weight, or a glob (each match with the glob's weight)."""
    out = []
    for spec in specs:
        path, w = spec, 1.0
        if "=" in spec:
            head, tail = spec.rsplit("=", 1)
            try:
                path, w = head, float(tail)
            except ValueError:
                pass
        if any(c in path for c in "*?["):
            matches = sorted(glob.glob(path))  # wildcards in folder names too (runs/S*/steps/step_*.pt)
            if not matches:
                raise SystemExit(f"no checkpoints match {path}")
            out += [(str(m), w) for m in matches]
        else:
            out.append((path, w))
    return out


def split_specs(text: str) -> list[str]:
    """The items of ``avg:ITEM;ITEM;...``; ``|`` separates them too, for lists that are split at the semicolons
    (``injection_eval --models``)."""
    return [t for t in re.split(r"[;|]", text) if t]


def averaged(items: list[str], key: str = "model") -> dict:
    """The checkpoint that is the weighted average of others (``parse_specs``), with ``MOTION_GATE=A`` among the items
    the constant on the motion's gate. Model and window settings are the first checkpoint's."""
    gate = [t.split("=", 1)[1] for t in items if t.startswith(MOTION_GATE + "=")]
    parts = parse_specs([t for t in items if not t.startswith(MOTION_GATE + "=")])
    if not parts:
        raise SystemExit(f"an average needs at least one checkpoint, not {items}")
    try:
        gate = sum(float(g) for g in gate)
    except ValueError as e:
        raise SystemExit(f"{MOTION_GATE} takes a number: {e}") from e
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p, _ in parts]
    for (p, _), ck in zip(parts, cks):
        if key not in ck:
            raise SystemExit(f"{p} has no '{key}' weights")
        if ck["config"] != cks[0]["config"]:
            raise SystemExit(f"{p}: model configuration differs from {parts[0][0]}")
    indicator = agreed_indicator(cks, [w for _, w in parts], [p for p, _ in parts])
    model = average_states([ck[key] for ck in cks], [w for _, w in parts])
    if gate:
        try:
            model = add_to_motion_gate(model, gate)
        except ValueError as e:
            raise SystemExit(f"{MOTION_GATE}: {e}") from e
    tot = sum(w for _, w in parts)
    print("averaged: " + ", ".join(f"{w / tot:.3g} x {p} (step {ck.get('step')})" for (p, w), ck in zip(parts, cks))
          + (f"; motion gate {gate:+g}" if gate else ""), flush=True)
    return {"model": model, "config": cks[0]["config"], "window": cks[0]["window"], "step": None,
            "averaged": [{"path": p, "weight": w / tot, "step": ck.get("step")} for (p, w), ck in zip(parts, cks)],
            MOTION_GATE: gate, "indicator": indicator}


def run(args) -> None:
    ck = averaged(args.ckpt, args.key)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    print(f"saved {out}")


def add_arguments(p) -> None:
    p.add_argument("out", help="the averaged checkpoint (.pt)")
    p.add_argument("ckpt", nargs="+", help="checkpoints: path, path=weight (default 1; normalized to sum 1) or a "
                                           "glob such as run/steps/step_*.pt; and motion_gate_add=A, for networks with "
                                           "--field_fit: F0 times exp(A x the fitted motion), everywhere")
    p.add_argument("--key", default="model",
                   help="weights to average: model, or model_raw for the raw weights of an --ema run")
