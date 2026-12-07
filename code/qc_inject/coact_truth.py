"""Vendored for the stage capsule's qc_inject mode (code/qc_inject.py) from D:/GIAnT_testdata/siloref/loceval/scripts/coact_truth.py: unchanged but for the injection script it takes the draw from, now inject_coact_847983.py beside it (run with a
placeholder QC_ORIG_TABLE when none is set: only its draw is used), and the pooled z against the mechanism, now
with pairs as clusters (a common onset makes a joint event in both members, so members' counts are not
independent; the local gate's z treated every event as independent).

Joint-event table and the co-active gate items of an injected co-active set (loceval, 2026-12-05).

From the truth (injection_truth.h5) and the design (pairs.csv, sources.csv): every event of a pair member is
joint if its partner has an event with the identical onset line. Writes OUT/joint_events.csv (path, source, event
index in the truth, trial, onset_line, size, joint, partner_event) and OUT/coact_gate.md / .json:

- realised joint share per pair member against the nominal f (binomial SE) and pooled per condition against the
  share the draw's mechanism gives (the dead time drops private onsets near common ones, so the expected share is
  slightly above f; simulated with coact_inject.py's draw, 200 trials of 28 s);
- joint onsets identical (by construction; and no near-coincidences under 1 line between a member's private
  events and its partner's events, which would be indistinguishable from joint ones);
- dead time: consecutive onsets of a source at least 0.1 s apart, private and joint alike;
- sizes: every event size equals its class's size times the source's size scale.

usage: coact_truth.py SET_DIR
"""
import csv
import json
import os
import runpy
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from giant_python.simulation import injection as inj

d = Path(sys.argv[1])
truth = inj.read_truth(d / "injection_truth.h5")
pairs = list(csv.DictReader(open(d / "pairs.csv", newline="")))
srcs = {(int(r["path"]), int(r["source"])): r for r in csv.DictReader(open(d / "sources.csv", newline=""))}
settings = truth["settings"]
classes = np.asarray(settings.get("size_classes", inj.SIZE_CLASSES), float)
dead_s = float(settings.get("min_interval_s", 0.1))


def expected_shares():
    """The mechanism's joint share per f, simulated with the injection script's draw."""
    save = inj.inject_session, shutil.copy2
    inj.inject_session = lambda *a, **k: {}
    shutil.copy2 = lambda *a, **k: None
    argv = sys.argv
    sys.argv = ["inject_coact_847983.py", str(d), "unused"]
    had_table = "QC_ORIG_TABLE" in os.environ
    os.environ.setdefault("QC_ORIG_TABLE", "unused")  # the script's injection call is stubbed: only its draw is used
    try:
        g = runpy.run_path(str(Path(__file__).parent / "inject_coact_847983.py"))
    finally:
        inj.inject_session, shutil.copy2 = save
        sys.argv = argv
        if not had_table:
            os.environ.pop("QC_ORIG_TABLE", None)
    draw, cur, P = g["draw_events_coact"], g["_current"], g["P"]
    s = inj.InjectionSettings(rate_hz=1.0, seed=1)
    period = 1.0 / 15000.0
    acc = defaultdict(lambda: [0, 0])
    for dmd in sorted(P):
        cur["dmd"] = dmd
        partner, frac = np.array(P[dmd]["partner"]), np.array(P[dmd]["shared_fraction"])
        for t in range(100):
            ev = draw(len(partner), 1.0, 28.0 / period, period, s, np.random.default_rng([99, dmd, t]))
            for j in np.flatnonzero(partner >= 0):
                tj = ev.onset_line[ev.source == j]
                tk = ev.onset_line[ev.source == partner[j]]
                acc[float(frac[j])][0] += int(np.isin(tj, tk).sum())
                acc[float(frac[j])][1] += tj.size
    return {f: a / max(n, 1) for f, (a, n) in acc.items()}


exp_share = expected_shares()
rows, per_member, issues = [], [], defaultdict(int)
for dmd, P in sorted(truth["paths"].items()):
    ev = P["events"]
    src = np.asarray(ev["source"], int)
    trial = np.asarray(ev["trial"], int)
    onset = np.asarray(ev["onset_line"], float)
    onset_s = np.asarray(ev["onset_s"], float)
    size = np.asarray(ev["size"], float)
    cls = np.asarray(ev["size_class"], int)
    for e in range(src.size):
        sc = float(srcs[(dmd, int(src[e]))]["size_scale"])
        if not np.isclose(size[e], classes[cls[e]] * sc):
            issues["size_mismatch"] += 1
    by_src = defaultdict(list)
    for e in range(src.size):
        by_src[int(src[e])].append(e)
    # dead time per source and trial
    for j, idx in by_src.items():
        idx = np.array(idx)
        for t in np.unique(trial[idx]):
            gap_s = np.diff(np.sort(onset_s[idx[trial[idx] == t]]))
            issues["dead_time_violations"] += int(np.sum(gap_s < dead_s - 1e-9))
            issues["min_gap_s_x1000"] = min(issues.get("min_gap_s_x1000", 10 ** 9), int(gap_s.min() * 1000) if gap_s.size else 10 ** 9)
    joint_of = {}
    for p in (r for r in pairs if int(r["path"]) == dmd):
        a, b = int(p["source_a"]), int(p["source_b"])
        f = float(p["shared_fraction"])
        ia, ib = np.array(by_src[a]), np.array(by_src[b])
        for m, other in ((ia, ib), (ib, ia)):
            for e in m:
                same = other[(trial[other] == trial[e]) & (onset[other] == onset[e])]
                joint_of[int(e)] = int(same[0]) if same.size else -1
                if not same.size:  # a private event: no partner onset within 1 line
                    near = other[(trial[other] == trial[e]) & (np.abs(onset[other] - onset[e]) < 1.0)]
                    issues["near_coincidences_under_1_line"] += int(near.size)
        for j, m in ((a, ia), (b, ib)):
            nj = int(sum(joint_of[int(e)] >= 0 for e in m))
            n = int(m.size)
            share = nj / max(n, 1)
            se = np.sqrt(f * (1 - f) / max(n, 1))
            z = (share - f) / se if 0 < f < 1 else (0.0 if share == f else np.inf)
            per_member.append(dict(path=dmd, source=j, pair_id=int(p["pair_id"]), sep=float(p["separation_px"]),
                                   f=f, ratio=int(p["ratio"]), events=n, joint=nj, share=share, z_vs_f=z,
                                   expected=exp_share.get(f, np.nan)))
    for e in range(src.size):
        rows.append(dict(path=dmd, source=int(src[e]), event=e, trial=int(trial[e]), onset_line=float(onset[e]),
                         size=float(size[e]), joint=int(joint_of.get(e, -1) >= 0), partner_event=joint_of.get(e, -1)))

with open(d / "joint_events.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

md = [f"# Co-active gate items: {d.name}", "",
      f"Events: {len(rows)}; joint events (members): {sum(r['joint'] for r in rows)}.", "",
      "| item | result |", "|---|---|",
      f"| sizes = class size x source scale | {issues['size_mismatch']} mismatches |",
      f"| dead time ({dead_s} s) over each source's events, private and joint | {issues['dead_time_violations']} "
      f"violations; least gap {issues.get('min_gap_s_x1000', 0) / 1000:.3f} s |",
      "| joint onsets identical | by construction (one common train); joint = identical onset line |",
      f"| private events of a member within 1 line of a partner event | {issues['near_coincidences_under_1_line']} |",
      "", "Realised joint share per member, pooled per shared fraction (expected: the draw's mechanism, simulated):", "",
      "| f | members | events | realised share | expected (mechanism) | z vs mechanism (pairs as clusters) | members with abs(z vs f) > 3 |",
      "|---|---|---|---|---|---|---|"]
ok = issues["size_mismatch"] == 0 and issues["dead_time_violations"] == 0 and issues["near_coincidences_under_1_line"] == 0
for f in sorted({m["f"] for m in per_member}):
    ms = [m for m in per_member if m["f"] == f]
    n = sum(m["events"] for m in ms)
    k = sum(m["joint"] for m in ms)
    e = exp_share.get(f, np.nan)
    # the pooled share's standard error with each pair as a cluster (its two members share every common onset)
    by_pair = defaultdict(lambda: [0, 0])
    for m in ms:
        by_pair[(m["path"], m["pair_id"])][0] += m["joint"]
        by_pair[(m["path"], m["pair_id"])][1] += m["events"]
    jp, np_ = (np.array([v[i] for v in by_pair.values()], float) for i in (0, 1))
    g = len(by_pair)
    se = np.sqrt(g / max(g - 1, 1) * np.sum((jp - k / n * np_) ** 2)) / n
    z = (k / n - e) / se if se > 0 else (0.0 if np.isclose(k / n, e) else np.inf)
    out3 = sum(abs(m["z_vs_f"]) > 3 for m in ms)
    ok = ok and abs(z) <= 3
    md.append(f"| {f} | {len(ms)} | {n} | {k / n:.4f} | {e:.4f} | {z:+.2f} | {out3} |")
md += ["", "Per condition (separation, f, ratio): realised share pooled over its members", "",
       "| separation | f | ratio | members | events | share |", "|---|---|---|---|---|---|"]
cond = defaultdict(list)
for m in per_member:
    cond[(m["sep"], m["f"], m["ratio"])].append(m)
for c in sorted(cond):
    ms = cond[c]
    n = sum(m["events"] for m in ms)
    md.append(f"| {c[0]} | {c[1]} | {c[2]} | {len(ms)} | {n} | {sum(m['joint'] for m in ms) / n:.3f} |")
md += ["", f"Gate (co-active items): {'PASS' if ok else 'FAIL'}"]
(d / "coact_gate.md").write_text("\n".join(md), encoding="utf-8")
(d / "coact_gate.json").write_text(json.dumps(dict(issues=dict(issues), expected=exp_share, members=per_member,
                                                   passed=bool(ok)), indent=1, default=float))
print("\n".join(md))
