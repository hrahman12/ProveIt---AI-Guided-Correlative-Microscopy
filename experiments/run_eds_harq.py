"""Detect, then repeat (hybrid ARQ, reliability-based) on the brass EDS cube.
Counts are split three ways, all independent Poisson replicas: A survey (1/R), C re-measurement pool (q), D reference
(the rest). The survey decode gives each pixel a soft reliability |h| (its pooled log-likelihood ratio, the same
quantity soft-decision decoders use); the least reliable fraction b is re-measured with dose q. Dose bill: 1/R + q*b."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, pickle
import numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import ecc
d = pickle.load(open(f"{ROOT}/work/eds_brass.pkl", "rb")); Wn = d["Wn"]
PX = 0.4444
REF = lambda X, rng: ecc.phase_decode(X, rng, J=0.0, pool=1.0, mrf=False)["labels"]
EC = lambda X, rng: ecc.phase_decode(X, rng, J=0.35, pool="auto", mrf=True)
bar = []
for s in range(6):
    rng = np.random.default_rng(100 + s); A, B = ecc.replicas(Wn, 0.5, rng); bar.append(np.mean(REF(A, rng) != REF(B, rng)))
bar = float(np.mean(bar)); print("bar: two independent half-dwell analyst maps disagree on %.4f of pixels" % bar)
out = {"bar_half_map": bar, "runs": []}
for R in (20, 30, 50):
    for q in (0.25, 0.45):
        for budget in (0.10, 0.15, 0.20):
            rows = []
            for s in range(6):
                rng = np.random.default_rng(s)
                A, rest = ecc.split(Wn, 1.0 / R, rng)
                C, D = ecc.split(rest, q / (1 - 1.0 / R), rng)
                ref = REF(D, rng)
                base = EC(A, rng)
                rel = np.abs(base["h"])
                flags = rel <= np.quantile(rel, budget)
                err = base["labels"] != ref
                harq = ecc.harq_decode(A, C, flags, rng)
                rows.append(dict(err_survey=err.mean(), caught=(err & flags).sum() / max(err.sum(), 1), silent=(err & ~flags).mean(),
                                 d=np.mean(harq != ref), interior=ecc.interior_error(harq, ref)[0], boundary=ecc.boundary_distance(harq, ref, PX),
                                 dose=1.0 / R + q * flags.mean()))
            agg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
            agg.update(R=R, q=q, budget=budget, d_sd=float(np.std([r["d"] for r in rows])), speedup=1 / agg["dose"])
            out["runs"].append(agg)
            print("R=%3d q=%.2f re-measure %2.0f%% | survey err %.3f, caught %.0f%%, silent %.4f | final disagree %.4f (+-%.4f) interior %.4f boundary %.2f um | dose %.3f -> %.1fx faster %s" % (
                R, q, 100 * budget, agg["err_survey"], 100 * agg["caught"], agg["silent"], agg["d"], agg["d_sd"], agg["interior"], agg["boundary"], agg["dose"], agg["speedup"], "SAME" if agg["d"] <= bar else ""))
# error detection alone: the survey's own counts split into two copies (a repetition code); flag where they disagree
# plus a band of 2 pooling lengths around the decoded boundaries
out["syndrome_flags"] = {}
for R in (10, 20, 30, 50, 100):
    rows = []
    for s in range(6):
        rng = np.random.default_rng(s)
        A, rest = ecc.split(Wn, 1.0 / R, rng)
        ref = REF(rest, rng)
        base = EC(A, rng)
        flags, _ = ecc.syndrome_flags(A, rng, lambda X: EC(X, rng)["labels"], margin_px=max(1, int(np.ceil(2 * base["pool_sigma"]))))
        err = base["labels"] != ref
        rows.append(dict(flagged=flags.mean(), err=err.mean(), caught=(err & flags).sum() / max(err.sum(), 1), silent=(err & ~flags).mean()))
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["syndrome_flags"][R] = agg
    print("syndrome flags R=%3d: decoder wrong on %.1f%% of pixels, flags %.0f%% of pixels, catches %.1f%% of errors, silent errors %.2f%%" % (
        R, 100 * agg["err"], 100 * agg["flagged"], 100 * agg["caught"], 100 * agg["silent"]))
json.dump(out, open(f"{ROOT}/results/eds_harq_brass.json", "w"), indent=1)
