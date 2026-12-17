"""Compute the example maps shown in the figures (R = 30, fold/seed 0) and save them."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, pickle, numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import io, ecc, afm_accel as AA
from scipy.ndimage import gaussian_filter
d = pickle.load(open(f"{ROOT}/work/eds_brass.pkl", "rb")); Wn, Ln = d["Wn"], d["Ln"]
rng = np.random.default_rng(0)
A, B = ecc.split(Wn, 1 / 30, rng)
ref = ecc.phase_decode(B, rng, J=0.0, pool=1.0, mrf=False)["labels"]
std30 = ecc.phase_decode(A, rng, J=0.0, pool=0.0, mrf=False)["labels"]
ec30 = ecc.phase_decode(A, rng, J=0.35, pool="auto", mrf=True)
flags, _ = ecc.syndrome_flags(A, rng, lambda X: ecc.phase_decode(X, rng, J=0.35, pool="auto", mrf=True)["labels"], margin_px=max(1, int(np.ceil(2 * ec30["pool_sigma"]))))
fz_full = (Wn[..., 1] + Wn[..., 3]) / np.maximum(Wn.sum(-1), 1)
fz_30 = (A[..., 1] + A[..., 3]) / np.maximum(A.sum(-1), 1)
KL = (Wn[..., 0] + Wn[..., 1]) / np.maximum(Ln.sum(-1), 1)          # K-line / L-line counts: the topography parity check
eds = dict(ref=ref, std30=std30, ec30=ec30["labels"], flags=flags, fz_full=fz_full, fz_30=fz_30, KL=KL, counts_full=Wn.sum(-1), counts_30=A.sum(-1))
b = io.brass()
shift = json.load(open(f"{ROOT}/results/brass.json"))["registration"]["shift_px"]
Bb, F, valid = AA.native_inputs(b, shift)
trace, retrace = b["afm_trace"].astype(float), b["afm"].astype(float)
valid &= np.isfinite(trace) & np.isfinite(retrace)
for k in F: valid &= np.isfinite(F[k])
fs = Bb[-1]
PHI = AA.lag_features(F, K=8, step=2, extra=[fs - gaussian_filter(np.nan_to_num(fs), 8)])
interp, rows = AA.decode(trace, Bb, None, valid, 30, 0, "interp")
dec, _ = AA.decode(trace, Bb, None, valid, 30, 0, "physics+rc+interp", PHI)
kept = np.full_like(trace, np.nan); kept[rows] = trace[rows]
afm = dict(trace=trace, retrace=retrace, interp=interp, dec=dec, kept=kept, rows=rows, valid=valid, parity=F["parity"], S=F["S"], ex=F["ex"], ny=F["ny"])
pickle.dump(dict(eds=eds, afm=afm), open(f"{ROOT}/work/fig_maps.pkl", "wb"))
print("EDS R=30: std disagree %.3f, EC disagree %.3f, flagged %.2f; AFM R=30 kept %d lines" % (np.mean(std30 != ref), np.mean(ec30["labels"] != ref), flags.mean(), len(rows)))
