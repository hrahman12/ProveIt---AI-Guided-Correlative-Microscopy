"""How much shorter can the brass EDS dwell be and still give the same phase map and per-phase composition?

Exact simulation: binomial thinning of the recorded counts (Poisson counting), window sums thinned directly.
A = the counts a 1/R-length dwell would have recorded; B = the other (1 - 1/R), an independent replica.
Reference (the intensive result): the full-length map made the way an analyst would (per-pixel likelihood after
sigma = 1 px smoothing) from B. Its repeatability: two independent half-length dwells processed the same way
(gold-standard half-map convention, as in cryo-EM FSC). Composition is cross-fitted (no count used twice).
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, pickle, time
import numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import ecc

t0 = time.time()
d = pickle.load(open(f"{ROOT}/work/eds_brass.pkl", "rb"))
Wn, bsd = d["Wn"], d["bsd"]
PX = 0.4444
STD = dict(J=0.0, pool=0.0, mrf=False)
REF = dict(J=0.0, pool=1.0, mrf=False)
EC = dict(J=0.35, pool="auto", mrf=True)
METHODS = {"standard per-pixel": STD, "smoothed 1 px (analyst)": REF, "EC decoder (Ising, matched pooling)": EC}
def dec(n, rng, m):
    return ecc.phase_decode(n, rng, J=m["J"], pool=m["pool"], mrf=m["mrf"])

SEEDS = range(6)
out = {"band": {}, "curve": {}, "R": [2, 3, 5, 10, 20, 30, 50, 100, 200]}
for name, m in METHODS.items():
    ds, ie, bd = [], [], []
    for s in SEEDS:
        rng = np.random.default_rng(1000 + s)
        A, B = ecc.replicas(Wn, 0.5, rng)
        la, lb = dec(A, rng, m)["labels"], dec(B, rng, m)["labels"]
        ds.append(np.mean(la != lb)); ie.append(ecc.interior_error(la, lb)[0]); bd.append(ecc.boundary_distance(la, lb, PX))
    out["band"][name] = dict(half_map_disagreement=float(np.mean(ds)), interior=float(np.mean(ie)), boundary_um=float(np.nanmean(bd)))
    print("half-map repeatability %-36s disagree %.4f  interior %.4f  boundary %.2f um" % (name, np.mean(ds), np.mean(ie), np.nanmean(bd)))
rng = np.random.default_rng(7)
full_ref = dec(Wn, rng, REF)["labels"]
out["full_dose"] = dict(beta_frac=float(full_ref.mean()), crossfit=ecc.crossfit_fraction(Wn, rng, lambda X: dec(X, rng, REF)["labels"]))
print("full dose: beta fraction %.3f, Zn fraction alpha %.4f +- %.4f, beta %.4f +- %.4f" % (
    full_ref.mean(), *out["full_dose"]["crossfit"]["alpha"], *out["full_dose"]["crossfit"]["beta"]))
keep = {}
for R in out["R"]:
    for name, m in METHODS.items():
        res = []
        for s in SEEDS:
            rng = np.random.default_rng(s)
            A, B = ecc.split(Wn, 1.0 / R, rng)
            da = dec(A, rng, m)
            ref = dec(B, rng, REF)["labels"]
            cf = ecc.crossfit_fraction(A, rng, lambda X: dec(X, rng, m)["labels"], erode=max(1, int(np.ceil(2 * da["pool_sigma"]))))
            cfB = ecc.crossfit_fraction(B, rng, lambda X: dec(X, rng, REF)["labels"])
            res.append(dict(d=np.mean(da["labels"] != ref), interior=ecc.interior_error(da["labels"], ref)[0],
                            boundary_um=ecc.boundary_distance(da["labels"], ref, PX), f1=ecc.boundary_f1(da["labels"], ref),
                            beta=da["labels"].mean(), beta_ref=ref.mean(),
                            fa=cf["alpha"][0], fa_e=cf["alpha"][1], fb=cf["beta"][0], fb_e=cf["beta"][1],
                            fa_ref=cfB["alpha"][0], fa_ref_e=cfB["alpha"][1], fb_ref=cfB["beta"][0], fb_ref_e=cfB["beta"][1],
                            sigma_um=da["pool_sigma"] * PX))
            if s == 0 and R in (10, 30, 100):
                keep[(R, name)] = (da["labels"], ref, A.sum(-1), B.sum(-1))
        agg = {k: float(np.nanmean([r[k] for r in res])) for k in res[0]}
        agg.update({k + "_sd": float(np.nanstd([r[k] for r in res])) for k in ("d", "interior", "beta", "fa", "fb")})
        out["curve"].setdefault(name, {})[R] = agg
    a = out["curve"]["EC decoder (Ising, matched pooling)"][R]; r_ = out["curve"]["smoothed 1 px (analyst)"][R]; st = out["curve"]["standard per-pixel"][R]
    print("R=%3d | EC: disagree %.3f interior %.4f boundary %.2f um pool %.2f um, beta %.3f vs %.3f, Zn a %.4f+-%.4f vs %.4f, b %.4f+-%.4f vs %.4f | analyst: d %.3f int %.4f | std: d %.3f int %.4f" % (
        R, a["d"], a["interior"], a["boundary_um"], a["sigma_um"], a["beta"], a["beta_ref"], a["fa"], a["fa_e"], a["fa_ref"], a["fb"], a["fb_e"], a["fb_ref"],
        r_["d"], r_["interior"], st["d"], st["interior"]))
json.dump(out, open(f"{ROOT}/results/eds_acceleration_brass.json", "w"), indent=1, default=float)
pickle.dump(keep, open(f"{ROOT}/work/eds_brass_maps.pkl", "wb"))
print("done in %.1f s" % (time.time() - t0))
