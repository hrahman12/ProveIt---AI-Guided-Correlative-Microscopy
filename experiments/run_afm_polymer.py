"""Transfer (task 4): the brass AFM decoder, unchanged, on the polymer's FIRE topography (trace/retrace), with the
polymer's own BSD quadrants and SE. Task result: the height of each soft domain relative to its surroundings."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, pickle, numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import io, afm_accel as AA
from scipy.ndimage import gaussian_filter, shift as ndshift, binary_dilation
p = io.polymer()
d = p["dir"] / "fine_area" / "SEM_BSD_AFM"
trace = io.ld(d / "fire_topography_trace_processed.tif").astype(float)
retrace = io.ld(d / "fire_topography_retrace_processed.tif").astype(float)
A = pickle.load(open(f"{ROOT}/work/poly_arrays.pkl", "rb"))
pl = A["placement"]["fire_topography"]
s = p["afm_px_um"] / p["sem_px_um"]
H, W = trace.shape
ya, xa = np.mgrid[0:H, 0:W].astype(float)
ys, xs = (ya + 0.5) * s - 0.5 + pl["top_left_px"][0], (xa + 0.5) * s - 0.5 + pl["top_left_px"][1]
B, F, valid = AA.native_inputs_map(p["bsd"], p["se"], p["fs_height"], p["sem_px_um"], ys, xs)
valid &= np.isfinite(trace) & np.isfinite(retrace)
for k in F: valid &= np.isfinite(F[k])
fs = B[-1]
PHI = AA.lag_features(F, K=8, step=2, extra=[fs - gaussian_filter(np.nan_to_num(fs), 8)])
lab = A["lab"]                                                      # soft domains on the FIRE native grid
ids = [i for i in range(1, lab.max() + 1) if (lab == i).sum() >= 20 and valid[lab == i].mean() > 0.9]
rings = {i: binary_dilation(lab == i, iterations=6) & ~binary_dilation(lab > 0, iterations=2) & valid for i in ids}
def heights(img):
    return np.array([np.median(img[lab == i]) - np.median(img[rings[i]]) for i in ids])
h_tr, h_rt = heights(trace), heights(retrace)
band_dom = float(np.median(np.abs(h_tr - h_rt)))
def lag(rows):
    best = None
    for dx in np.arange(-6, 6.01, 0.25):
        r = ndshift(retrace[rows], (0, dx), order=1, mode="nearest"); dd = (trace[rows] - r)[valid[rows]]
        e = np.sqrt(np.mean((dd - dd.mean()) ** 2))
        if best is None or e < best[0]: best = (e, dx)
    return best[1]
print("polymer FIRE topography: %d domains scored; trace vs retrace domain-height difference (median) %.2f nm; valid %.2f" % (len(ids), 1e3 * band_dom, valid.mean()))
out = {"domains": len(ids), "band_domain_height_nm": 1e3 * band_dom, "curve": {}}
for R in (2, 5, 10, 20, 30, 50):
    for label, meth, phi in (("lines only (interpolation)", "interp", None), ("physics + interpolation", "physics+interp", None),
                             ("physics + NG-RC + interpolation", "physics+rc+interp", PHI)):
        rm, bd, de = [], [], []
        for o in range(0, R, max(1, R // 10)):
            dec, rows = AA.decode(trace, B, None, valid, R, o, meth, phi)
            held = valid.copy(); held[rows] = False
            ra = ndshift(retrace, (0, lag(rows)), order=1, mode="nearest")
            dd = (dec - ra)[held]; tt = (trace - ra)[held]
            rm.append(np.sqrt(np.mean((dd - dd.mean()) ** 2))); bd.append(np.sqrt(np.mean((tt - tt.mean()) ** 2)))
            full = dec.copy(); full[rows] = trace[rows]
            de.append(np.median(np.abs(heights(full) - h_tr)))
        out["curve"].setdefault(label, {})[R] = dict(rmse_nm=1e3 * float(np.mean(rm)), band_nm=1e3 * float(np.mean(bd)), domain_err_nm=1e3 * float(np.mean(de)))
    c = out["curve"]
    print("R=%2d: pixel RMSE interp %.1f | physics %.1f | +NG-RC %.1f (band %.1f nm) | domain height error interp %.2f | physics %.2f | +NG-RC %.2f (band %.2f nm)" % (
        R, c["lines only (interpolation)"][R]["rmse_nm"], c["physics + interpolation"][R]["rmse_nm"], c["physics + NG-RC + interpolation"][R]["rmse_nm"],
        c["physics + interpolation"][R]["band_nm"], c["lines only (interpolation)"][R]["domain_err_nm"], c["physics + interpolation"][R]["domain_err_nm"],
        c["physics + NG-RC + interpolation"][R]["domain_err_nm"], 1e3 * band_dom))
json.dump(out, open(f"{ROOT}/results/afm_acceleration_polymer.json", "w"), indent=1)
