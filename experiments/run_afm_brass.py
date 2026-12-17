"""How many brass AFM lines can be skipped while the decoded surface stays as close to an independent scan
(the retrace) as the full scan itself is? All R offsets are disjoint folds; nothing withheld is ever used to fit."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, time, pickle
import numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import io, afm_accel as AA
from scipy.ndimage import gaussian_filter

t0 = time.time()
b = io.brass()
shift = json.load(open(f"{ROOT}/results/brass.json"))["registration"]["shift_px"]
B, F, valid = AA.native_inputs(b, shift)
trace, retrace = b["afm_trace"].astype(float), b["afm"].astype(float)
H, W = trace.shape
valid &= np.isfinite(trace) & np.isfinite(retrace)
for k in F: valid &= np.isfinite(F[k])
fs = B[-1]
extra = [fs - gaussian_filter(np.nan_to_num(fs), 8)]
PHI = {"NG-RC": AA.lag_features(F, K=8, step=2, extra=extra),
       "no memory": AA.lag_features(F, K=0, step=1, extra=extra)}
t1 = time.time()
PHI["ESN"] = AA.esn_states(F, N=100, extra=extra)
print("inputs ready: %.1f s (ESN %.1f s); valid overlap %.2f of the AFM field" % (time.time() - t0, time.time() - t1, valid.mean()))
METHODS = [("lines only (interpolation)", "interp", None), ("physics + interpolation", "physics+interp", None),
           ("physics + NG-RC + interpolation", "physics+rc+interp", "NG-RC"), ("physics + ESN + interpolation", "physics+rc+interp", "ESN"),
           ("physics + memoryless readout + interpolation", "physics+rc+interp", "no memory")]
TILE = int(round(2.0 / b["afm_px_um"]))
mask_all = valid.copy()
from scipy.ndimage import shift as ndshift, binary_dilation, map_coordinates
SFILT = 2.5            # ISO 25178-style S-filter (Gaussian, sigma 2.5 px = 0.12 um) removes instrument noise before Sq
def sq_tiles(img):
    f = gaussian_filter(np.where(mask_all, img, np.nanmean(img[mask_all])), SFILT)
    return AA.tile_rq(f, mask_all, TILE)
def lag(rows):
    best = None
    for dx in np.arange(-6, 6.01, 0.25):
        r = ndshift(retrace[rows], (0, dx), order=1, mode="nearest")
        d = (trace[rows] - r)[valid[rows]]
        e = np.sqrt(np.mean((d - d.mean()) ** 2))
        if best is None or e < best[0]: best = (e, dx)
    return best[1]
# inclusion mask on the native grid (dark BSD blob found earlier on the SEM grid)
Aarr = pickle.load(open(f"{ROOT}/work/brass_arrays.pkl", "rb"))
reg = b["reg"]["afm_to_sem"]
ya, xa = np.mgrid[0:H, 0:W].astype(float)
ys = reg["native_pixel_scale_ratio_sem_per_afm_y"] * ya + reg["anchor_translation_sem_grid_pixels"][1] + shift[0]
xs = reg["native_pixel_scale_ratio_sem_per_afm_x"] * xa + reg["anchor_translation_sem_grid_pixels"][0] + shift[1]
incl = map_coordinates(Aarr["dark"].astype(float), [ys, xs], order=0, cval=0) > 0.5
ring = binary_dilation(incl, iterations=8) & ~binary_dilation(incl, iterations=3) & valid
def depth(img):
    return float(np.median(img[ring]) - np.median(img[incl & valid]))
print("inclusion: %d px on the AFM grid; depth trace %.1f nm, retrace %.1f nm" % (incl.sum(), 1e3 * depth(trace), 1e3 * depth(retrace)))
rq_ret = sq_tiles(retrace)
rq_tr = sq_tiles(trace)
okt = np.isfinite(rq_ret) & np.isfinite(rq_tr)
band_rq = float(np.median(np.abs(rq_tr[okt] - rq_ret[okt]) / rq_ret[okt]))
top = lambda v: set(np.argsort(-np.where(okt, v, -1))[:5])
band_top = len(top(rq_tr) & top(rq_ret)) / 5
band_depth = abs(depth(trace) - depth(retrace))
print("full scan vs its retrace: Sq of 2 um tiles (S-filtered, n=%d) median relative difference %.3f; top-5 overlap %.1f; inclusion depth diff %.1f nm" % (okt.sum(), band_rq, band_top, 1e3 * band_depth))
out = {"tile_um": 2.0, "band_tile_rq_rel": band_rq, "band_top5": band_top, "band_depth_nm": 1e3 * band_depth,
       "depth_trace_nm": 1e3 * depth(trace), "depth_retrace_nm": 1e3 * depth(retrace), "curve": {}}
for R in (2, 3, 5, 10, 15, 20, 30, 50):
    for label, meth, phi in METHODS:
        rm, bd, rr, rqe, t5, dep = [], [], [], [], [], []
        for o in range(R):
            dec, rows = AA.decode(trace, B, None, valid, R, o, meth, PHI.get(phi) if phi else None)
            held = valid.copy(); held[rows] = False
            ra = ndshift(retrace, (0, lag(rows)), order=1, mode="nearest")      # scan lag measured on kept lines only
            dd = (dec - ra)[held]; tt = (trace - ra)[held]
            rm.append(np.sqrt(np.mean((dd - dd.mean()) ** 2))); bd.append(np.sqrt(np.mean((tt - tt.mean()) ** 2)))
            rr.append(np.corrcoef(dec[held], retrace[held])[0, 1])
            full = dec.copy(); full[rows] = trace[rows]
            rq = sq_tiles(full)
            dep.append(abs(depth(full) - depth(trace)))          # task results vs the full scan they replace
            ok = okt & np.isfinite(rq)
            rqe.append(np.median(np.abs(rq[ok] - rq_tr[ok]) / rq_tr[ok]))
            t5.append(len(top(np.where(ok, rq, -1)) & top(rq_tr)) / 5)
        rec = dict(rmse_nm=1e3 * float(np.mean(rm)), rmse_sd_nm=1e3 * float(np.std(rm)), band_nm=1e3 * float(np.mean(bd)),
                   r=float(np.mean(rr)), tile_rq_rel=float(np.mean(rqe)), top5=float(np.mean(t5)), folds=R,
                   within_band_frac=float(np.mean(np.array(rm) <= np.array(bd))), depth_err_nm=1e3 * float(np.mean(dep)))
        out["curve"].setdefault(label, {})[R] = rec
    print("R=%2d (%.0f%% of lines, %.0fs vs %.0fs): " % (R, 100 / R, 2 * H / R, 2 * H) + " | ".join(
        "%s %.1f nm" % (l.split(" + ")[1] if " + " in l else "interp", out["curve"][l][R]["rmse_nm"]) for l, _, _ in METHODS)
        + " | band %.1f nm | phys: Sq err %.3f top5 %.2f depth err %.1f nm | interp: Sq err %.3f depth err %.1f" % (out["curve"]["physics + NG-RC + interpolation"][R]["band_nm"],
              out["curve"]["physics + interpolation"][R]["tile_rq_rel"], out["curve"]["physics + interpolation"][R]["top5"], out["curve"]["physics + interpolation"][R]["depth_err_nm"],
              out["curve"]["lines only (interpolation)"][R]["tile_rq_rel"], out["curve"]["lines only (interpolation)"][R]["depth_err_nm"]))
json.dump(out, open(f"{ROOT}/results/afm_acceleration_brass.json", "w"), indent=1)
print("done %.1f s" % (time.time() - t0))
