"""Does the BSD parity syndrome find where shape-from-shading fails? Fit the BSD height to the full AFM (so the
residual is the BSD decoder's error), then ask whether |syndrome| ranks the high-error pixels (ROC AUC)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import io, afm_accel as AA
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
b = io.brass()
shift = json.load(open(f"{ROOT}/results/brass.json"))["registration"]["shift_px"]
B, F, valid = AA.native_inputs(b, shift)
afm = 0.5 * (b["afm"] + b["afm_trace"])                          # best estimate: average of the two copies
valid &= np.isfinite(afm)
for k in F: valid &= np.isfinite(F[k])
hA = AA.stage_a(B, afm, valid)
res = np.abs(gaussian_filter(np.nan_to_num(afm - hA), 1.0))     # local decoder error
P = np.nan_to_num(F["parity"], nan=float(np.nanmedian(F["parity"])))
syn = np.abs(gaussian_filter(P - gaussian_filter(P, 20), 1.0))   # local |syndrome|, slow gain drift removed
grad = np.hypot(*np.gradient(gaussian_filter(np.nan_to_num(hA), 1.0)))              # control: just "steep places"
out = {}
for q in (0.90, 0.95):
    y = res[valid] > np.quantile(res[valid], q)
    out["auc_syndrome_top%d" % int(100 * (1 - q))] = float(roc_auc_score(y, syn[valid]))
    out["auc_slope_control_top%d" % int(100 * (1 - q))] = float(roc_auc_score(y, grad[valid]))
hi = syn > np.quantile(syn[valid], 0.9)
out["rmse_nm_where_syndrome_top10"] = 1e3 * float(np.sqrt(np.mean((afm - hA)[valid & hi] ** 2)))
out["rmse_nm_elsewhere"] = 1e3 * float(np.sqrt(np.mean((afm - hA)[valid & ~hi] ** 2)))
out["r_syndrome_vs_error"] = float(np.corrcoef(syn[valid], res[valid])[0, 1])
print(json.dumps(out, indent=1))
json.dump(out, open(f"{ROOT}/results/syndrome_brass.json", "w"), indent=1)
from scipy.stats import rankdata
comb = rankdata(syn[valid]) + rankdata(grad[valid])
for q in (0.90, 0.95):
    y = res[valid] > np.quantile(res[valid], q)
    out["auc_combined_top%d" % int(100 * (1 - q))] = float(roc_auc_score(y, comb))
# does the syndrome carry information beyond steepness? partial correlation with the error, controlling for slope
def resid(a, c):
    A = np.stack([np.ones_like(c), c], 1); w, *_ = np.linalg.lstsq(A, a, rcond=None); return a - A @ w
out["partial_r_syndrome_given_slope"] = float(np.corrcoef(resid(syn[valid], grad[valid]), resid(res[valid], grad[valid]))[0, 1])
print({k: round(v, 3) for k, v in out.items()})
json.dump(out, open(f"{ROOT}/results/syndrome_brass.json", "w"), indent=1)
