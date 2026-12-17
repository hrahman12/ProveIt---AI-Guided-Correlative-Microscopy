from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, time, pickle, numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import polymer_pipeline as PP
t = time.time()
R, A = PP.run(f"{ROOT}/results")
pickle.dump(A, open(f"{ROOT}/work/poly_arrays.pkl", "wb"))
d = R.pop("domains")
print(json.dumps(R, indent=1, default=float)[:5000])
print("n domains", len(d))
keys = ["d_eq_um", "stiffness_rel", "adhesion_rel", "height_nm", "bsd_rel", "se15_rel", "se7_rel", "eds_si_rel"]
for k in keys:
    v = np.array([x[k] for x in d if x[k] is not None], float); print(f"{k:14s} median {np.median(v):+.4f}  p10 {np.percentile(v,10):+.4f} p90 {np.percentile(v,90):+.4f}")
print("time", round(time.time() - t, 1))
