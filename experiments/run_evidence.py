from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, pickle, numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import evidence as EV
res = {k: json.load(open(f"{ROOT}/results/{k}.json")) for k in ("brass", "polymer", "wire")}
arr = {"brass": pickle.load(open(f"{ROOT}/work/brass_arrays.pkl", "rb")), "wire": pickle.load(open(f"{ROOT}/work/wire_arrays.pkl", "rb"))}
rows = EV.all_rows(res, arr)
json.dump(rows, open(f"{ROOT}/results/evidence.json", "w"), indent=1, default=float)
for r in rows:
    if r["sample"] != "polymer":
        print(r["id"], "zc=%.1f zr=%.1f zm=%s" % (r["z_comp"], r["z_relief"], ("%.1f" % r["z_mech"]) if "z_mech" in r else "-"), {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["facts"].items()})
pz = [r for r in rows if r["sample"] == "polymer"]
for k in ("z_comp", "z_relief", "z_mech"):
    v = np.array([r[k] for r in pz]); print("polymer", k, "median %.1f  frac>=3: %.2f  frac<2: %.2f" % (np.median(v), (v >= 3).mean(), (v < 2).mean()))
v = np.array([r["facts"]["z_se15"] for r in pz]); print("polymer z_se15 median %.2f frac>=3 %.2f" % (np.median(v), (v >= 3).mean()))
v = np.array([r["facts"]["z_se7"] for r in pz]); print("polymer z_se7 median %.2f frac>=3 %.2f" % (np.median(v), (v >= 3).mean()))
