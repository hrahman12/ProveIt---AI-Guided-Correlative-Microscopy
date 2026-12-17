from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, time, pickle
sys.path.insert(0, str(ROOT))
from leanscope import brass_pipeline as BP
t = time.time()
R, A = BP.run(f"{ROOT}/results", coarse_shift=(-28.0, 82.0))
pickle.dump(A, open(f"{ROOT}/work/brass_arrays.pkl", "wb"))
print(json.dumps(R, indent=1, default=float)[:6000]); print("time", round(time.time() - t, 1))
