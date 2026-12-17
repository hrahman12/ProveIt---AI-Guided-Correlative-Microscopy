from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, time, pickle
sys.path.insert(0, str(ROOT))
from leanscope import wire_pipeline as WP
t = time.time()
R, A = WP.run(f"{ROOT}/results", do_supplement=False)
pickle.dump(A, open(f"{ROOT}/work/wire_arrays.pkl", "wb"))
print(json.dumps({k: v for k, v in R.items() if k != "filament_table_head"}, indent=1, default=float)[:5000]); print("time", round(time.time() - t, 1))
