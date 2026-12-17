from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, time, numpy as np, pickle, gc
sys.path.insert(0, str(ROOT))
from leanscope import wire_pipeline as WP, io
from scipy.ndimage import gaussian_filter
out = {}
for ring in ("ring1_200um", "ring2_440um"):
    t = time.time()
    p = io.DATA / "Wire_EDS_Supplement_20261215" / ring / "spectra.npz"
    maps, E, tot = WP.supplement_cube(p)
    nbm = gaussian_filter(maps["Nb La"], 1)
    cum = gaussian_filter(maps["Cu Ka"], 1)
    core = nbm > np.percentile(nbm, 50)
    res = {"shape": list(nbm.shape), "seconds": round(time.time() - t, 1)}
    for ln, m in maps.items():
        ms = gaussian_filter(m, 1)
        res[ln] = dict(total=float(m.sum()), mean_core=float(ms[core].mean()), mean_outside=float(ms[~core].mean()),
                       r_with_Nb=float(np.corrcoef(ms.ravel(), nbm.ravel())[0, 1]), r_with_Cu=float(np.corrcoef(ms.ravel(), cum.ravel())[0, 1]))
    # sum spectrum peaks for the record
    from scipy.signal import find_peaks
    pk, _ = find_peaks(tot, prominence=tot.max() * 0.003, distance=3)
    res["sum_spectrum_peaks_keV"] = [round(E[i] / 1000, 3) for i in sorted(pk, key=lambda i: -tot[i])[:14]]
    out[ring] = res
    pickle.dump({k: np.asarray(v, np.float32) for k, v in maps.items()}, open(ff"{ROOT}/work/sup_{ring}.pkl", "wb"))
    del maps; gc.collect()
    print(ring, json.dumps(res, indent=0)[:2500], flush=True)
json.dump(out, open(f"{ROOT}/results/wire_supplement.json", "w"), indent=1)
