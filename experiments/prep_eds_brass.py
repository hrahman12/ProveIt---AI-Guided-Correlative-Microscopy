"""Window sums of the brass EDS cube (Cu/Zn K and L lines) and the BSD side information per EDS pixel."""
import sys, json, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import io, geometry as G
from leanscope.brass_pipeline import eds_to_sem_coords

b = io.brass()
E = b["eds_energy"] / 1000.0
cube = np.asarray(b["eds_cube"])                                   # (90, 90, 2048) integer counts
LINES = {"Cu Ka": 8.048, "Zn Ka": 8.639, "Cu Kb": 8.905, "Zn Kb": 9.572, "Cu La": 0.930, "Zn La": 1.012}
def window(e):
    hw = 0.5 * (0.06 + 0.012 * e)
    return (E > e - hw) & (E < e + hw)
Wn = np.stack([cube[:, :, window(LINES[k])].sum(-1) for k in ("Cu Ka", "Zn Ka", "Cu Kb", "Zn Kb")], -1).astype(np.int64)
Ln = np.stack([cube[:, :, window(LINES[k])].sum(-1) for k in ("Cu La", "Zn La")], -1).astype(np.int64)
S = sum(G.fill_nan(b["bsd"][q]) / np.nanmedian(b["bsd"][q]) for q in ("NE", "NW", "SE", "SW")) / 4.0
reg = json.load(open(f"{ROOT}/results/brass.json"))["eds_registration"]
rows, cols = eds_to_sem_coords(b, S.shape, offset=reg["offset_eds_px"])
ri, ci = np.rint(rows).astype(int), np.rint(cols).astype(int)
ok = (ri >= 0) & (ri < 90) & (ci >= 0) & (ci < 90)
acc = np.zeros((90, 90)); cnt = np.zeros((90, 90))
np.add.at(acc, (ri[ok], ci[ok]), S[ok]); np.add.at(cnt, (ri[ok], ci[ok]), 1)
bsd = np.where(cnt > 100, acc / np.maximum(cnt, 1), np.nan)
(ROOT / "work").mkdir(exist_ok=True)
pickle.dump(dict(Wn=Wn, Ln=Ln, bsd=bsd), open(f"{ROOT}/work/eds_brass.pkl", "wb"))
print("K-window counts per pixel %.0f; EDS pixels with BSD side information %d" % (Wn.sum(-1).mean(), np.isfinite(bsd).sum()))
