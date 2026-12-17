"""Task 3, answered from a faster survey: the challenge's own request, read from its Challenge_Summary.md,
"Find Cu-rich regions with notable surface relief and recommend where to measure roughness".

Survey at speed-up R (what an R-times faster pass records): EDS at 1/R of the dwell, decoded; AFM at 1 line in R,
decoded with the BSD. Answer: 2 um tiles that are Cu-rich (alpha phase) ranked by predicted roughness; the top five
are the recommended AFM roughness measurements. Checked against the full measurements: the full-dwell EDS map
(independent counts) and the full AFM scan. Bar: how well the full scan's other copy (the retrace) agrees."""
import sys, json, re, pickle
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import io, ecc, afm_accel as AA
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import spearmanr

summary = (io._root("FusionScope_Hackathon_Brass") / "Challenge_Summary.md").read_text()
request = re.search(r"Given a request such as \*[“\"](.+?)[,]?[”\"]\*", summary).group(1).rstrip(",")
intent = dict(composition="Cu-rich (alpha phase)" if "cu-rich" in request.lower() else None,
              property="surface relief" if "relief" in request.lower() else None,
              measure="AFM roughness" if "roughness" in request.lower() else None)
print("request:", request, "| intent:", intent)

b = io.brass()
reg = json.load(open(f"{ROOT}/results/brass.json"))
shift = reg["registration"]["shift_px"]
Wn = pickle.load(open(f"{ROOT}/work/eds_brass.pkl", "rb"))["Wn"]
# AFM-native pixel -> SEM pixel -> EDS pixel
a2s = b["reg"]["afm_to_sem"]
Hn, Wd = b["afm"].shape
ya, xa = np.mgrid[0:Hn, 0:Wd].astype(float)
ys = a2s["native_pixel_scale_ratio_sem_per_afm_y"] * ya + a2s["anchor_translation_sem_grid_pixels"][1] + shift[0]
xs = a2s["native_pixel_scale_ratio_sem_per_afm_x"] * xa + a2s["anchor_translation_sem_grid_pixels"][0] + shift[1]
e = b["reg"]["eds6_to_sem5"]; pxs, pxe = b["sem_px_um"], b["eds_px_um"]
off = reg["eds_registration"]["offset_eds_px"]
er = (e["sem5_extent_um"]["y"][0] - e["eds_map_extent_um"]["y"][0] + (ys + 0.5) * pxs) / pxe - 0.5 + off[0]
ec = (e["sem5_extent_um"]["x"][0] - e["eds_map_extent_um"]["x"][0] + (xs + 0.5) * pxs) / pxe - 0.5 + off[1]
B_, F, valid0 = AA.native_inputs(b, shift)
trace, retrace = b["afm_trace"].astype(float), b["afm"].astype(float)
valid0 &= np.isfinite(trace) & np.isfinite(retrace)
for k in F:
    valid0 &= np.isfinite(F[k])
fs = B_[-1]
PHI = AA.lag_features(F, K=8, step=2, extra=[fs - gaussian_filter(np.nan_to_num(fs), 8)])
TILE = int(round(2.0 / b["afm_px_um"]))
tiles = [(i, j) for i in range(0, Hn - TILE + 1, TILE) for j in range(0, Wd - TILE + 1, TILE)]


def run(R, seed=0):
    rng = np.random.default_rng(seed)
    A, B = ecc.split(Wn, 1.0 / R, rng)
    beta_fast = ecc.phase_decode(A, rng, J=0.35, pool="auto", mrf=True)["labels"]
    beta_full = ecc.phase_decode(B, rng, J=0.0, pool=1.0, mrf=False)["labels"]
    cu_fast = map_coordinates((~beta_fast).astype(float), [er, ec], order=0, cval=np.nan)
    cu_full = map_coordinates((~beta_full).astype(float), [er, ec], order=0, cval=np.nan)
    valid = valid0 & np.isfinite(cu_fast)
    dec, rows = AA.decode(trace, B_, None, valid, R, 0, "physics+rc+interp", PHI)
    fast = dec.copy()
    fast[rows] = trace[rows]

    def sq(img):
        f = gaussian_filter(np.where(valid, img, np.nanmean(img[valid])), 2.5)
        return AA.tile_rq(f, valid, TILE)

    def frac(img):
        out = []
        for i, j in tiles:
            m = valid[i:i + TILE, j:j + TILE]
            out.append(np.nanmean(img[i:i + TILE, j:j + TILE][m]) if m.mean() > 0.95 else np.nan)
        return np.array(out)

    sq_fast, sq_tr, sq_rt = sq(fast), sq(trace), sq(retrace)
    cf, cF = frac(cu_fast), frac(cu_full)
    ok = np.isfinite(sq_fast) & np.isfinite(sq_tr) & np.isfinite(sq_rt) & np.isfinite(cf) & np.isfinite(cF)

    def top5(sqv, cu):
        cand = np.where(ok & (cu >= 0.5))[0]
        return list(cand[np.argsort(-sqv[cand])][:5])

    rec, truth, replica = top5(sq_fast, cf), top5(sq_tr, cF), top5(sq_rt, cF)
    both = ok & (cF >= 0.5)
    return dict(speedup=R, tiles_scored=int(ok.sum()), cu_rich_tile_agreement=float(np.mean((cf[ok] >= 0.5) == (cF[ok] >= 0.5))),
                recommended=[dict(tile_um=[round(tiles[k][1] * b["afm_px_um"], 1), round(tiles[k][0] * b["afm_px_um"], 1)],
                                  cu_rich_fraction=round(float(cf[k]), 2), predicted_sq_nm=round(1e3 * float(sq_fast[k]), 1),
                                  full_scan_sq_nm=round(1e3 * float(sq_tr[k]), 1)) for k in rec],
                overlap_with_full=len(set(rec) & set(truth)) / 5, overlap_replica_vs_full=len(set(replica) & set(truth)) / 5,
                spearman_sq=float(spearmanr(sq_fast[both], sq_tr[both]).statistic),
                spearman_sq_replica=float(spearmanr(sq_rt[both], sq_tr[both]).statistic),
                afm_seconds=2.0 * len(rows), afm_full_seconds=2.0 * Hn, eds_dwell_fraction=1.0 / R)


RS = (2, 5, 10, 20, 30)
res = {R: run(R) for R in RS}
for R in RS:
    r = res[R]
    print("R=%2d: Cu-rich tiles agree %.2f | top-5 overlap with the full answer %.1f (the full scan's retrace: %.1f) | roughness rank r %.2f (retrace %.2f)" % (
        R, r["cu_rich_tile_agreement"], r["overlap_with_full"], r["overlap_replica_vs_full"], r["spearman_sq"], r["spearman_sq_replica"]))
print("recommended at 30x:", json.dumps(res[30]["recommended"]))
json.dump(dict(request=request, intent=intent, by_speedup=res), open(f"{ROOT}/results/task3_request.json", "w"), indent=1)
