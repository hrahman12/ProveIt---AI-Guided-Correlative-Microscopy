"""Transfer (task 4): the same decoder, unchanged, on the Nb3Sn wire's EDS ring scans (no BSD on this sample).
Two phases: Nb3Sn sub-elements vs the Cu matrix, from Cu L, Nb L, Cu K, Sn L window counts. Same splits, same bars."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys, json, numpy as np
sys.path.insert(0, str(ROOT))
from leanscope import ecc, io
from scipy.ndimage import label, binary_erosion
S = str(io.DATA) + "/Wire_EDS_Supplement_20261215/"
out = {}
for ring, px in (("ring1_200um", 0.5), ("ring2_440um", 1.1)):
    cube = np.load(S + ring + "/spectra.npz")["spectra"]
    E = np.load(S + ring + "/energy_nominal_eV.npy") / 1000.0
    def win(e):
        hw = 0.5 * (0.06 + 0.012 * e); return (E > e - hw) & (E < e + hw)
    Wn = np.stack([cube[..., win(e)].sum(-1) for e in (0.930, 2.166, 8.048, 3.444)], -1).astype(np.int64)
    print(ring, cube.shape, "window counts/pixel %.1f (Cu L %.1f, Nb L %.1f, Cu K %.1f, Sn L %.1f)" % ((Wn.sum(-1).mean(),) + tuple(Wn.reshape(-1, 4).mean(0))))
    REF = lambda X, rng: ecc.phase_decode(X, rng, J=0.0, pool=1.0, mrf=False)["labels"]
    EC = lambda X, rng: ecc.phase_decode(X, rng, J=0.35, pool="auto", mrf=True)
    def n_elements(lab):
        L, n = label(binary_erosion(lab, iterations=1)); sizes = np.bincount(L.ravel())[1:]
        return int((sizes >= 4).sum())
    def sn_nb(n, lab, er):
        m = binary_erosion(lab, iterations=er); return float(n[m][:, 3].sum() / max(n[m][:, 1].sum(), 1))
    band = []
    for s in range(4):
        rng = np.random.default_rng(100 + s); A, B = ecc.replicas(Wn, 0.5, rng)
        la, lb = REF(A, rng), REF(B, rng)
        band.append((np.mean(la != lb), ecc.interior_error(la, lb)[0], abs(n_elements(la) - n_elements(lb)), abs(la.mean() - lb.mean())))
    band = np.mean(band, 0)
    print("  bar (two half-dwell analyst maps): disagree %.4f interior %.4f, element count diff %.1f, area fraction diff %.4f" % tuple(band))
    res = {"band": dict(disagree=band[0], interior=band[1], count_diff=band[2], area_diff=band[3]), "curve": {}}
    for R in (2, 5, 10, 20, 30, 50, 100):
        rows = []
        for s in range(4):
            rng = np.random.default_rng(s)
            A, B = ecc.split(Wn, 1.0 / R, rng)
            d = EC(A, rng); ref = REF(B, rng)
            er = max(1, int(np.ceil(2 * d["pool_sigma"])))
            A1, A2 = ecc.split(A, 0.5, rng)
            l1 = EC(A1, rng)["labels"]; l2 = EC(A2, rng)["labels"]
            snA = 0.5 * (sn_nb(A2, l1, er) + sn_nb(A1, l2, er))
            rows.append(dict(d=np.mean(d["labels"] != ref), interior=ecc.interior_error(d["labels"], ref)[0],
                             boundary_um=ecc.boundary_distance(d["labels"], ref, px), area=d["labels"].mean(), area_ref=ref.mean(),
                             count=n_elements(d["labels"]), count_ref=n_elements(ref), sn_nb=snA, sn_nb_ref=sn_nb(B, ref, 1), pool_um=d["pool_sigma"] * px))
        a = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        res["curve"][R] = a
        print("  R=%3d disagree %.3f interior %.4f boundary %.2f um | area %.3f vs %.3f | sub-elements %.0f vs %.0f | Sn/Nb %.3f vs %.3f | pooling %.2f um" % (
            R, a["d"], a["interior"], a["boundary_um"], a["area"], a["area_ref"], a["count"], a["count_ref"], a["sn_nb"], a["sn_nb_ref"], a["pool_um"]))
    out[ring] = res
json.dump(out, open(f"{ROOT}/results/eds_acceleration_wire.json", "w"), indent=1, default=float)
