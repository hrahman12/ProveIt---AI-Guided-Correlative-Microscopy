"""PS/LDPE polymer: where AFM and FIRE really sit, BSD height vs two independent topographies, domains with
stiffness/adhesion/relief/BSD/SE(7.5 vs 15 kV)/EDS evidence, and the broad area as a second scale."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, label, binary_opening, binary_fill_holes, map_coordinates, binary_dilation
from skimage.transform import resize
from skimage.measure import regionprops
from skimage.filters import threshold_otsu
from . import io, geometry as G, xray as X


def place(p, img, px_img, ref, name):
    n = int(round(img.shape[0] * px_img / p["sem_px_um"]))
    t = G.zscore(G.dog(resize(G.fill_nan(img), (n, n), anti_aliasing=True), 1.0, 10.0))
    (i, j), pk, p2 = G.locate(G.zscore(G.dog(G.fill_nan(ref), 1.0, 10.0)), t)
    return dict(channel=name, top_left_px=[int(i), int(j)], top_left_um=[i * p["sem_px_um"], j * p["sem_px_um"]], ncc=pk, runner_up=p2, size_px=n)


def run(out_dir=None):
    p = io.polymer()
    px = p["sem_px_um"]
    R = {"sample": "polymer", "pixel_um": {"sem": px, "afm": p["afm_px_um"], "eds": p["eds_px_um"]}}
    # ---------------- registration of AFM and FIRE inside the SEM/BSD field
    pl = {"afm_topography": place(p, p["afm"], p["afm_px_um"], p["fs_height"], "AFM topography vs saved BSD height"),
          "fire_topography": place(p, p["fire_topo"], p["afm_px_um"], p["fs_height"], "FIRE topography vs saved BSD height"),
          "fire_stiffness": place(p, p["stiffness"], p["afm_px_um"], p["fs_composition"], "FIRE stiffness vs BSD composition"),
          "fire_adhesion": place(p, p["adhesion"], p["afm_px_um"], p["fs_composition"], "FIRE adhesion vs BSD composition")}
    off = p["afm_nominal_offset_um"]
    pl["nominal_offset_um_from_saved_coordinates"] = list(off)
    R["registration"] = pl
    tl = pl["fire_topography"]["top_left_px"]
    n = pl["fire_topography"]["size_px"]
    ta = pl["afm_topography"]["top_left_px"]
    # put every AFM/FIRE channel on the SEM grid (NaN outside)
    def on_sem(img, tlx):
        out = np.full((1000, 1000), np.nan)
        r = resize(G.fill_nan(img), (n, n), anti_aliasing=True)
        r0, c0 = tlx
        out[r0:r0 + n, c0:c0 + n] = r[:max(0, min(n, 1000 - r0)), :max(0, min(n, 1000 - c0))]
        return out
    afm = on_sem(p["afm"], ta)
    fire_topo = on_sem(p["fire_topo"], tl)
    stiff = on_sem(p["stiffness"], pl["fire_stiffness"]["top_left_px"])
    adh = on_sem(p["adhesion"], pl["fire_stiffness"]["top_left_px"])
    # repeatability: trace vs retrace
    R["repeatability"] = dict(afm_height_nm=float(np.std(G.fill_nan(p["afm"]) - G.fill_nan(p["afm_trace"]) - gaussian_filter(G.fill_nan(p["afm"]) - G.fill_nan(p["afm_trace"]), 8)) / np.sqrt(2) * 1e3),
                              stiffness_rel=float(np.std(p["stiffness"] - p["stiffness_trace"]) / np.sqrt(2) / np.median(p["stiffness"])),
                              adhesion_rel=float(np.std(p["adhesion"] - p["adhesion_trace"]) / np.sqrt(2) / np.median(p["adhesion"])))
    # ---------------- Task 2: BSD -> height, against two independent topographies (AFM and FIRE)
    geo = {}
    for nm, topo in (("afm", afm), ("fire", fire_topo)):
        ov = np.isfinite(topo)
        ovi = ov & (gaussian_filter(ov.astype(float), 6) > 0.999)
        L, Rh = G.halves_of(ovi)
        basis = G.height_basis(p["bsd"], px, smooth=2.0, leak=True)
        folds = []
        for tr, te in ((L, Rh), (Rh, L)):
            _, _, s_raw = G.fit_heights(basis, topo, tr, te)
            _, _, s_fs = G.fit_heights([G.fill_nan(p["fs_height"])], topo, tr, te)
            _, _, s_fu = G.fit_heights(basis + [G.fill_nan(p["fs_height"])], topo, tr, te)
            folds.append(dict(quadrants_only=s_raw, saved_scaled=s_fs, fused=s_fu))
        geo[nm] = folds
    both = np.isfinite(afm) & np.isfinite(fire_topo)
    bi = both & (gaussian_filter(both.astype(float), 6) > 0.999)
    geo["afm_vs_fire_topography_r"] = G.pearson(G.detrend(afm, bi), G.detrend(fire_topo, bi), bi)
    R["geometry"] = geo
    # ---------------- domains (segment on FIRE stiffness: two phases differ most in mechanics)
    sm = gaussian_filter(G.fill_nan(p["stiffness"]), 1.5)
    thr = threshold_otsu(sm)
    soft = binary_fill_holes(binary_opening(sm < thr, iterations=2))
    lab, nd = label(soft)
    # native FIRE grid -> SEM grid mapping for each domain
    s_fire = p["afm_px_um"]
    r0, c0 = pl["fire_stiffness"]["top_left_px"]
    scale = s_fire / px
    S = G.fill_nan(p["fs_composition"])
    se15, se7 = G.fill_nan(p["se"]), G.fill_nan(p["se_7p5"])
    topo_n = G.fill_nan(p["fire_topo"])
    topo_lev = G.detrend(topo_n, np.ones_like(topo_n, bool), 2)
    stiff_n, adh_n = G.fill_nan(p["stiffness"]), G.fill_nan(p["adhesion"])
    matrix = ~binary_dilation(soft, iterations=4)
    med = lambda a, m: float(np.median(a[m]))
    mS = lambda img, m: med(img, m)
    doms = []
    for rp in regionprops(lab):
        if rp.area < 30:
            continue
        m = lab == rp.label
        ring = binary_dilation(m, iterations=6) & ~binary_dilation(m, iterations=2) & matrix
        if ring.sum() < 20:
            continue
        yy, xx = np.nonzero(m)
        ys, xs = r0 + yy * scale, c0 + xx * scale
        ry, rx = np.nonzero(ring)
        rys, rxs = r0 + ry * scale, c0 + rx * scale
        def samp(img, Y, Xx):
            return map_coordinates(img, [Y, Xx], order=1, mode="nearest")
        d = dict(id=f"polymer-domain-{len(doms) + 1}", area_um2=float(rp.area * s_fire ** 2), d_eq_um=float(rp.equivalent_diameter_area * s_fire),
                 cx_um=float((c0 + rp.centroid[1] * scale) * px), cy_um=float((r0 + rp.centroid[0] * scale) * px),
                 stiffness_rel=float(np.median(stiff_n[m]) / np.median(stiff_n[ring]) - 1),
                 adhesion_rel=float(np.median(adh_n[m]) / np.median(adh_n[ring]) - 1),
                 height_nm=float((np.median(topo_lev[m]) - np.median(topo_lev[ring])) * 1e3),
                 bsd_rel=float(np.median(samp(S, ys, xs)) / np.median(samp(S, rys, rxs)) - 1),
                 se15_rel=float(np.median(samp(se15, ys, xs)) / np.median(samp(se15, rys, rxs)) - 1),
                 se7_rel=float(np.median(samp(se7, ys, xs)) / np.median(samp(se7, rys, rxs)) - 1))
        doms.append(d)
    R["domains"] = doms
    # per-domain noise floors (from the matrix): relative std of matrix pixels / sqrt(n_eff) is too optimistic; use
    # the spread of the same statistic over random matrix patches of the median domain size
    rng = np.random.default_rng(0)
    med_area = int(np.median([rp.area for rp in regionprops(lab)])) if nd else 50
    rr = max(2, int(np.sqrt(med_area / np.pi)))
    floors = {k: [] for k in ("stiffness_rel", "adhesion_rel", "height_nm", "bsd_rel", "se15_rel", "se7_rel")}
    H, W = stiff_n.shape
    for _ in range(200):
        cy, cx = rng.integers(rr + 8, H - rr - 8), rng.integers(rr + 8, W - rr - 8)
        yy, xx = np.ogrid[:H, :W]
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= rr * rr
        if (m & ~matrix).any():
            continue
        ring = binary_dilation(m, iterations=6) & ~binary_dilation(m, iterations=2) & matrix
        ys, xs = r0 + np.nonzero(m)[0] * scale, c0 + np.nonzero(m)[1] * scale
        rys, rxs = r0 + np.nonzero(ring)[0] * scale, c0 + np.nonzero(ring)[1] * scale
        floors["stiffness_rel"].append(np.median(stiff_n[m]) / np.median(stiff_n[ring]) - 1)
        floors["adhesion_rel"].append(np.median(adh_n[m]) / np.median(adh_n[ring]) - 1)
        floors["height_nm"].append((np.median(topo_lev[m]) - np.median(topo_lev[ring])) * 1e3)
        floors["bsd_rel"].append(np.median(map_coordinates(S, [ys, xs], order=1)) / np.median(map_coordinates(S, [rys, rxs], order=1)) - 1)
        floors["se15_rel"].append(np.median(map_coordinates(se15, [ys, xs], order=1)) / np.median(map_coordinates(se15, [rys, rxs], order=1)) - 1)
        floors["se7_rel"].append(np.median(map_coordinates(se7, [ys, xs], order=1)) / np.median(map_coordinates(se7, [rys, rxs], order=1)) - 1)
    R["noise_floor_1sigma"] = {k: float(np.std(v)) for k, v in floors.items() if len(v) > 10}
    # ---------------- EDS: the cube sees the Si substrate through the film
    cube = np.asarray(p["eds_cube"], float)
    E = p["eds_energy"]
    si, si_e = X.line_counts(cube, E, "Si Ka")
    tot = cube.sum(-1)
    R["eds"] = dict(si_ka_counts_median=float(np.median(si)), si_relative_sigma_pixel=float(np.median(si_e / np.maximum(si, 1))),
                    si_relative_spread=float(np.std(gaussian_filter(si, 1)) / np.mean(si)),
                    note="Polymer EDS is dominated by the Si substrate (Si K-alpha 1.74 keV and its 3.48 keV pile-up); C K-alpha is not resolved")
    # Si signal per domain type (EDS px 0.444 um: only domains larger than ~1 um are resolved)
    pxe = p["eds_px_um"]
    si_s = gaussian_filter(si, 0.7)
    for d in doms:
        ey, ex = d["cy_um"] / pxe, d["cx_um"] / pxe
        d["eds_si_rel"] = float(map_coordinates(si_s, [[ey], [ex]], order=1)[0] / np.median(si_s) - 1) if d["d_eq_um"] > 1.0 else None
    # ---------------- broad area: a second scale (domain statistics)
    try:
        bdir = p["dir"] / "broad_area" / "SEM_BSD_AFM"
        bst = io.ld(bdir / "fire_stiffness_retrace.tif")
        bsm = gaussian_filter(G.fill_nan(bst), 1.5)
        bsoft = binary_fill_holes(binary_opening(bsm < threshold_otsu(bsm), iterations=2))
        bl, bn = label(bsoft)
        reg_b = json.load(open(p["dir"] / "metadata" / "registration_and_limitations.json"))
        bw = reg_b.get("broad_area_assessment", {}).get("afm_region", {}).get("regionWidth")
        bpx = (bw / 500.0) if bw else None
        areas = [r.area for r in regionprops(bl) if r.area >= 30]
        R["broad_area"] = dict(domains=len(areas), afm_width_um=bw,
                               d_eq_um_median=float(np.median([2 * np.sqrt(a / np.pi) * bpx for a in areas])) if bpx else None,
                               soft_area_fraction=float(bsoft.mean()))
    except Exception as e:
        R["broad_area"] = dict(error=str(e))
    R["fine_area_soft_fraction"] = float(soft.mean())
    if out_dir:
        json.dump(R, open(f"{out_dir}/polymer.json", "w"), indent=1, default=float)
    return R, dict(afm=afm, fire_topo=fire_topo, stiff=stiff, adh=adh, soft=soft, lab=lab, S=S, se15=se15, se7=se7, si=si,
                   stiff_native=stiff_n, adh_native=adh_n, topo_native=topo_lev, placement=pl)
