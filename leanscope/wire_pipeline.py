"""Nb3Sn wire: where the AFM really is, filaments and their Sn, relief and phase contrast, the 700 um layout,
the spectral cubes of the Dec 15 supplement, and flux quanta per filament."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, label, binary_opening, binary_fill_holes, distance_transform_edt, zoom as ndzoom
from skimage.transform import resize
from skimage.measure import regionprops
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from . import io, geometry as G, xray as X

PHI0 = 2.067833848e-15      # Wb, flux quantum h/2e


def locate_afm(w):
    """Find the AFM field inside the 60 um SE/EDS field: scan size and position by normalised cross-correlation."""
    nb = gaussian_filter(w["eds60"]["Nb"], 1.5)
    se = gaussian_filter(resize(w["se60"], (1000, 1000), anti_aliasing=True), 1.0)
    refs = {"Nb": G.zscore(G.dog(nb, 1.0, 120)), "SE": G.zscore(G.dog(se, 1.0, 120))}
    out = {}
    for lab, img in (("afm_file_labelled_20um", w["afm20"]), ("afm_file_labelled_60um", w["afm_file60"])):
        best = None
        for fov in np.arange(18.0, 22.01, 0.5):
            n = int(round(fov / 0.06))
            t = G.zscore(G.dog(resize(img, (n, n), anti_aliasing=True), 1.0, 120 * n / 1000))
            (i, j), pk, p2 = G.locate(refs["Nb"], t)
            if best is None or pk > best[0]:
                best = (pk, p2, float(fov), i, j)
        n60 = 1000
        t60 = G.zscore(G.dog(resize(img, (n60, n60), anti_aliasing=True), 1.0, 120))
        r60 = G.pearson(t60, refs["Nb"], np.ones((1000, 1000), bool))
        (i2, j2), pk_se, _ = G.locate(refs["SE"], G.zscore(G.dog(resize(img, (int(round(best[2] / 0.06)),) * 2, anti_aliasing=True), 1.0, 40)))
        out[lab] = dict(best_fov_um=best[2], ncc_with_Nb=best[0], runner_up=best[1], top_left_um=[best[4] * 0.06, best[3] * 0.06],
                        ncc_with_SE=pk_se, r_if_60um_field=r60)
    m = w["meta"]["channels"]
    c20 = [c for c in m if c["file"].startswith("afm_topography_retrace_20um")][0]
    c60 = [c for c in m if c["file"].startswith("afm_topography_retrace_60um")][0]
    out["saved_nest_offset_um"] = [c20["region_origin_x_um"] - c60["region_origin_x_um"], c20["region_origin_y_um"] - c60["region_origin_y_um"]]
    out["r_between_the_two_afm_files"] = float(np.corrcoef(w["afm20"].ravel(), w["afm_file60"].ravel())[0, 1])
    return out


def filaments(w):
    """Filaments from the EDS Nb map (60 nm px), bundles (sub-elements) by closing the gaps inside them,
    bridging = filaments joined without Cu between them (they act magnetically as one larger filament)."""
    px = 0.06
    nb = gaussian_filter(w["eds60"]["Nb"], 1.0)
    sn = gaussian_filter(w["eds60"]["Sn"], 1.5)
    cu = gaussian_filter(w["eds60"]["Cu"], 1.0)
    ta = gaussian_filter(w["eds60"]["Ta"], 2.0)
    fil = nb > threshold_otsu(nb)
    fil = binary_fill_holes(binary_opening(fil, iterations=1))
    dist = distance_transform_edt(fil)
    lab_cc, ncc = label(fil)
    pk = peak_local_max(dist, min_distance=int(0.6 / px), labels=lab_cc, exclude_border=False)
    markers = np.zeros_like(dist, int)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    seg = watershed(-dist, markers, mask=fil)
    from scipy.ndimage import binary_closing
    bundles, nb_ = label(binary_closing(fil, iterations=int(0.5 / px)) & (gaussian_filter(fil.astype(float), 8) > 0.25))
    rows = []
    for r in regionprops(seg):
        if r.area * px * px < 0.15:
            continue
        m = seg == r.label
        cy, cx = int(r.centroid[0]), int(r.centroid[1])
        rows.append(dict(id=int(r.label), area_um2=float(r.area * px * px), d_eq_um=float(r.equivalent_diameter_area * px),
                         cy_um=float(r.centroid[0] * px), cx_um=float(r.centroid[1] * px), nb=float(nb[m].mean()), sn=float(sn[m].mean()),
                         cu=float(cu[m].mean()), sn_over_nb=float(sn[m].mean() / max(nb[m].mean(), 1e-6)),
                         cluster=int(lab_cc[cy, cx]), bundle=int(bundles[cy, cx])))
    clusters = []
    for r in regionprops(lab_cc):
        nf = int(np.sum([q["cluster"] == r.label for q in rows]))
        if nf:
            clusters.append(dict(cluster=int(r.label), area_um2=float(r.area * px * px), d_eff_um=float(r.equivalent_diameter_area * px), n_filaments=nf))
    bridged = [c for c in clusters if c["n_filaments"] >= 2]
    bstats = []
    for r in regionprops(bundles):
        nf = int(np.sum([q["bundle"] == r.label for q in rows]))
        if nf >= 3:
            bstats.append(dict(bundle=int(r.label), area_um2=float(r.area * px * px), d_eq_um=float(r.equivalent_diameter_area * px), n_filaments=nf,
                               sn_over_nb=float(np.median([q["sn_over_nb"] for q in rows if q["bundle"] == r.label]))))
    return rows, clusters, bridged, dict(seg=seg, fil=fil, nb=nb, sn=sn, cu=cu, ta=ta, se=resize(w["se60"], (1000, 1000), anti_aliasing=True),
                                         px=px, cc=lab_cc, bundles=bundles, bstats=bstats)


def overview(w):
    """700 um field: matrix/stabiliser, sub-elements, polishing residue."""
    E = {k: gaussian_filter(v, 1.5) for k, v in w["eds700"].items()}
    se = w["se700"]
    px = w["px700_um"]
    wire = gaussian_filter((E["Cu"] + E["Nb"] + E["Sn"]) > 0.05, 3) > 0.5
    wire = binary_fill_holes(wire)
    nbr = (E["Nb"] > threshold_otsu(E["Nb"][wire])) & wire
    nbr_s = gaussian_filter(nbr.astype(float), 4) > 0.3
    core = binary_fill_holes(gaussian_filter(nbr.astype(float), 6) > 0.3)
    nbc = gaussian_filter(w["eds700"]["Nb"], 2.0)
    blobs = (nbc > threshold_otsu(nbc[core])) & core
    dist = distance_transform_edt(blobs)
    pk = peak_local_max(dist, min_distance=7, labels=label(blobs)[0], exclude_border=False)
    mk = np.zeros_like(dist, int); mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    subs = watershed(-dist, mk, mask=blobs)
    sizes = [r.area * px * px for r in regionprops(subs) if 40 < r.area * px * px < 600]
    cu_only = wire & ~nbr_s
    res = dict(wire_area_mm2=float(wire.sum() * px * px * 1e-6), wire_eq_diameter_um=float(2 * np.sqrt(wire.sum() * px * px / np.pi)),
               subelement_count=len(sizes), subelement_area_um2_median=float(np.median(sizes)) if sizes else None,
               non_cu_fraction=float(nbr_s[wire].mean()), cu_fraction=float(cu_only[wire].mean()))
    # polishing residue / contamination: Al, Si, O signal inside vs outside the wire
    for el in ("Al", "Si", "O", "C", "N"):
        v = w["eds700"][el]
        res[f"{el}_inside_wire_mean"] = float(v[wire].mean())
        res[f"{el}_outside_wire_mean"] = float(v[~wire].mean())
    return res, dict(wire=wire, subs=subs, nbr=nbr_s, E=E, se=se)


def supplement_cube(path, lines=("Cu Ka", "Nb La", "Sn La", "Ta Ma", "Si Ka", "Ti Ka", "O Ka", "C Ka", "Al Ka"), extra_ta=True):
    """Element maps from a supplement cube (spectra.npz), including Ta, which has no stored map."""
    z = np.load(path)
    cube = z["spectra"]
    Ef = path.parent / "energy_nominal_eV.npy"
    E = np.load(Ef).astype(float)
    maps = {}
    for ln in lines:
        maps[ln] = X.line_counts(cube, E, ln)[0]
    if extra_ta:                                             # Ta L-beta 9.343 keV is clear of Cu K-alpha
        X.LINES.setdefault("Ta Lb", 9.343)
        maps["Ta Lb"] = X.line_counts(cube, E, "Ta Lb")[0]
    tot = cube.sum((0, 1))
    del cube
    return maps, E, tot


def run(out_dir=None, do_supplement=True):
    w = io.wire()
    R = {"sample": "wire"}
    R["afm_location"] = locate_afm(w)
    rows, clusters, bridged, A = filaments(w)
    d = np.array([r["d_eq_um"] for r in rows])
    son = np.array([r["sn_over_nb"] for r in rows])
    R["bundles"] = dict(count_complete_or_partial=len(A["bstats"]), filaments_per_bundle_median=float(np.median([b["n_filaments"] for b in A["bstats"]])) if A["bstats"] else None,
                        bundle_d_eq_um_median=float(np.median([b["d_eq_um"] for b in A["bstats"]])) if A["bstats"] else None,
                        sn_over_nb_spread_between_bundles=float(np.std([b["sn_over_nb"] for b in A["bstats"]]) / np.mean([b["sn_over_nb"] for b in A["bstats"]])) if A["bstats"] else None)
    R["filaments"] = dict(count=len(rows), d_eq_um_median=float(np.median(d)), d_eq_um_p10=float(np.percentile(d, 10)),
                          d_eq_um_p90=float(np.percentile(d, 90)), clusters=len(clusters), bridged_clusters=len(bridged),
                          filaments_in_bridged_clusters=int(sum(c["n_filaments"] for c in bridged)),
                          largest_effective_diameter_um=float(max(c["d_eff_um"] for c in clusters)) if clusters else None,
                          sn_over_nb_median=float(np.median(son)), sn_over_nb_p10=float(np.percentile(son, 10)),
                          sn_over_nb_p90=float(np.percentile(son, 90)))
    # flux quanta per filament at a typical magnet field (12 T): N = B*A/Phi0  (only Phi0 is a constant)
    a = np.array([r["area_um2"] for r in rows]) * 1e-12
    R["flux_quanta_per_filament_at_12T"] = dict(median=float(np.median(12.0 * a / PHI0)), p90=float(np.percentile(12.0 * a / PHI0, 90)))
    R["vortex_spacing_nm_at_12T"] = float(1.075 * np.sqrt(PHI0 / 12.0) * 1e9)
    # Sn gradient inside a sub-element: filaments near the cluster/bundle edge vs centre
    # (distance of each filament to the nearest Cu-rich matrix pixel, from the Cu map)
    cu_mask = A["cu"] > threshold_otsu(A["cu"])
    dist_cu = distance_transform_edt(~cu_mask) * A["px"]
    for r in rows:
        r["dist_to_cu_um"] = float(dist_cu[int(r["cy_um"] / A["px"]), int(r["cx_um"] / A["px"])])
    dd = np.array([r["dist_to_cu_um"] for r in rows])
    if len(rows) > 20:
        R["filaments"]["r_sn_over_nb_vs_distance_to_cu"] = float(np.corrcoef(dd, son)[0, 1])
    # relief and AFM phase contrast filament vs matrix inside the AFM field
    loc = R["afm_location"]["afm_file_labelled_20um"]
    fov = loc["best_fov_um"]
    x0, y0 = loc["top_left_um"]
    n = int(round(fov / A["px"]))
    r0, c0 = int(round(y0 / A["px"])), int(round(x0 / A["px"]))
    fil_crop = A["fil"][r0:r0 + n, c0:c0 + n]
    nb_crop = A["nb"][r0:r0 + n, c0:c0 + n]
    topo = resize(w["afm20"], fil_crop.shape, anti_aliasing=True)
    phase = resize(w["phase20"], fil_crop.shape, anti_aliasing=True)
    tlev = G.detrend(topo, np.ones_like(fil_crop, bool), 2)
    core = binary_opening(fil_crop, iterations=3)
    mat = binary_opening(~fil_crop, iterations=3)
    d_tr = (w["afm20"] - w["afm_file60"])
    R["relief"] = dict(filament_minus_matrix_nm=float((np.median(tlev[core]) - np.median(tlev[mat])) * 1e3),
                       r_height_vs_Nb=G.pearson(tlev, nb_crop, np.ones_like(core)),
                       afm_phase_filament_minus_matrix_rad=float(np.median(phase[core]) - np.median(phase[mat])),
                       afm_phase_noise_rad=float(np.std(phase - gaussian_filter(phase, 3))),
                       height_noise_nm=float(np.std(tlev - gaussian_filter(tlev, 2)) * 1e3))
    ov, B = overview(w)
    R["overview_700um"] = ov
    if do_supplement:
        sup = {}
        for ring in ("ring1_200um", "ring2_440um"):
            p = io.DATA / "Wire_EDS_Supplement_20261215" / ring / "spectra.npz"
            if p.exists():
                maps, E, tot = supplement_cube(p)
                nbm = maps["Nb La"]
                fil = gaussian_filter(nbm, 1) > np.percentile(nbm, 60)
                sup[ring] = dict(shape=list(maps["Nb La"].shape),
                                 ta_lb_counts_total=float(maps["Ta Lb"].sum()),
                                 ta_lb_in_filament_region=float(maps["Ta Lb"][fil].mean()), ta_lb_outside=float(maps["Ta Lb"][~fil].mean()),
                                 ti_ka_in_filament_region=float(maps["Ti Ka"][fil].mean()), ti_ka_outside=float(maps["Ti Ka"][~fil].mean()),
                                 sn_over_nb_filament_region=float(maps["Sn La"][fil].sum() / max(maps["Nb La"][fil].sum(), 1)),
                                 si_vs_ta_overlap_note="Ta M-alpha 1.71 keV overlaps Si K-alpha 1.74 keV; Ta L-beta 9.34 keV used instead")
                A[f"sup_{ring}"] = maps
        R["supplement"] = sup
    R["filament_table_head"] = rows[:5]
    if out_dir:
        json.dump(R, open(f"{out_dir}/wire.json", "w"), indent=1, default=float)
    return R, dict(rows=rows, clusters=clusters, A=A, B=B, crop=dict(r0=r0, c0=c0, n=n, topo=tlev, phase=phase, core=core, mat=mat))
