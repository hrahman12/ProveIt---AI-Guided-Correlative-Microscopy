"""Brass: registration check, BSD -> height vs AFM, EDS phases and the inclusion, features with evidence."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, label, binary_opening, binary_closing, find_objects
from skimage.filters import sato, threshold_otsu
from skimage.measure import regionprops
from sklearn.mixture import GaussianMixture
from . import io, geometry as G, xray as X


def eds_to_sem_coords(b, shape=(1000, 1000), offset=(0.0, 0.0)):
    """SEM pixel -> EDS pixel. Saved scan coordinates (as the package's own resampling uses them), plus an optional
    translation in EDS pixels found by re-anchoring on the inclusion."""
    reg = b["reg"]["eds6_to_sem5"]
    ex, sx = reg["eds_map_extent_um"], reg["sem5_extent_um"]
    pxs, pxe = b["sem_px_um"], b["eds_px_um"]
    i, j = np.arange(shape[0]), np.arange(shape[1])
    row = (sx["y"][0] - ex["y"][0] + (i + 0.5) * pxs) / pxe - 0.5 + offset[0]
    col = (sx["x"][0] - ex["x"][0] + (j + 0.5) * pxs) / pxe - 0.5 + offset[1]
    return np.meshgrid(row, col, indexing="ij")


def run(out_dir=None, coarse_shift=None):
    b = io.brass()
    px = b["sem_px_um"]
    se = G.fill_nan(b["se"])
    R = {"sample": "brass", "pixel_um": {"sem": px, "afm": b["afm_px_um"], "eds": b["eds_px_um"]}}

    # ---------------- registration: the package's feature-anchored AFM->SEM overlay vs our refinement
    reg = G.refine_registration(b["afm_on_sem"], se, b["bsd"], coarse=coarse_shift, radius=3, step=1.0)
    dy, dx = reg["shift_px"]
    afm = G.apply_shift(b["afm_on_sem"], dy, dx)
    afm_tr = G.apply_shift(b["afm_trace_on_sem"], dy, dx)
    R["registration"] = dict(shift_px=[dy, dx], shift_um=[dy * px, dx * px], r_se_after=reg["r_se"],
                             r_slope_after=reg["r_slope"], r_se_provided=reg["r_se_provided"],
                             r_slope_provided=reg["r_slope_provided"])

    # ---------------- AFM repeatability: trace vs retrace (independent passes of the same lines)
    d = (b["afm"] - b["afm_trace"])
    d = d - gaussian_filter(d, 8)                       # keep pixel-scale repeatability, drop slow drift between passes
    noise_nm = float(np.nanstd(d) / np.sqrt(2) * 1e3)
    R["afm_noise_nm"] = noise_nm

    # ---------------- Task 2: geometry from BSD vs AFM
    ov = np.isfinite(afm)
    ovi = ov & (gaussian_filter(ov.astype(float), 6) > 0.999)
    L, Rh = G.halves_of(ovi)
    fs = b["fs_height"]
    afm_prov = b["afm_on_sem"]
    ovp = np.isfinite(afm_prov) & (gaussian_filter(np.isfinite(afm_prov).astype(float), 6) > 0.999)
    geo = {"saved_bsd_height_vs_afm_provided_overlay": G.pearson(G.detrend(fs, ovp), G.detrend(afm_prov, ovp), ovp),
           "saved_bsd_height_vs_afm_after_registration": G.pearson(G.detrend(fs, ovi), G.detrend(afm, ovi), ovi)}
    basis = G.height_basis(b["bsd"], px, smooth=2.0, leak=True)
    folds = []
    for tr, te in ((L, Rh), (Rh, L)):
        c0, h0, s_raw = G.fit_heights(basis, afm, tr, te)                 # quadrants only
        c1, h1, s_fuse = G.fit_heights(basis + [fs], afm, tr, te)         # quadrants + saved reconstruction
        c2, h2, s_fs = G.fit_heights([fs], afm, tr, te)                   # saved reconstruction, scaled
        folds.append(dict(quadrants_only=s_raw, saved_scaled=s_fs, fused=s_fuse))
    geo["cross_validated"] = folds
    cF, hF, _ = G.fit_heights(basis + [fs], afm, ovi, ovi)
    resid = (G.detrend(hF, ovi) - G.detrend(afm, ovi))[ovi]
    geo["fused_residual_nm"] = float(np.std(resid) * 1e3)
    ex_, ny_, s_ = G.quadrant_signals(b["bsd"], 2.0)
    gy, gx = np.gradient(gaussian_filter(np.nan_to_num(afm), 2.0))
    geo["detector_axes"] = {"r(BSD east-west, AFM d/dx)": G.pearson(ex_, gx, ovi), "r(BSD east-west, AFM d/dy)": G.pearson(ex_, gy, ovi),
                            "r(BSD north-south, AFM d/dx)": G.pearson(ny_, gx, ovi), "r(BSD north-south, AFM d/dy)": G.pearson(ny_, gy, ovi)}
    R["geometry"] = geo
    height_full = G.detrend(hF, np.ones_like(ovi))                         # BSD-derived height everywhere in the SEM frame (um)

    # ---------------- EDS: net line counts from the spectral cube, phases, the inclusion
    cube = np.asarray(b["eds_cube"], float)
    E = b["eds_energy"]
    cu, cu_e = X.line_counts(cube, E, "Cu Ka")
    zn, zn_e = X.line_counts(cube, E, "Zn Ka")
    tot = cube.sum(-1)
    fz = zn / (cu + zn)
    fz_err = np.sqrt((cu * zn_e) ** 2 + (zn * cu_e) ** 2) / (cu + zn) ** 2
    fzs = gaussian_filter(fz, 1.0)
    gm = GaussianMixture(2, random_state=0).fit(fzs.reshape(-1, 1))
    lab = gm.predict(fzs.reshape(-1, 1)).reshape(fz.shape)
    hi = int(np.argmax(gm.means_.ravel()))
    beta = lab == hi                                                        # Zn-richer phase
    alpha_f, beta_f = float(np.median(fz[~beta])), float(np.median(fz[beta]))
    phase_sep_sigma = float(abs(beta_f - alpha_f) / np.median(fz_err))
    # predicted BSD (backscatter) contrast between the two phases, if the K-line Zn fraction were the true atomic fraction
    e_a = X.eta_compound({"Cu": 1 - alpha_f, "Zn": alpha_f})
    e_b = X.eta_compound({"Cu": 1 - beta_f, "Zn": beta_f})
    R["eds"] = dict(zn_fraction_K_lines={"alpha_like_median": alpha_f, "beta_like_median": beta_f,
                                         "pixel_sigma_median": float(np.median(fz_err))},
                    phase_separation_sigma_per_pixel=phase_sep_sigma, beta_area_fraction=float(beta.mean()),
                    predicted_bsd_contrast_between_phases=float((e_b - e_a) / e_a),
                    note="K-line ratio Zn/(Cu+Zn) without standards: relative, not calibrated at.%")
    # re-anchor the EDS map on the inclusion: X-ray yield drops there (shadowing), most for the soft L lines
    cul, _ = X.line_counts(cube, E, "Cu La")
    znl, _ = X.line_counts(cube, E, "Zn La")
    Rr0, Cc0 = eds_to_sem_coords(b)
    S0 = gaussian_filter(G.fill_nan(b["fs_composition"]), 3)
    iy, ix = np.unravel_index(np.argmin(np.where(np.isfinite(S0), S0, np.inf)), S0.shape)
    pr, pc = float(Rr0[iy, ix]), float(Cc0[iy, ix])
    Ls = gaussian_filter(cul + znl, 1.0)
    rr = slice(max(0, int(pr) - 15), int(pr) + 16); cc = slice(max(0, int(pc) - 15), int(pc) + 16)
    a, c = np.unravel_index(np.argmin(Ls[rr, cc]), Ls[rr, cc].shape)
    er, ec = a + rr.start, c + cc.start
    off = (er - pr, ec - pc)
    Kt = gaussian_filter(cu + zn, 1.0)
    R["eds_registration"] = dict(saved_coordinates_predict_eds_px=[pr, pc], inclusion_found_at_eds_px=[float(er), float(ec)],
                                 offset_eds_px=[float(off[0]), float(off[1])], offset_um=[float(off[0] * b["eds_px_um"]), float(off[1] * b["eds_px_um"])],
                                 inclusion_L_line_drop=float(Ls[er, ec] / np.median(Ls)), inclusion_K_line_drop=float(Kt[er, ec] / np.median(Kt)),
                                 inclusion_zn_fraction=float(gaussian_filter(fz, 1.0)[er, ec]), matrix_zn_fraction=float(np.median(fz)))
    # map EDS phase labels and Zn fraction onto the SEM grid
    Rr, Cc = eds_to_sem_coords(b, offset=off)
    fz_sem = map_coordinates(fz, [Rr, Cc], order=1, mode="nearest")
    beta_sem = map_coordinates(beta.astype(float), [Rr, Cc], order=1, mode="nearest") > 0.5
    # measured BSD-sum contrast between phases (inside the SEM frame, away from the inclusion and scratches)
    S = G.fill_nan(b["fs_composition"])
    # ---------------- features on the SEM grid
    feats = []
    # (1) the inclusion: dark compact blob in SE and BSD sum
    sm = gaussian_filter(S, 3)
    dark = sm < np.percentile(sm, 0.8)
    dark = binary_opening(binary_closing(dark, iterations=3), iterations=2)
    labs, n = label(dark)
    props = sorted(regionprops(labs), key=lambda r: -r.area)
    noise_px = gaussian_filter(se, 1) - gaussian_filter(se, 4)
    for k, rp in enumerate(props[:3]):
        if rp.area < 200:
            continue
        m = labs == rp.label
        ring = (gaussian_filter(m.astype(float), 12) > 0.02) & ~(gaussian_filter(m.astype(float), 3) > 0.02)
        inside_afm = m & np.isfinite(afm)
        depth_afm = float(np.nanmedian(afm[ring & np.isfinite(afm)]) - np.nanmedian(afm[inside_afm])) if inside_afm.sum() > 50 else None
        depth_bsd = float(np.median(height_full[ring]) - np.median(height_full[m]))
        # EDS at the blob: map blob centroid into EDS pixels
        cy, cx = rp.centroid
        ei, ej = int(round(float(Rr[int(cy), int(cx)]))), int(round(float(Cc[int(cy), int(cx)])))
        win = (slice(max(0, ei - 2), ei + 3), slice(max(0, ej - 2), ej + 3))
        spec_in = cube[win].sum((0, 1)); spec_bg = np.median(cube.reshape(-1, cube.shape[-1]), 0) * spec_in.sum() / np.median(cube.sum(-1)) / 1.0
        ratios = {}
        for ln in ("C Ka", "O Ka", "Si Ka", "S Ka", "Pb Ma", "Fe Ka", "Cu La", "Zn La", "Cu Ka", "Zn Ka"):
            w = X.window(E, X.LINES[ln])
            ratios[ln] = float(spec_in[w].sum() / max(cube[..., w].mean((0, 1)).sum() * 25, 1e-9))
        feats.append(dict(id=f"brass-inclusion-{k + 1}", kind="inclusion/pit", area_um2=float(rp.area * px * px),
                          centroid_um=[float(cx * px), float(cy * px)], length_um=float(rp.axis_major_length * px),
                          depth_afm_nm=None if depth_afm is None else depth_afm * 1e3, depth_bsd_nm=depth_bsd * 1e3,
                          eds_window_ratio_vs_mean=ratios, zn_fraction=float(np.median(fz[win])),
                          zn_fraction_matrix=float(np.median(fz)), zn_sigma=float(np.median(fz_err[win]) / np.sqrt(25))))
    # (2) polishing scratches: ridge filter on SE
    rid = sato(gaussian_filter(se, 1.0), sigmas=[1.5, 3], black_ridges=True)
    thr = np.percentile(rid, 94)
    lines = binary_opening(rid > thr, iterations=1)
    ll, nl = label(lines)
    rps = [r for r in regionprops(ll) if r.axis_major_length * px > 2.0 and r.eccentricity > 0.97]
    scratch_mask = np.isin(ll, [r.label for r in rps])
    depth = []
    for r in rps:
        m = ll == r.label
        if (m & np.isfinite(afm)).sum() > 30:
            nb = (gaussian_filter(m.astype(float), 4) > 0.05) & ~m
            depth.append(float(np.nanmedian(afm[nb & np.isfinite(afm)]) - np.nanmedian(afm[m & np.isfinite(afm)])))
    feats.append(dict(id="brass-scratches", kind="polishing scratches", count=len(rps),
                      total_length_um=float(sum(r.axis_major_length for r in rps) * px),
                      median_depth_afm_nm=float(np.median(depth) * 1e3) if depth else None, n_with_afm=len(depth)))
    # (3) the two phases: relief across the phase boundary inside the AFM overlap
    good = np.isfinite(afm) & ~scratch_mask & ~(gaussian_filter(dark.astype(float), 10) > 0.01)
    relief = None
    if (good & beta_sem).sum() > 500 and (good & ~beta_sem).sum() > 500:
        relief = float((np.nanmedian(afm[good & beta_sem]) - np.nanmedian(afm[good & ~beta_sem])) * 1e3)
    bsd_c = float((np.median(S[good & beta_sem]) - np.median(S[good & ~beta_sem])) / np.median(S)) if relief is not None else None
    feats.append(dict(id="brass-phases", kind="two Cu-Zn phases (EDS)", zn_fraction_alpha=alpha_f, zn_fraction_beta=beta_f,
                      separation_sigma_per_pixel=phase_sep_sigma, beta_area_fraction_eds_field=float(beta.mean()),
                      beta_area_fraction_sem_field=float(beta_sem.mean()), relief_beta_minus_alpha_nm=relief,
                      measured_bsd_sum_contrast=bsd_c, predicted_bsd_contrast=float((e_b - e_a) / e_a)))
    R["features"] = feats
    arrays = dict(afm=afm, height_bsd=height_full, fs_height=fs, se=se, S=S, fz_sem=fz_sem, beta_sem=beta_sem,
                  scratch_mask=scratch_mask, dark=dark, fz=fz, fz_err=fz_err, beta=beta, cu=cu, zn=zn, tot=tot,
                  ovi=ovi, afm_provided=b["afm_on_sem"])
    if out_dir:
        json.dump(R, open(f"{out_dir}/brass.json", "w"), indent=1, default=float)
    return R, arrays
