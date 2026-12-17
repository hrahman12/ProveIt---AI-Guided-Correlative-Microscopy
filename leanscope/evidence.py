"""Evidence table: one row per feature, every number traced to a channel. Lean turns rows into verdicts.

z-scores are effect / noise floor, where the floor is measured from the data (trace vs retrace, matrix patches,
Poisson counts), never assumed. Lean receives integers in hundredths of sigma."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation
from . import xray as X

T_PRESENT, T_ABSENT = 3.0, 2.0          # sigma: >= 3 present, < 2 absent, in between ambiguous


def region_floor(field, mask_a, mask_b, n=200, seed=0):
    """Noise floor of median(field[A]) - median(field[B]) from random translations of the two masks."""
    rng = np.random.default_rng(seed)
    H, W = field.shape
    vals = []
    ya, xa = np.nonzero(mask_a)
    yb, xb = np.nonzero(mask_b)
    for _ in range(n):
        dy, dx = rng.integers(-H // 4, H // 4), rng.integers(-W // 4, W // 4)
        a = field[np.clip(ya + dy, 0, H - 1), np.clip(xa + dx, 0, W - 1)]
        b = field[np.clip(yb + dy, 0, H - 1), np.clip(xb + dx, 0, W - 1)]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) > 20 and len(b) > 20:
            vals.append(np.median(a) - np.median(b))
    return float(np.std(vals)) if len(vals) > 10 else np.nan


def brass_rows(R, A):
    rows = []
    inc = [f for f in R["features"] if f["kind"] == "inclusion/pit"][0]
    er = R["eds_registration"]
    # composition at the inclusion: Zn fraction change vs its Poisson sigma (25-pixel EDS window)
    zc = abs(er["inclusion_zn_fraction"] - er["matrix_zn_fraction"]) / inc["zn_sigma"]
    # relief: AFM depth vs the floor of a same-size region against its ring
    dark = A["dark"]
    ring = binary_dilation(dark, iterations=12) & ~binary_dilation(dark, iterations=3)
    fl = region_floor(A["afm"], dark & np.isfinite(A["afm"]), ring & np.isfinite(A["afm"])) * 1e3
    zr = abs(inc["depth_afm_nm"]) / fl
    rows.append(dict(sample="brass", id=inc["id"], kind="inclusion / pit", channels=["SE", "BSD sum", "BSD height", "AFM", "EDS cube"],
                     z_comp=zc, z_relief=zr, comp_testable=True, relief_testable=True,
                     facts=dict(depth_afm_nm=inc["depth_afm_nm"], depth_bsd_nm=inc["depth_bsd_nm"], area_um2=inc["area_um2"],
                                L_line_drop=er["inclusion_L_line_drop"], K_line_drop=er["inclusion_K_line_drop"],
                                zn_fraction=er["inclusion_zn_fraction"], zn_fraction_matrix=er["matrix_zn_fraction"])))
    ph = [f for f in R["features"] if f["kind"].startswith("two Cu-Zn")][0]
    beta = A["beta_sem"]
    good = np.isfinite(A["afm"]) & ~A["scratch_mask"] & ~(gaussian_filter(A["dark"].astype(float), 10) > 0.01)
    fl_rel = region_floor(A["afm"], good & beta, good & ~beta) * 1e3
    # composition between phases: per-pixel separation * sqrt(n pixels per phase in the EDS field) is huge; report the
    # conservative per-pixel separation, which already passes the threshold
    rows.append(dict(sample="brass", id=ph["id"], kind="alpha / beta phases", channels=["EDS cube (Cu K, Zn K)", "AFM", "BSD sum"],
                     z_comp=ph["separation_sigma_per_pixel"], z_relief=abs(ph["relief_beta_minus_alpha_nm"]) / fl_rel if fl_rel == fl_rel else 0.0,
                     comp_testable=True, relief_testable=True,
                     facts=dict(zn_alpha=ph["zn_fraction_alpha"], zn_beta=ph["zn_fraction_beta"], relief_nm=ph["relief_beta_minus_alpha_nm"],
                                relief_floor_nm=fl_rel, bsd_measured=ph["measured_bsd_sum_contrast"], bsd_predicted=ph["predicted_bsd_contrast"])))
    sc = [f for f in R["features"] if f["kind"] == "polishing scratches"][0]
    sm = A["scratch_mask"] & np.isfinite(A["afm"])
    nb = binary_dilation(A["scratch_mask"], iterations=4) & ~A["scratch_mask"] & np.isfinite(A["afm"])
    fl_s = region_floor(A["afm"], sm, nb) * 1e3
    rows.append(dict(sample="brass", id=sc["id"], kind="polishing scratches", channels=["SE", "BSD east-west", "AFM"],
                     z_comp=0.0, z_relief=abs(sc["median_depth_afm_nm"]) / fl_s if sc["median_depth_afm_nm"] else 0.0,
                     comp_testable=False, relief_testable=True,
                     facts=dict(count=sc["count"], total_length_um=sc["total_length_um"], depth_nm=sc["median_depth_afm_nm"], floor_nm=fl_s,
                                note="scratch width (~0.1 um) is far below the EDS pixel (0.44 um): composition not testable")))
    return rows


def polymer_rows(R):
    fl = R["noise_floor_1sigma"]
    rows = []
    for d in R["domains"]:
        zc = abs(d["bsd_rel"]) / fl["bsd_rel"]
        zr = abs(d["height_nm"]) / fl["height_nm"]
        zm = max(abs(d["stiffness_rel"]) / fl["stiffness_rel"], abs(d["adhesion_rel"]) / fl["adhesion_rel"])
        rows.append(dict(sample="polymer", id=d["id"], kind="domain", channels=["BSD sum", "FIRE topography", "FIRE stiffness", "FIRE adhesion", "SE 15 kV", "SE 7.5 kV"],
                         z_comp=zc, z_relief=zr, z_mech=zm, comp_testable=True, relief_testable=True,
                         facts=dict(d_eq_um=d["d_eq_um"], stiffness_rel=d["stiffness_rel"], adhesion_rel=d["adhesion_rel"], height_nm=d["height_nm"],
                                    bsd_rel=d["bsd_rel"], se15_rel=d["se15_rel"], se7_rel=d["se7_rel"], x_um=d["cx_um"], y_um=d["cy_um"],
                                    z_se15=abs(d["se15_rel"]) / fl["se15_rel"], z_se7=abs(d["se7_rel"]) / fl["se7_rel"])))
    return rows


def wire_rows(R, A):
    rel = R["relief"]
    core, mat = A["crop"]["core"], A["crop"]["mat"]
    fl = region_floor(A["crop"]["topo"], core, mat) * 1e3
    flp = region_floor(A["crop"]["phase"], core, mat)
    nb = A["A"]["nb"]
    fil = A["A"]["fil"]
    from skimage.filters import threshold_otsu
    zc = (np.median(nb[fil]) - np.median(nb[~fil])) / (np.std(nb[~fil]) + 1e-9)
    rows = [dict(sample="wire", id="wire-filaments-vs-matrix", kind="Nb3Sn filaments vs Cu matrix",
                 channels=["EDS Nb", "EDS Cu", "EDS Sn", "SE", "AFM topography", "AFM phase"],
                 z_comp=float(zc), z_relief=abs(rel["filament_minus_matrix_nm"]) / fl, z_mech=abs(rel["afm_phase_filament_minus_matrix_rad"]) / flp,
                 comp_testable=True, relief_testable=True,
                 facts=dict(relief_nm=rel["filament_minus_matrix_nm"], relief_floor_nm=fl, phase_rad=rel["afm_phase_filament_minus_matrix_rad"],
                            phase_floor_rad=flp, r_height_vs_Nb=rel["r_height_vs_Nb"]))]
    f = R["filaments"]
    rows.append(dict(sample="wire", id="wire-bridging", kind="bridged filaments (Nb without Cu between)", channels=["EDS Nb", "EDS Cu"],
                     z_comp=float(zc), z_relief=0.0, comp_testable=True, relief_testable=False,
                     facts=dict(filaments=f["count"], in_bridged_clusters=f["filaments_in_bridged_clusters"], largest_effective_d_um=f["largest_effective_diameter_um"],
                                single_filament_d_um=f["d_eq_um_median"])))
    return rows


def all_rows(results, arrays):
    rows = brass_rows(results["brass"], arrays["brass"]) + polymer_rows(results["polymer"]) + wire_rows(results["wire"], arrays["wire"])
    for r in rows:
        for k in ("z_comp", "z_relief", "z_mech"):
            if k in r:
                r[k] = float(r[k]) if np.isfinite(r[k]) else 0.0
    return rows
