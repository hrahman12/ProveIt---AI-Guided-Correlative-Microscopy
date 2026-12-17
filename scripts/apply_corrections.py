#!/usr/bin/env python3
"""Apply the seven corrections to a local copy of the FusionScope challenge package, and check each one against the data.

Every correction value is read from results/*.json, where the pipelines derived it from the data; nothing is typed in by
hand. Corrected copies go to data/corrected/ (git-ignored, because the package is not redistributed). Each check is
measured twice, once with the package's own metadata and once with the corrected metadata. The numbers go to
results/corrections_check.json and the script exits 1 if any correction fails to improve its check.

    python scripts/apply_corrections.py
"""
import copy, json, shutil, sys
from pathlib import Path

import h5py
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.transform import resize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leanscope import io, geometry as G, xray as X                      # noqa: E402
from leanscope.brass_pipeline import eds_to_sem_coords                  # noqa: E402

RES, OUT = ROOT / "results", ROOT / "data" / "corrected"
# Lines the polymer label check needs beyond leanscope.xray (keV, standard tabulated energies)
X.LINES.update({"Ne Ka": 0.849, "Sc Ka": 4.090, "Ga Ka": 9.252, "Rh La": 2.697, "Pd La": 2.839, "Xe La": 4.110, "Cs La": 4.286})
SYMBOL = {7: "N", 8: "O", 10: "Ne", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 21: "Sc", 22: "Ti", 26: "Fe",
          27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 45: "Rh", 46: "Pd", 54: "Xe", 55: "Cs"}
NOTE = "Corrected by ProveIt (MIC Hackathon 3, challenge 1.22); see results/package_corrections.json"
patches, checks = [], []


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def patch(n, sample, file, field, old, new, evidence):
    patches.append(dict(n=n, sample=sample, file=file, field=field, package_value=old, corrected_value=new, evidence=evidence))


def check(n, what, metric, before, after, passed):
    checks.append(dict(n=n, what=what, metric=metric, package=before, corrected=after, passed=bool(passed)))


def corr(a, b, mask=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b) if mask is None else mask & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def plane(a):
    """Remove a least-squares plane (standard AFM levelling)."""
    a = np.asarray(a, float)
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    A, v = np.c_[np.ones(a.size), yy.ravel(), xx.ravel()], a.ravel()
    m = np.isfinite(v)
    return a - (A @ np.linalg.lstsq(A[m], v[m], rcond=None)[0]).reshape(a.shape)


def line(sym):
    return f"{sym} La" if sym in ("Rh", "Pd", "Xe", "Cs") else f"{sym} Ka"


# ------------------------------------------------------------------------------------------------ brass: corrections 1, 2
def brass():
    b, R = io.brass(), json.load(open(RES / "brass.json"))
    px, reg, d = b["sem_px_um"], copy.deepcopy(b["reg"]), OUT / "brass"
    d.mkdir(parents=True, exist_ok=True)

    # 1. AFM -> SEM overlay: the provided feature-aligned AFM, shifted by the translation the data give
    dy, dx = R["registration"]["shift_px"]
    afm_c = G.apply_shift(b["afm_on_sem"], dy, dx)
    np.save(d / "afm_height_retrace_processed_aligned_to_sem_corrected.npy", afm_c.astype(np.float32))
    np.save(d / "afm_height_trace_processed_aligned_to_sem_corrected.npy", G.apply_shift(b["afm_trace_on_sem"], dy, dx).astype(np.float32))
    reg["afm_to_sem"]["proveit_correction"] = dict(extra_translation_sem_px_yx=[dy, dx], extra_translation_um_yx=[dy * px, dx * px], note=NOTE)
    patch(1, "brass", "SEM_BSD_AFM/afm_height_*_feature_aligned_to_sem.npy", "AFM-to-SEM overlay", "as provided",
          f"shifted by ({dy * px:+.2f}, {dx * px:+.2f}) um (y, x)", "BSD slopes and SE vs AFM slopes (two copies of the same surface)")
    fs = b["fs_height"]

    def r_overlay(a):
        ov = np.isfinite(a) & (gaussian_filter(np.isfinite(a).astype(float), 6) > 0.999)
        return G.pearson(G.detrend(fs, ov), G.detrend(a, ov), ov)
    r0, r1 = r_overlay(b["afm_on_sem"]), r_overlay(afm_c)
    check(1, "Brass AFM overlay", "r(package's shape-from-shading height, AFM height)", r0, r1, r1 > 0.9 and r1 - r0 > 0.5)

    # 2. EDS map position: move the saved EDS extent by the offset the K/L parity check finds
    oy, ox = R["eds_registration"]["offset_um"]
    ex = reg["eds6_to_sem5"]["eds_map_extent_um"]
    old = copy.deepcopy(ex)
    ex["y"], ex["x"] = [v - oy for v in ex["y"]], [v - ox for v in ex["x"]]
    reg["eds6_to_sem5"]["proveit_correction"] = dict(eds_extent_moved_um_yx=[-oy, -ox], note=NOTE)
    patch(2, "brass", "metadata/cross_modal_registration.json", "eds6_to_sem5.eds_map_extent_um", old, copy.deepcopy(ex),
          "K-line vs L-line ratio at the pit (topography parity check)")
    save_json(reg, d / "cross_modal_registration.json")

    cube, En = np.asarray(b["eds_cube"], float), b["eds_energy"]
    cu, _ = X.line_counts(cube, En, "Cu Ka")
    zn, _ = X.line_counts(cube, En, "Zn Ka")
    cul, _ = X.line_counts(cube, En, "Cu La")
    znl, _ = X.line_counts(cube, En, "Zn La")
    fz = gaussian_filter(zn, 1.0) / np.maximum(gaussian_filter(cu + zn, 1.0), 1e-9)
    Ls = gaussian_filter(cul + znl, 1.0)
    S = gaussian_filter(G.fill_nan(b["fs_composition"]), 8)
    iy, ix = np.unravel_index(np.argmin(np.where(np.isfinite(S), gaussian_filter(G.fill_nan(b["fs_composition"]), 3), np.inf)), S.shape)
    b2 = dict(b, reg=reg)

    def eds_on_sem(bb):
        rr, cc = eds_to_sem_coords(bb, shape=S.shape)
        ok = (rr >= 0) & (rr <= fz.shape[0] - 1) & (cc >= 0) & (cc <= fz.shape[1] - 1)
        return rr, cc, ok
    out = {}
    for tag, bb in (("package", b), ("corrected", b2)):
        rr, cc, ok = eds_on_sem(bb)
        out[tag] = dict(r=corr(map_coordinates(fz, [rr, cc], order=1, mode="nearest"), S, ok),
                        L=float(map_coordinates(Ls, [[rr[iy, ix]], [cc[iy, ix]]], order=1)[0] / np.median(Ls)))
    check(2, "Brass EDS position", "|r|(EDS Zn fraction on the SEM grid, BSD composition)", abs(out["package"]["r"]), abs(out["corrected"]["r"]),
          abs(out["corrected"]["r"]) > abs(out["package"]["r"]) + 0.05)
    check(2, "Brass EDS position", "L-line signal at the pit, relative to the median (the pit absorbs L lines)",
          out["package"]["L"], out["corrected"]["L"], out["corrected"]["L"] < out["package"]["L"] - 0.1)


# ------------------------------------------------------------------------------------------------ polymer: corrections 3, 4
def polymer():
    p, R = io.polymer(), json.load(open(RES / "polymer.json"))["registration"]
    reg, d = copy.deepcopy(p["reg"]), OUT / "polymer"
    m = reg["main_field"]

    # 3. FIRE/AFM field position inside the SEM field
    tl = R["fire_topography"]["top_left_um"]                               # (y, x), from the data
    old = dict(regionXOrigin=m["afm_region"]["regionXOrigin"], regionYOrigin=m["afm_region"]["regionYOrigin"])
    m["afm_region"]["regionXOrigin"] = m["sem_region"]["regionXOrigin"] + tl[1]
    m["afm_region"]["regionYOrigin"] = m["sem_region"]["regionYOrigin"] + tl[0]
    m["afm_region"]["proveit_correction"] = dict(offset_in_sem_field_um_xy=[tl[1], tl[0]], note=NOTE)
    patch(3, "polymer", "metadata/registration_and_limitations.json", "main_field.afm_region origin", old,
          dict(regionXOrigin=m["afm_region"]["regionXOrigin"], regionYOrigin=m["afm_region"]["regionYOrigin"]),
          "FIRE topography vs BSD height (two copies of the surface)")
    save_json(reg, d / "registration_and_limitations.json")
    n = int(round(p["fire_topo"].shape[0] * p["afm_px_um"] / p["sem_px_um"]))
    t = G.zscore(G.dog(resize(G.fill_nan(p["fire_topo"]), (n, n), anti_aliasing=True), 1.0, 10.0))
    ref = G.zscore(G.dog(G.fill_nan(p["fs_height"]), 1.0, 10.0))

    def ncc_at(y_um, x_um):
        i, j = int(round(y_um / p["sem_px_um"])), int(round(x_um / p["sem_px_um"]))
        w = ref[i:i + n, j:j + n]
        return corr(w, t) if w.shape == t.shape else float("nan")
    sx, sy = p["afm_nominal_offset_um"]
    check(3, "Polymer FIRE/AFM position", "NCC(FIRE topography, BSD height) at the saved vs corrected position",
          ncc_at(sy, sx), ncc_at(*tl), ncc_at(*tl) > 0.5 and ncc_at(*tl) - ncc_at(sy, sx) > 0.3)

    # 4. EDS element labels: each map is one atomic number above its label
    E = p["dir"] / "fine_area" / "EDS"
    cube, En = np.asarray(p["eds_cube"], float), p["eds_energy"]
    rows = []
    for f in sorted(E.glob("element_map_Z*_*.tif")):
        z, lab = int(f.stem.split("_")[2][1:]), f.stem.split("_")[3]
        true = SYMBOL[z + 1]
        mp = tifffile.imread(f).astype(float)
        r_lab = corr(mp, X.line_counts(cube, En, line(lab), bg=False)[0])          # counts in each line's window
        r_true = corr(mp, X.line_counts(cube, En, line(true), bg=False)[0])
        name = f"element_map_Z{z + 1:02d}_{true}"
        (d / "element_maps").mkdir(parents=True, exist_ok=True)
        shutil.copy(f, d / "element_maps" / (name + ".tif"))
        side = json.load(open(f.with_suffix(".json")))
        side.update(display_name=f"EDS element map {true} (Z={z + 1})",
                    proveit_correction=dict(package_label=f"{lab} (Z={z})", element=f"{true} (Z={z + 1})", note=NOTE))
        save_json(side, d / "element_maps" / (name + ".json"))
        rows.append(dict(file=f.name, label=lab, element=true, r_label_line=r_lab, r_element_line=r_true))
        patch(4, "polymer", f"fine_area/EDS/{f.name}", "element label", f"{lab} (Z={z})", f"{true} (Z={z + 1})",
              f"r with {line(true)} window counts {r_true:.3f}, with {line(lab)} window counts {r_lab:.3f} (raw spectral cube)")
    sig = [r for r in rows if np.nanmax([abs(r["r_label_line"]), abs(r["r_element_line"])]) >= 0.3]
    ok = [r for r in sig if r["r_element_line"] > r["r_label_line"]]
    check(4, "Polymer EDS labels", "maps with signal that match the Z+1 line better than their label's line",
          f"{len(sig) - len(ok)} of {len(sig)}", f"{len(ok)} of {len(sig)}", len(sig) > 0 and len(ok) == len(sig))
    return dict(labels=rows, saved_offset_xy=[sx, sy], fire=R["fire_topography"])


# ------------------------------------------------------------------------------------------------ wire: corrections 5, 6, 7
def wire():
    w, R = io.wire(), json.load(open(RES / "wire.json"))["afm_location"]
    meta, d = copy.deepcopy(w["meta"]), OUT / "wire"
    ch = {c["file"]: c for c in meta["channels"]}
    c20, c60, cnb = ch["afm_topography_retrace_20um_500px.tif"], ch["afm_topography_retrace_60um_500px.tif"], ch["eds_Nb_60um_1000px.tif"]
    tl = R["afm_file_labelled_20um"]["top_left_um"]                         # (x, y) inside the 60 um EDS field, from the data
    origin = dict(region_origin_x_um=cnb["region_origin_x_um"] + tl[0], region_origin_y_um=cnb["region_origin_y_um"] + tl[1])
    keys = ("scan_width_um", "scan_height_um", "region_origin_x_um", "region_origin_y_um")

    # 5. the file labelled 60 um holds the 20 um field
    old = {k: c60[k] for k in keys}
    c60.update(scan_width_um=20, scan_height_um=20, **origin, proveit_correction=dict(note=NOTE + "; content is the 20 um scan"))
    patch(5, "wire", "metadata/dataset_metadata.json", "afm_topography_retrace_60um_500px.tif field", old, {k: c60[k] for k in keys},
          "both AFM exports vs the EDS Nb map and SE, and vs the native HDF5 scans")
    # 6. the nested 20 um field's saved origin
    old = {k: c20[k] for k in keys[2:]}
    c20.update(**origin, proveit_correction=dict(note=NOTE))
    patch(6, "wire", "metadata/dataset_metadata.json", "afm_topography_retrace_20um_500px.tif origin", old, {k: c20[k] for k in keys[2:]},
          "AFM vs EDS Nb map")
    save_json(meta, d / "dataset_metadata.json")

    nb = G.zscore(G.dog(gaussian_filter(w["eds60"]["Nb"], 1.5), 1.0, 120))

    def ncc(img, fov_um, x_um, y_um):
        n = int(round(fov_um / 0.06))
        t = G.zscore(G.dog(resize(img, (n, n), anti_aliasing=True), 1.0, 120 * n / 1000))
        i, j = int(round(y_um / 0.06)), int(round(x_um / 0.06))
        win = nb[i:i + n, j:j + n]
        return corr(win, t) if win.shape == t.shape else float("nan")
    saved = (old["region_origin_x_um"] - cnb["region_origin_x_um"], old["region_origin_y_um"] - cnb["region_origin_y_um"])
    a5, b5 = ncc(w["afm_file60"], 60, 0.0, 0.0), ncc(w["afm_file60"], 20, *tl)
    f = next(iter(w["dir"].rglob(c20["source_container"])))
    raw20 = c20["source_hdf5_dataset"].replace("/Processed/", "/Raw/")                 # the native 20 um retrace, unprocessed
    with h5py.File(f, "r") as h:
        r_native = corr(plane(w["afm_file60"]), plane(h[raw20][()]))
    check(5, "Wire '60 um' AFM file", "NCC with the EDS Nb map: read as 60 um vs as the 20 um field", a5, b5, b5 > 0.5 and b5 - a5 > 0.3)
    a6, b6 = ncc(w["afm20"], 20, *saved), ncc(w["afm20"], 20, *tl)
    check(6, "Wire nested 20 um field", "NCC with the EDS Nb map at the saved vs corrected origin", a6, b6, b6 > 0.5 and b6 - a6 > 0.3)

    # 7. export the unexported rescan of the same 20 um field (1000 lines) from the native file
    src = c20["source_container"]
    f = next(iter(w["dir"].rglob(src)))
    with h5py.File(f, "r") as h:
        g = h["PipelineData/2_Region_2"]
        info = json.loads(g.attrs["REGION_INFO"])
        frame = [k for k in g["SourceFrames"] if k.endswith("_Channel_0")][0]
        topo = g["SourceFrames"][frame]["Processed"]["DataIndex_1"][()].astype(np.float64)
    np.save(d / "afm_topography_retrace_20um_1000px_rescan.npy", topo.astype(np.float32))
    patch(7, "wire", f"native_experiment/{src}", "PipelineData/2_Region_2 (not exported)", "not in the export",
          "data/corrected/wire/afm_topography_retrace_20um_1000px_rescan.npy",
          f"region '{info['regionName']}', {info['regionWidth']} um at ({info['regionXOrigin']:.2f}, {info['regionYOrigin']:.2f}) um, "
          f"the same origin and size as the exported 20 um scan")
    small = resize(topo, w["afm20"].shape, anti_aliasing=True)
    r_rescan = corr(plane(small), plane(w["afm20"]))
    check(7, "Wire unexported rescan", "r(rescan, exported 20 um scan), plane removed (exports alone: no rescan)", float("nan"),
          r_rescan, r_rescan > 0.8)
    return dict(loc=R, r_native=r_native, raw20=raw20, saved_nest_xy=list(saved), rescan=info, r_rescan=r_rescan)


def write_package_corrections(pi, wi):
    """The record of the seven corrections, every number filled in from this run or from the pipelines' results."""
    B, L = json.load(open(RES / "brass.json")), json.load(open(RES / "ledger.json"))
    g = lambda n, k=None: next(c for c in checks if c["n"] == n and (k is None or k in c["metric"]))
    reg, e, fire, loc = B["registration"], B["eds_registration"], pi["fire"], wi["loc"]
    lab = {r["label"]: r for r in pi["labels"]}
    better = sum(r["r_element_line"] > r["r_label_line"] for r in pi["labels"])
    a20, a60 = loc["afm_file_labelled_20um"], loc["afm_file_labelled_60um"]
    ex = lambda s: ", ".join(f"{s_} is {lab[s_]['element']}" for s_ in s)
    corrections = [
        dict(sample="brass", what="AFM-to-SEM overlay (provided, feature-anchored)", check="BSD slopes vs AFM slopes, SE vs AFM (two copies of the same surface)",
             found="off by %+.2f um (y), %+.2f um (x)" % tuple(reg["shift_um"]),
             effect="shape-from-shading height vs AFM: r = %.2f with the provided overlay, %.2f after correction" % (g(1)["package"], g(1)["corrected"])),
        dict(sample="brass", what="EDS map position (saved scan coordinates)", check="K-line vs L-line ratio at the pit (topography parity check)",
             found="off by %+.2f um (y), %+.2f um (x)" % tuple(e["offset_um"]),
             effect="the pit's L lines drop to %.2fx and K lines to %.2fx at the corrected position; EDS Zn fraction vs BSD composition |r| %.2f -> %.2f"
                    % (e["inclusion_L_line_drop"], e["inclusion_K_line_drop"], g(2, "Zn")["package"], g(2, "Zn")["corrected"])),
        dict(sample="polymer", what="FIRE/AFM field position (saved coordinates)", check="FIRE topography vs BSD height (two copies of the surface)",
             found="saved (x, y) offset (%.1f, %.1f) um; data place it at (%.1f, %.1f) um" % (*pi["saved_offset_xy"], fire["top_left_um"][1], fire["top_left_um"][0]),
             effect="match NCC %.2f vs runner-up %.2f; at the saved position %.2f" % (fire["ncc"], fire["runner_up"], g(3)["package"])),
        dict(sample="polymer", what="EDS element-map labels", check="each map vs line-window counts of the raw spectral cube (two encodings of one spectrum image)",
             found="every label is one atomic number low: the map named Al is Si (r = %.3f with Si K-alpha, %.3f with Al K-alpha); %s; all %d of %d maps follow the Z+1 line better"
                   % (lab["Al"]["r_element_line"], lab["Al"]["r_label_line"], ex(("Ne", "Xe", "N")), better, len(pi["labels"])),
             effect="the native files index elements by Z-1 (brass, wire and supplement exports follow it); the polymer export used Z"),
        dict(sample="wire", what="AFM file labelled 60 um", check="both AFM exports vs the EDS Nb map and SE, and vs the native HDF5 scans",
             found="its content is the 20 um scan: with a plane removed it matches the native 20 um retrace (%s) at r = %.3f"
                   % (wi["raw20"].split("/SourceFrames")[0].split("/")[-1], wi["r_native"]),
             effect="both files register as a 20 um field at (%.1f, %.1f) um in the 60 um EDS field (NCC %.2f / %.2f vs runner-up %.2f / %.2f); r if read as 60 um: %.3f"
                    % (*a20["top_left_um"], a20["ncc_with_Nb"], a60["ncc_with_Nb"], a20["runner_up"], a60["runner_up"], a60["r_if_60um_field"])),
        dict(sample="wire", what="nested 20 um field offset (saved)", check="AFM vs EDS Nb map",
             found="saved offset (%.1f, %.1f) um; data (%.1f, %.1f) um" % (*wi["saved_nest_xy"], *a20["top_left_um"]),
             effect="NCC with the Nb map %.2f at the saved offset, %.2f at the data's" % (g(6)["package"], g(6)["corrected"])),
        dict(sample="wire", what="unexported data", check="native HDF5 walk",
             found="the native file holds a second complete AFM scan of the same 20 um field (region '%s', 1000 lines, plus amplitude, phase, error and X/Y position channels)"
                   % wi["rescan"]["regionName"],
             effect="a scan-vs-rescan repeatability check the exports do not allow: r = %.2f with the exported scan" % wi["r_rescan"]),
    ]
    s = L["summary"]
    save_json(dict(corrections=corrections,
                   ledger=dict(files=s.get("files"), read=s.get("read"), bytes=s.get("bytes"), by_kind=s.get("by_kind"),
                               exports_checked_against_native=s.get("exports_checked_against_native"), findings=s.get("findings")),
                   note="Each correction was found by comparing two copies of the same information; none uses outside data. "
                        "Written by scripts/apply_corrections.py, which also applies and re-checks each one (results/corrections_check.json)."),
              RES / "package_corrections.json")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    brass()
    pi = polymer()
    wi = wire()
    labels = pi["labels"]
    write_package_corrections(pi, wi)
    save_json(dict(note=NOTE, patches=patches), OUT / "corrections_applied.json")
    save_json(dict(note="Before/after numbers for each correction; corrected files are written locally to data/corrected/",
                   checks=checks, polymer_labels=labels, patches=patches, all_passed=all(c["passed"] for c in checks)),
              RES / "corrections_check.json")
    fmt = lambda v: v if isinstance(v, str) else ("—" if not np.isfinite(v) else f"{v:.3f}")
    print(f"{'#':>2}  {'correction':<28}{'package':>10}{'corrected':>11}  ok  check")
    for c in checks:
        print(f"{c['n']:>2}  {c['what']:<28}{fmt(c['package']):>10}{fmt(c['corrected']):>11}  {'✓' if c['passed'] else '✗'}   {c['metric']}")
    print(f"{len(patches)} patches written to {OUT.relative_to(ROOT)}/")
    sys.exit(0 if all(c["passed"] for c in checks) else 1)


if __name__ == "__main__":
    main()
