"""Figures from the real data only (FusionScope brass, polymer, Nb3Sn wire). Dark theme to match the banner."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import json, pickle, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter

for f in font_manager.findSystemFonts():
    if "Inter" in f:
        font_manager.fontManager.addfont(f)
BG, FG, MUTE = "#0C0A1E", "#EDE7F6", "#9C93B8"
PINK, PURPLE, ORANGE, TEAL = "#DE4968", "#8C2981", "#FCA636", "#4FC3C7"
plt.rcParams.update({"font.family": "Inter", "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": "#3A3358",
                     "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10.5, "legend.frameon": False})
OUT = f"{ROOT}/assets/"
RES = f"{ROOT}/results/"
M = pickle.load(open(f"{ROOT}/work/fig_maps.pkl", "rb"))
E, A = M["eds"], M["afm"]
PHASE = ListedColormap(["#3B1C6B", ORANGE])            # alpha (Cu-rich) / beta (Zn-rich)


from matplotlib.ticker import NullFormatter


def logx(ax, Rs):
    ax.set_xscale("log"); ax.set_xticks(Rs); ax.set_xticklabels([str(r) for r in Rs]); ax.xaxis.set_minor_formatter(NullFormatter())


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def robust(img, p=1):
    v = img[np.isfinite(img)]
    return np.percentile(v, p), np.percentile(v, 100 - p)


# ------------------------------------------------------------------------------------------------ 1. the code
def fig_code():
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 9.2))
    m = A["valid"]
    panels = [(A["S"], "BSD sum  (composition)", "magma"), (A["ex"], "BSD east-west  (x-slope)", "magma"),
              (A["ny"], "BSD north-south  (y-slope)", "magma"),
              (np.abs(gaussian_filter(np.nan_to_num(A["parity"] - gaussian_filter(np.nan_to_num(A["parity"]), 20)), 1.0)), "Parity check  NE+SW−NW−SE", "inferno"),
              ((A["trace"] - A["retrace"]) * 1e3, "AFM trace − retrace  (repetition code), nm", "RdPu_r"),
              (None, None, None)]
    for ax, (img, title, cmap) in zip(axs.ravel(), panels):
        if img is None:
            continue
        im = np.where(m, img, np.nan)
        lo, hi = robust(im, 1)
        ax.imshow(im, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, color=FG, loc="left")
        clean(ax)
    ax = axs[1, 2]
    kl = E["KL"]
    lo, hi = robust(kl, 1)
    ax.imshow(kl, cmap="magma", vmin=lo, vmax=hi)
    ax.set_title("EDS K lines ÷ L lines  (topography parity)", color=FG, loc="left")
    clean(ax)
    fig.suptitle("The microscope already measures everything twice: four BSD quadrants carry three signals plus one parity check,\n"
                 "trace and retrace repeat each AFM line, and K and L X-ray lines repeat each element's signal.  Brass, real data.",
                 x=0.02, ha="left", fontsize=12.5, color=FG)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT + "fig_code.png", dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 2. EDS
def fig_eds():
    R = json.load(open(RES + "eds_acceleration_brass.json"))
    fig = plt.figure(figsize=(14.5, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.32, wspace=0.12)
    maps = [(E["ref"], "Full dwell (independent 29/30)"), (E["std30"], "1/30 dwell, standard"),
            (E["ec30"], "1/30 dwell, decoded")]
    for i, (lab, t) in enumerate(maps):
        ax = fig.add_subplot(gs[0, i]); ax.imshow(lab, cmap=PHASE, interpolation="nearest"); ax.set_title(t, loc="left", fontsize=11); clean(ax)
    ax = fig.add_subplot(gs[0, 3])
    err = E["ec30"] != E["ref"]
    rgb = np.zeros(err.shape + (3,)); rgb[...] = np.array([0.08, 0.06, 0.16])
    rgb[E["flags"]] = np.array([0.33, 0.16, 0.45])
    rgb[err & E["flags"]] = np.array([0.99, 0.65, 0.15])
    rgb[err & ~E["flags"]] = np.array([0.87, 0.29, 0.41])
    ax.imshow(rgb, interpolation="nearest"); clean(ax)
    H = json.load(open(RES + "eds_harq_brass.json"))["syndrome_flags"]["30"]       # mean over runs, as quoted in the text
    ax.set_title("Self-check flags %.0f%% of pixels (purple),\ncatching %.1f%% of errors (orange)" % (100 * H["flagged"], 100 * H["caught"]),
                 loc="left", fontsize=11)
    Rs = R["R"]
    ax = fig.add_subplot(gs[1, :2])
    for name, col, lbl in (("standard per-pixel", MUTE, "standard per-pixel"), ("smoothed 1 px (analyst)", TEAL, "smoothed (analyst)"),
                           ("EC decoder (Ising, matched pooling)", ORANGE, "error-correcting decoder")):
        y = [100 * R["curve"][name][str(r)]["interior"] for r in Rs]
        ax.plot(Rs, y, "o-", color=col, lw=2.2, ms=5, label=lbl)
    ax.axhline(100 * R["band"]["standard per-pixel"]["interior"], color=MUTE, ls="--", lw=1)
    ax.text(2.1, 100 * R["band"]["standard per-pixel"]["interior"] * 0.62, "two half-dwell standard maps disagree this much", color=MUTE, fontsize=9)
    logx(ax, Rs); ax.set_yscale("log"); ax.set_xlabel("Times shorter dwell (R)"); ax.set_ylabel("Wrong-phase pixels away from boundaries, %")
    ax.legend(loc="lower right")
    ax.set_title("Phase map: wrong-phase pixels vs speed-up", loc="left")
    ax = fig.add_subplot(gs[1, 2:])
    ec = R["curve"]["EC decoder (Ising, matched pooling)"]
    for k, col, lbl in (("fa", "#B48CFF", "α phase (Cu-rich)"), ("fb", ORANGE, "β phase (Zn-rich)")):
        y = np.array([ec[str(r)][k] for r in Rs]); e = np.array([2 * ec[str(r)][k + "_e"] for r in Rs])
        ax.errorbar(Rs, y, yerr=e, fmt="o-", color=col, lw=2, ms=5, capsize=3, label=lbl)
        ax.axhline(R["full_dose"]["crossfit"]["alpha" if k == "fa" else "beta"][0], color=col, ls=":", lw=1)
    logx(ax, Rs)
    ax.set_xlabel("Times shorter dwell (R)"); ax.set_ylabel("Zn fraction, K lines, ±2σ")
    ax.set_title("Per-phase composition vs speed-up (dotted: full dwell)", loc="left"); ax.legend(loc="center left")
    fig.suptitle("EDS on brass, 30× shorter dwell: same phases, same compositions, and the decoder flags its own mistakes", x=0.02, ha="left", fontsize=13.5)
    fig.savefig(OUT + "fig_eds.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 3. AFM
def fig_afm():
    R = json.load(open(RES + "afm_acceleration_brass.json"))
    fig = plt.figure(figsize=(14.5, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.32, wspace=0.12)
    m = A["valid"]
    lo, hi = robust(np.where(m, A["trace"], np.nan) * 1e3, 1)
    for i, (img, t) in enumerate(((A["trace"], "Full scan: 500 lines, 16.7 min"), (A["kept"], "What a 30× faster scan sees: 17 lines"),
                                  (A["interp"], "Lines only (interpolated)"), (A["dec"], "Decoder: lines + BSD physics + NG-RC"))):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(np.where(m, img, np.nan) * 1e3, cmap="magma", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(t, loc="left", fontsize=11); clean(ax)
    Rs = sorted(int(r) for r in R["curve"]["lines only (interpolation)"])
    ax = fig.add_subplot(gs[1, :2])
    for name, col, lbl in (("lines only (interpolation)", MUTE, "lines only"), ("physics + interpolation", TEAL, "+ BSD physics"),
                           ("physics + NG-RC + interpolation", ORANGE, "+ BSD physics + NG-RC"), ("physics + ESN + interpolation", PINK, "+ BSD physics + ESN")):
        ax.plot(Rs, [R["curve"][name][str(r)]["rmse_nm"] for r in Rs], "o-", color=col, lw=2.2, ms=5, label=lbl)
    ax.axhline(R["curve"]["lines only (interpolation)"]["2"]["band_nm"], color=FG, ls="--", lw=1)
    ax.text(2.05, R["curve"]["lines only (interpolation)"]["2"]["band_nm"] - 0.7, "full scan vs its own retrace", color=FG, fontsize=9)
    logx(ax, Rs); ax.set_xlabel("Times fewer lines (R)")
    ax.set_ylabel("Height error on skipped lines, nm"); ax.legend(loc="upper left"); ax.set_title("Pixel height: no free lunch", loc="left")
    ax = fig.add_subplot(gs[1, 2:])
    for name, col, lbl in (("lines only (interpolation)", MUTE, "lines only"), ("physics + NG-RC + interpolation", ORANGE, "decoder")):
        ax.plot(Rs, [R["curve"][name][str(r)]["depth_err_nm"] for r in Rs], "o-", color=col, lw=2.2, ms=5, label=lbl)
    ax.axhline(R["band_depth_nm"], color=FG, ls="--", lw=1)
    ax.text(2.05, R["band_depth_nm"] + 1, "trace and retrace disagree on the depth by %.0f nm" % R["band_depth_nm"], color=FG, fontsize=9)
    logx(ax, Rs); ax.set_xlabel("Times fewer lines (R)")
    ax.set_ylabel("Pit depth error vs the full scan, nm"); ax.legend(loc="upper left")
    ax.set_title("The pit's depth (%.0f nm deep): same answer at 30×" % R["depth_trace_nm"], loc="left")
    fig.suptitle("AFM on brass: skipped lines are erasures; the fast channels decode them  (scored on lines the decoder never saw)", x=0.02, ha="left", fontsize=13.5)
    fig.savefig(OUT + "fig_afm.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 4. certificates
def fig_certs():
    L = json.load(open(RES + "lean_report.json"))
    items = sorted(L["certified"].items(), key=lambda kv: (-kv[1], kv[0]))
    fig, ax = plt.subplots(figsize=(13, 0.42 * len(items) + 1.6))
    import re
    def nice(k):
        k = re.sub(r" \(x1e-4\)|, ratio x1e3| x1e-4| x1e3|, nm x100|, nm x10| nm x10|, rel\. error|, % of the full answer missed|, % missed", "", k)
        return k.replace("RMSE", "RMSE").replace("per-phase Zn fractions, resolved (5 sigma) and equal to full dwell (2 sigma)", "per-phase composition (resolved, equal within 2σ)")
    names = [nice(k) for k, _ in items]
    vals = [v for _, v in items]
    cols = [ORANGE if "EDS" in k else (TEAL if "polymer" in k else ("#B48CFF" if "task 3" in k else PINK)) for k, _ in items]
    y = np.arange(len(items))[::-1]
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v * 1.08, yi, "%d×" % v, va="center", color=FG, fontsize=10, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9.5); ax.set_xscale("log"); ax.set_xlim(0.8, 400)
    ax.axvline(30, color=MUTE, ls="--", lw=1); ax.text(31, y.max() + 0.6, "30×", color=MUTE)
    ax.set_xlabel("Largest speed-up R such that every tested R' ≤ R gives the same result")
    ax.set_title("Certified in Lean: same result as the full measurement, within its own repeatability", loc="left")
    fig.tight_layout()
    fig.savefig(OUT + "fig_certificates.png", dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 5. package corrections
def fig_package():
    # polymer label check, as measured by scripts/apply_corrections.py: maps with a clear signal (|r| >= 0.3)
    labels = json.load(open(RES + "corrections_check.json"))["polymer_labels"]
    rows = [(r["label"], r["r_element_line"], r["r_label_line"], r["element"]) for r in labels
            if max(abs(r["r_element_line"]), abs(r["r_label_line"])) >= 0.3]
    b = json.load(open(RES + "brass.json"))
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[2] for r in rows], 0.38, color=MUTE, label="line of the labelled element")
    ax.bar(x + 0.2, [r[1] for r in rows], 0.38, color=ORANGE, label="line of the next element (Z+1)")
    ax.set_xticks(x); ax.set_xticklabels(["'%s' → %s" % (r[0], r[3]) for r in rows])
    ax.set_ylabel("r with line-window counts of the raw cube"); ax.legend(loc="upper left")
    ax.set_title("Polymer EDS maps: every label is one element low (%d of %d maps with signal)" % (len(rows), len(labels)), loc="left")
    ax = axs[1]
    vals = [b["geometry"]["saved_bsd_height_vs_afm_provided_overlay"], b["geometry"]["saved_bsd_height_vs_afm_after_registration"]]
    ax.bar([0, 1], vals, color=[MUTE, ORANGE], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, "r = %.2f" % v, ha="center", color=FG, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["provided AFM overlay", "after correcting 2.4 µm"]); ax.set_ylim(0, 1.08)
    ax.set_title("Brass: BSD height vs AFM", loc="left")
    fig.suptitle("Errors in the package itself, found by comparing two copies of the same information", x=0.02, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT + "fig_package.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    fig_code(); fig_eds(); fig_afm(); fig_certs(); fig_package()
    print("figures written")
