"""Classical error correction for correlative microscopy.

The FusionScope measures most things more than once. Each redundant pair is a parity check, each skipped line or
shortened dwell is an erasure or a noisier bit, and decoding uses everything the instrument already measured.

Exact simulation of a shorter EDS dwell: X-ray counts are Poisson, so keeping each recorded count independently with
probability p (binomial thinning) gives exactly the counts a p-times-shorter dwell would have recorded. The complement
(counts not kept) is an independent Poisson replica at dose 1 - p, so decoding from one part and scoring against the
other never reuses a count. Thinning commutes with summing over energy bins, so we thin window sums directly.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation

# ----------------------------------------------------------------------------------------------- splitting the dose

def split(counts, p, rng):
    """counts: integer array. Returns (A, B): A at dose p, B = the rest; A and B are independent Poisson replicas."""
    n = np.asarray(counts, np.int64)
    A = rng.binomial(n, p)
    return A, n - A


def replicas(counts, p, rng):
    """Two independent replicas, each at dose p (p <= 0.5)."""
    n = np.asarray(counts, np.int64)
    A = rng.binomial(n, p)
    B = rng.binomial(n - A, p / (1.0 - p)) if p < 1 else n - A
    return A, B


# ----------------------------------------------------------------------------------------------- Ising decoder

def _nbr_sum(s):
    t = np.zeros_like(s, float)
    t[1:, :] += s[:-1, :]; t[:-1, :] += s[1:, :]; t[:, 1:] += s[:, :-1]; t[:, :-1] += s[:, 1:]
    return t


def ising_decode(h, J, rng, sweeps=80, beta_start=0.15, beta_end=6.0, mask=None, init=None):
    """MAP of E(s) = -sum h_i s_i - J sum_<ij> s_i s_j by annealed checkerboard (block) Gibbs sampling: the same
    two-colour block update that THRML runs on p-bits, here in NumPy so that hundreds of decodes run in seconds.
    h: half log-likelihood ratio per pixel (beta vs alpha); returns s in {-1, +1}."""
    H, W = h.shape
    s = np.where(h >= 0, 1.0, -1.0) if init is None else init.astype(float).copy()
    colour = (np.add.outer(np.arange(H), np.arange(W)) % 2).astype(bool)
    for b in np.geomspace(beta_start, beta_end, sweeps):
        for c in (colour, ~colour):
            field = h + J * _nbr_sum(s)
            p_up = 0.5 * (1.0 + np.tanh(b * field))
            new = np.where(rng.random((H, W)) < p_up, 1.0, -1.0)
            s = np.where(c, new, s)
    for _ in range(4):                                              # zero-temperature clean-up (ICM)
        for c in (colour, ~colour):
            field = h + J * _nbr_sum(s)
            s = np.where(c, np.where(field >= 0, 1.0, -1.0), s)
    return s


def ising_marginals(h, J, rng, init, sweeps=200, burn=50):
    """Posterior marginals P(s_i = +1) at beta = 1 (per-pixel uncertainty of the decoded map)."""
    H, W = h.shape
    s = init.astype(float).copy()
    colour = (np.add.outer(np.arange(H), np.arange(W)) % 2).astype(bool)
    acc = np.zeros((H, W))
    for t in range(sweeps):
        for c in (colour, ~colour):
            field = h + J * _nbr_sum(s)
            new = np.where(rng.random((H, W)) < 0.5 * (1.0 + np.tanh(field)), 1.0, -1.0)
            s = np.where(c, new, s)
        if t >= burn:
            acc += (s > 0)
    return acc / (sweeps - burn)


# ----------------------------------------------------------------------------------------------- phase decoder

J_CRITICAL = 0.5 * np.log(1 + np.sqrt(2))      # 0.4407: 2D square-lattice Ising critical coupling (Onsager)


def pool_sigma(n, dprime=5.0, frac=None):
    """Repetition length matched to the channel: the Gaussian pooling scale whose footprint (4 pi sigma^2 px) collects
    enough K-line counts that the two phases separate by `dprime` standard deviations of the Poisson noise. Uses only
    the decoder's own input: mean counts per pixel and the phase Zn fractions (f_alpha, f_beta) estimated from it."""
    n = np.asarray(n, float)
    mean_counts = max(float(n.sum(-1).mean()), 1e-9)
    fa, fb = frac if frac is not None else (0.34, 0.40)
    fbar, df = 0.5 * (fa + fb), max(abs(fb - fa), 1e-3)
    need = dprime ** 2 * fbar * (1 - fbar) / df ** 2
    area = need / mean_counts
    return float(np.sqrt(area / (4 * np.pi))) if area > 1.0 else 0.0


def phase_decode(n, rng, J=0.35, side=None, side_weight=1.0, em_iters=8, pool="auto", mrf=True, dprime=5.0):
    """Two-phase map from window counts n[..., w] (Cu K-alpha, Zn K-alpha, Cu K-beta, Zn K-beta).

    Likelihood: given the total K counts in a pixel, the window counts are multinomial with phase-specific proportions,
    so topography and absorption that scale all K lines together cannot move the decision. Evidence is pooled over a
    neighbourhood sized to the dose (the repetition length of the code), and an Ising prior with J below the critical
    coupling cleans up boundaries without imposing a global order of its own. Phase proportions and the
    side-information model are estimated by EM from the decoder's own input only; equal phase priors."""
    n = np.asarray(n, float)
    N = n.sum(-1)
    zn = n[..., 1] + n[..., 3] if n.shape[-1] >= 4 else n[..., 1]
    from skimage.filters import threshold_otsu
    s0 = max(pool_sigma(n, dprime) if pool == "auto" else float(pool), 1.0)
    f = gaussian_filter(zn, s0) / np.maximum(gaussian_filter(N, s0), 1e-9)
    lab = f > threshold_otsu(f)                                      # True = beta (Zn-rich); EM refines
    if pool == "auto":                                               # code length from the measured channel SNR
        fa0 = zn[~lab].sum() / max(N[~lab].sum(), 1); fb0 = zn[lab].sum() / max(N[lab].sum(), 1)
        sig = pool_sigma(n, dprime, (fa0, fb0))
    else:
        sig = float(pool)
    has_side = side is not None and side_weight > 0
    h = np.zeros_like(N)
    for _ in range(em_iters):
        if lab.mean() < 0.02 or lab.mean() > 0.98:
            break
        pa = (n[~lab].sum(0) + 1.0) / (N[~lab].sum() + n.shape[-1])
        pb = (n[lab].sum(0) + 1.0) / (N[lab].sum() + n.shape[-1])
        llr = (n * np.log(pb / pa)).sum(-1)                           # per-pixel log-likelihood ratio, beta : alpha
        if sig > 0:                                                   # pooled evidence of the neighbourhood
            llr = gaussian_filter(llr, sig) * (4 * np.pi * sig ** 2)
        if has_side:
            ok = np.isfinite(side)
            ma, mb = np.nanmean(side[ok & ~lab]), np.nanmean(side[ok & lab])
            va = np.nanvar(side[ok & ~lab]) + 1e-12
            vb = np.nanvar(side[ok & lab]) + 1e-12
            ls = (-0.5 * (side - mb) ** 2 / vb - 0.5 * np.log(vb)) - (-0.5 * (side - ma) ** 2 / va - 0.5 * np.log(va))
            llr = llr + side_weight * np.where(ok, ls, 0.0)
        h = 0.5 * llr
        s = ising_decode(h, J, rng) if mrf and J > 0 else np.where(h >= 0, 1.0, -1.0)
        new = s > 0
        if new.mean() < 0.02 or new.mean() > 0.98 or (new == lab).all():
            lab = new if 0.02 <= new.mean() <= 0.98 else lab
            break
        lab = new
    pa = n[~lab].sum(0) / max(N[~lab].sum(), 1)
    pb = n[lab].sum(0) / max(N[lab].sum(), 1)
    return dict(labels=lab, h=h, prop_alpha=pa, prop_beta=pb, pool_sigma=sig)


def zn_fraction(n, lab):
    """Pooled Zn fraction of each phase from K-line window counts (Cu Ka, Zn Ka, Cu Kb, Zn Kb), binomial 1-sigma."""
    out = {}
    for k, m in (("alpha", ~lab), ("beta", lab)):
        zn = n[m][:, 1].sum() + n[m][:, 3].sum()
        tot = n[m][:, :4].sum()
        f = zn / max(tot, 1)
        out[k] = (float(f), float(np.sqrt(max(f * (1 - f), 1e-12) / max(tot, 1))))
    return out


# ----------------------------------------------------------------------------------------------- map metrics

def boundaries(lab):
    b = np.zeros_like(lab, bool)
    b[1:, :] |= lab[1:, :] != lab[:-1, :]; b[:-1, :] |= lab[1:, :] != lab[:-1, :]
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]; b[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    return b


def boundary_f1(a, b, tol=1):
    ba, bb = boundaries(a), boundaries(b)
    if ba.sum() == 0 or bb.sum() == 0:
        return float(ba.sum() == bb.sum())
    st = np.ones((2 * tol + 1, 2 * tol + 1), bool)
    prec = (ba & binary_dilation(bb, st)).sum() / ba.sum()
    rec = (bb & binary_dilation(ba, st)).sum() / bb.sum()
    return float(2 * prec * rec / max(prec + rec, 1e-12))


def kappa(a, b):
    a, b = a.ravel(), b.ravel()
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / max(1 - pe, 1e-12))


def boundary_distance(a, ref, px_um=1.0):
    """Mean distance (um) from each boundary pixel of `a` to the nearest boundary pixel of `ref`."""
    from scipy.ndimage import distance_transform_edt
    ba, br = boundaries(a), boundaries(ref)
    if ba.sum() == 0 or br.sum() == 0:
        return float("nan")
    return float(distance_transform_edt(~br)[ba].mean() * px_um)


def interior_error(a, ref, margin=1):
    """Fraction of pixels farther than `margin` px from any boundary of `ref` that `a` labels differently:
    wrong-phase calls, as opposed to boundary placement."""
    from scipy.ndimage import distance_transform_edt
    far = distance_transform_edt(~boundaries(ref)) > margin
    return float(np.mean(a[far] != ref[far])), float(far.mean())


def crossfit_fraction(n, rng, decode, erode=1):
    """Per-phase Zn fraction without double dipping: split the counts into two independent halves, decode the map
    from one half, measure composition from the other half inside the (eroded) phases, then swap and average."""
    from scipy.ndimage import binary_erosion
    A1, A2 = split(n, 0.5, rng)
    vals = []
    for X, Y in ((A1, A2), (A2, A1)):
        lab = decode(X)
        a, b = binary_erosion(~lab, iterations=erode), binary_erosion(lab, iterations=erode)
        r = {}
        for k, m in (("alpha", a), ("beta", b)):
            zn = Y[m][:, 1].sum() + Y[m][:, 3].sum(); tot = Y[m][:, :4].sum()
            f = zn / max(tot, 1); r[k] = (f, np.sqrt(max(f * (1 - f), 1e-12) / max(tot, 1)))
        vals.append(r)
    out = {}
    for k in ("alpha", "beta"):
        f = 0.5 * (vals[0][k][0] + vals[1][k][0]); e = 0.5 * np.sqrt(vals[0][k][1] ** 2 + vals[1][k][1] ** 2)
        out[k] = (float(f), float(e))
    return out


# ----------------------------------------------------------------------------------------------- detect, then repeat

def llr_map(n, prop_alpha, prop_beta):
    """Per-pixel log-likelihood ratio (beta : alpha) of window counts, additive over independent counts."""
    return (np.asarray(n, float) * np.log(np.asarray(prop_beta) / np.asarray(prop_alpha))).sum(-1)


def syndrome_flags(n, rng, decode, margin_px):
    """Error detection from the survey's own counts: split them into two independent halves (a repetition code of
    the same measurement), decode each, and flag every pixel where the copies disagree, plus a band of `margin_px`
    around the decoded boundaries (where pooling cannot place the boundary)."""
    A1, A2 = split(n, 0.5, rng)
    l1, l2 = decode(A1), decode(A2)
    lab = decode(n)
    from scipy.ndimage import distance_transform_edt
    near = distance_transform_edt(~boundaries(lab)) <= margin_px
    return (l1 != l2) | near, lab


def harq_decode(A, C, flags, rng, J=0.35, dprime=5.0, local_sigma=1.0):
    """Hybrid ARQ: keep the survey decode where it is confident; at flagged pixels add the re-measured counts C and
    decode there with light pooling. Evidence is additive in log-likelihood, so each pixel carries exactly its own dose."""
    base = phase_decode(A, rng, J=J, pool="auto", dprime=dprime)
    pa, pb, sig = base["prop_alpha"], base["prop_beta"], base["pool_sigma"]
    la = llr_map(A, pa, pb)
    lc = llr_map(A + C * flags[..., None], pa, pb)
    pooled_a = gaussian_filter(la, sig) * (4 * np.pi * sig ** 2) if sig > 0 else la
    pooled_c = gaussian_filter(lc, local_sigma) * (4 * np.pi * local_sigma ** 2)
    h = 0.5 * np.where(flags, pooled_c, pooled_a)
    s = ising_decode(h, J, rng, init=np.where(base["labels"], 1.0, -1.0))
    return s > 0
