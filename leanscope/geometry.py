"""Task 2: surface geometry from the four BSD quadrants, checked against AFM.

Model. For a four-quadrant backscatter detector the signal of quadrant q at a surface with local normal n is
I_q ~ eta(Z) * (1 + k * n . d_q). Normalising the east-west and north-south differences by the quadrant sum
cancels the composition factor eta(Z) and leaves two numbers proportional to the surface slopes. The detector
axes, gains and signs are unknown, so a 2 x 2 linear map (plus an optional composition-leak term) is fitted to
the AFM slopes on part of the overlap and tested on the rest. Heights come from Frankot-Chellappa integration.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndshift
from skimage.feature import match_template
from skimage.transform import resize


def fill_nan(a):
    """Replace NaN pixels by the nearest finite value (a handful of dropped pixels per frame)."""
    a = np.asarray(a, float)
    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def quadrant_signals(bsd, smooth=1.5):
    q = {k: gaussian_filter(fill_nan(v) / np.nanmedian(v), smooth) for k, v in bsd.items()}   # per-quadrant gain removed
    s = q["NE"] + q["NW"] + q["SE"] + q["SW"]
    ex = (q["NE"] + q["SE"] - q["NW"] - q["SW"]) / s
    ny = (q["NE"] + q["NW"] - q["SE"] - q["SW"]) / s
    return ex, ny, s / 4.0


def frankot_chellappa(gx, gy, px=1.0):
    """Least-squares integrable surface from gradient fields (mirror padded to suppress wrap-around)."""
    H, W = gx.shape
    gxp = np.block([[gx, -gx[:, ::-1]], [gx[::-1, :], -gx[::-1, ::-1]]])
    gyp = np.block([[gy, gy[:, ::-1]], [-gy[::-1, :], -gy[::-1, ::-1]]])
    ky = np.fft.fftfreq(2 * H, d=px) * 2 * np.pi
    kx = np.fft.fftfreq(2 * W, d=px) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky)
    den = KX ** 2 + KY ** 2
    den[0, 0] = 1.0
    Z = (-1j * KX * np.fft.fft2(gxp) - 1j * KY * np.fft.fft2(gyp)) / den
    Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))[:H, :W]


def slopes(h, px, smooth=0.0):
    hh = gaussian_filter(h, smooth) if smooth else h
    gy, gx = np.gradient(hh, px)
    return gx, gy


def detrend(a, mask, order=2):
    """Remove a polynomial surface fitted inside mask (NaN-safe)."""
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(float)
    xx /= a.shape[1]; yy /= a.shape[0]
    terms = [np.ones_like(xx), xx, yy] + ([xx * xx, xx * yy, yy * yy] if order >= 2 else [])
    m = mask & np.isfinite(a)
    A = np.stack([t[m] for t in terms], 1)
    c, *_ = np.linalg.lstsq(A, a[m], rcond=None)
    return a - sum(ci * t for ci, t in zip(c, terms))


def pearson(a, b, mask):
    m = mask & np.isfinite(a) & np.isfinite(b)
    x, y = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def fit_slope_map(features, tx, ty, mask):
    """Least squares tx ~ F a, ty ~ F b over mask. features: list of arrays."""
    m = mask & np.isfinite(tx) & np.isfinite(ty)
    F = np.stack([f[m] for f in features] + [np.ones(m.sum())], 1)
    a, *_ = np.linalg.lstsq(F, tx[m], rcond=None)
    b, *_ = np.linalg.lstsq(F, ty[m], rcond=None)
    return a, b


def apply_map(features, a, b):
    F = features + [np.ones_like(features[0])]
    return sum(ai * f for ai, f in zip(a, F)), sum(bi * f for bi, f in zip(b, F))


def bsd_height(bsd, afm_on_grid, px_um, smooth=1.5, leak=True, folds=("left", "right"), afm_smooth=1.5):
    """Fit the slope map on one half of the AFM overlap, integrate, and score on the other half (and swap).
    Returns per-fold scores and the final height map (fitted on the whole overlap)."""
    ex, ny, s = quadrant_signals(bsd, smooth)
    feats = [ex, ny]
    if leak:                                   # composition gradients can leak into quadrant differences
        lsx, lsy = slopes(np.log(s), px_um)
        feats += [lsx, lsy]
    afm = np.where(np.isfinite(afm_on_grid), afm_on_grid, np.nan)
    tx, ty = slopes(np.nan_to_num(gaussian_filter(np.nan_to_num(afm), afm_smooth)), px_um)
    ov = np.isfinite(afm)
    ov_in = ov & (gaussian_filter(ov.astype(float), 6) > 0.999)        # stay clear of the overlap edge
    cols = np.where(ov_in.any(0))[0]
    mid = (cols.min() + cols.max()) // 2
    halves = {"left": ov_in & (np.arange(ov.shape[1])[None, :] <= mid),
              "right": ov_in & (np.arange(ov.shape[1])[None, :] > mid)}
    res = {}
    for f in folds:
        train, test = halves[f], halves["right" if f == "left" else "left"]
        a, b = fit_slope_map(feats, tx, ty, train)
        gx, gy = apply_map(feats, a, b)
        h = frankot_chellappa(gx, gy, px_um)
        hd, ad = detrend(h, test), detrend(afm, test)
        res[f"fit_{f}_test_other"] = dict(height_r=pearson(hd, ad, test), slope_r_x=pearson(gx, tx, test),
                                          slope_r_y=pearson(gy, ty, test),
                                          rmse_nm=float(np.sqrt(np.nanmean((hd - ad)[test] ** 2)) * 1e3))
    a, b = fit_slope_map(feats, tx, ty, ov_in)
    gx, gy = apply_map(feats, a, b)
    h = frankot_chellappa(gx, gy, px_um)
    return res, h, dict(a=a.tolist(), b=b.tolist()), ov_in


def locate(ref, tmpl):
    """Normalised cross-correlation; returns (row, col) of the template's top-left, peak and the runner-up peak
    outside a small exclusion window (a uniqueness check)."""
    m = match_template(ref, tmpl)
    i, j = np.unravel_index(np.argmax(m), m.shape)
    peak = float(m[i, j])
    m2 = m.copy()
    r = max(5, min(tmpl.shape) // 6)
    m2[max(0, i - r):i + r, max(0, j - r):j + r] = -1
    return (int(i), int(j)), peak, float(m2.max())


def zscore(a):
    a = np.asarray(a, float)
    return (a - np.nanmean(a)) / np.nanstd(a)


def dog(a, s1=1.0, s2=6.0):
    return gaussian_filter(a, s1) - gaussian_filter(a, s2)


def masked_shift(ref, mov, mov_mask):
    """Coarse translation of `mov` (NaN outside mov_mask) onto `ref` by masked phase correlation."""
    from skimage.registration import phase_cross_correlation
    sh = phase_cross_correlation(ref, np.nan_to_num(mov), reference_mask=np.ones_like(ref, bool), moving_mask=mov_mask)
    sh = sh[0] if isinstance(sh, tuple) else sh
    return float(sh[0]), float(sh[1])


def shift_score(afm_on_grid, se, ex, ny, dy, dx, margin=6):
    ov = np.isfinite(afm_on_grid)
    m0 = ov & (gaussian_filter(ov.astype(float), margin) > 0.999)
    As = ndshift(np.nan_to_num(afm_on_grid), (dy, dx), order=1, mode="constant", cval=0)
    mm = ndshift(m0.astype(float), (dy, dx), order=0, mode="constant", cval=0) > 0.5
    gy, gx = np.gradient(gaussian_filter(As, 1.5))
    r_se = pearson(dog(As), dog(se), mm)
    r_sl = max(abs(pearson(gx, dog(ex), mm)), abs(pearson(gy, dog(ex), mm)), abs(pearson(gx, dog(ny), mm)), abs(pearson(gy, dog(ny), mm)))
    return r_se, r_sl, mm


def refine_registration(afm_on_grid, se, bsd, coarse=None, radius=6, step=1.0):
    """Translation that best aligns AFM fine structure with SE and BSD slope signals (scratches, edges)."""
    ex, ny, s = quadrant_signals(bsd, 1.0)
    if coarse is None:
        coarse = masked_shift(dog(se), dog(np.nan_to_num(afm_on_grid)), np.isfinite(afm_on_grid))
    best = None
    for dy in np.arange(coarse[0] - radius, coarse[0] + radius + 1e-9, step):
        for dx in np.arange(coarse[1] - radius, coarse[1] + radius + 1e-9, step):
            r_se, r_sl, _ = shift_score(afm_on_grid, se, ex, ny, dy, dx)
            sc = abs(r_se) + r_sl
            if best is None or sc > best[0]:
                best = (sc, float(dy), float(dx), r_se, r_sl)
    r0 = shift_score(afm_on_grid, se, ex, ny, 0.0, 0.0)
    return dict(shift_px=(best[1], best[2]), score=best[0], r_se=best[3], r_slope=best[4],
                r_se_provided=r0[0], r_slope_provided=r0[1], coarse=coarse)


def apply_shift(afm_on_grid, dy, dx):
    ov = np.isfinite(afm_on_grid)
    A = ndshift(np.nan_to_num(afm_on_grid), (dy, dx), order=1, mode="constant", cval=0)
    M = ndshift(ov.astype(float), (dy, dx), order=0, mode="constant", cval=0) > 0.5
    A[~M] = np.nan
    return A


def height_basis(bsd, px_um, smooth=2.0, leak=False):
    """Integrated basis surfaces: each BSD difference signal used as an x-slope and as a y-slope."""
    ex, ny, s = quadrant_signals(bsd, smooth)
    sigs = [ex, ny]
    if leak:
        lsx, lsy = slopes(np.log(s), px_um)
        sigs += [lsx, lsy]
    Z = np.zeros_like(ex)
    basis = []
    for g in sigs:
        basis.append(frankot_chellappa(g, Z, px_um))
        basis.append(frankot_chellappa(Z, g, px_um))
    return basis


def halves_of(mask):
    cols = np.where(mask.any(0))[0]
    mid = (cols.min() + cols.max()) // 2
    c = np.arange(mask.shape[1])[None, :]
    return mask & (c <= mid), mask & (c > mid)


def fit_heights(basis, target, train, test, order=2):
    """Least squares target ~ sum c_k basis_k on train (both detrended on train), scored on test."""
    Bt = [detrend(bk, train, order) for bk in basis]
    tt = detrend(target, train, order)
    A = np.stack([bk[train] for bk in Bt], 1)
    c, *_ = np.linalg.lstsq(A, tt[train], rcond=None)
    h = sum(ci * bk for ci, bk in zip(c, basis))
    hd, td = detrend(h, test, order), detrend(target, test, order)
    return c, h, dict(height_r=pearson(hd, td, test), rmse_nm=float(np.sqrt(np.nanmean((hd - td)[test] ** 2)) * 1e3))
