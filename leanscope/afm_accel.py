"""Skipped AFM lines are erasures; the fast channels decode them.

Exact simulation from the real scan: the AFM records one fast-axis line at a time (0.5 Hz line rate in the brass
sidecar), so keeping every R-th line is exactly a scan R times shorter. The decoder sees only the kept trace lines and
the fast channels (BSD quadrants, SE, the vendor's own shape-from-shading); it is scored on the withheld lines against
the RETRACE, an independent replica of the same surface. The bar is how far the full trace itself sits from the
retrace on those lines: a decoded line within that distance is as good as having scanned it.

Decoder (three stages, each fitted on kept lines only):
  A  physics:   least-squares combination of BSD-integrated slope surfaces (+ plane), the classical shape from shading
  B  reservoir: next-generation reservoir computing (a nonlinear vector autoregression over each scan line, bidirectional)
                or an echo state network driven by the fast channels in scan order, predicting what A misses
  C  erasure:   interpolate the remaining residual between kept lines (low spatial frequencies the BSD cannot see)
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from . import geometry as G


# ------------------------------------------------------------------------------------- inputs on the native AFM grid

def native_inputs(b, shift_px, basis_smooth=2.0):
    reg = b["reg"]["afm_to_sem"]
    sx, sy = reg["native_pixel_scale_ratio_sem_per_afm_x"], reg["native_pixel_scale_ratio_sem_per_afm_y"]
    tx, ty = reg["anchor_translation_sem_grid_pixels"]
    H, W = b["afm"].shape
    ya, xa = np.mgrid[0:H, 0:W].astype(float)
    ys, xs = sy * ya + ty + shift_px[0], sx * xa + tx + shift_px[1]
    n = b["se"].shape[0]
    valid = (ys >= 2) & (ys <= n - 3) & (xs >= 2) & (xs <= n - 3)

    def sample(img, blur=0.7):
        return map_coordinates(gaussian_filter(G.fill_nan(img), blur), [ys, xs], order=1, cval=np.nan)

    px = b["sem_px_um"]
    basis = G.height_basis(b["bsd"], px, smooth=basis_smooth, leak=True) + [G.fill_nan(b["fs_height"])]
    B = [sample(bk, 0.0) for bk in basis]
    q = {k: gaussian_filter(G.fill_nan(v) / np.nanmedian(v), 1.0) for k, v in b["bsd"].items()}
    s = q["NE"] + q["NW"] + q["SE"] + q["SW"]
    ch = {"S": s / np.median(s), "ex": (q["NE"] + q["SE"] - q["NW"] - q["SW"]) / s,
          "ny": (q["NE"] + q["NW"] - q["SE"] - q["SW"]) / s, "parity": (q["NE"] + q["SW"] - q["NW"] - q["SE"]) / s,
          "SE": G.fill_nan(b["se"]) / np.nanmedian(b["se"])}
    F = {k: sample(v) for k, v in ch.items()}
    return B, F, valid


# ------------------------------------------------------------------------------------- the three stages

def kept_rows(H, R, offset):
    return np.arange(offset % R, H, R)


def stage_a(B, target, train, order=2):
    """Physics: target ~ sum c_k B_k + polynomial(x, y), least squares on train pixels."""
    H, W = target.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    xx /= W; yy /= H
    poly = [np.ones_like(xx), xx, yy] + ([xx * xx, xx * yy, yy * yy] if order >= 2 else [])
    cols = [np.nan_to_num(bk) for bk in B] + poly
    M = np.stack([c[train] for c in cols], 1)
    c, *_ = np.linalg.lstsq(M, target[train], rcond=None)
    return sum(ci * col for ci, col in zip(c, cols))


def interp_rows(img_kept_rows, rows, H):
    """Linear interpolation along the slow axis between kept rows (per column); NaN-safe (NaN -> 0 residual)."""
    vals = np.nan_to_num(img_kept_rows)
    y = np.arange(H)
    k1 = np.clip(np.searchsorted(rows, y), 1, len(rows) - 1)
    k0 = k1 - 1
    r0, r1 = rows[k0], rows[k1]
    w = np.clip((y - r0) / np.maximum(r1 - r0, 1), 0, 1)[:, None]
    out = (1 - w) * vals[k0] + w * vals[k1]
    out[y < rows[0]] = vals[0]
    out[y > rows[-1]] = vals[-1]
    return out


def lag_features(F, K=8, step=2, quad=True, extra=None):
    """Next-generation reservoir features: each fast channel at lags -K..K along the scan line, plus quadratic
    monomials of the centre values and a constant. Computed once for the whole field (depends on fast channels only)."""
    chans = [np.nan_to_num((v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)) for v in F.values()]
    if extra is not None:
        chans += [np.nan_to_num((e - np.nanmean(e)) / (np.nanstd(e) + 1e-12)) for e in extra]
    feats = []
    for c in chans:
        for d in range(-K, K + 1, step):
            feats.append(np.roll(c, -d, axis=1))
    if quad:
        for i in range(len(chans)):
            for j in range(i, len(chans)):
                feats.append(chans[i] * chans[j])
    feats.append(np.ones_like(chans[0]))
    return np.stack(feats, -1).astype(np.float32)


def esn_states(F, N=300, rho=0.9, leak=0.3, in_scale=0.5, seed=0, extra=None):
    """Echo state network run along every scan line (all lines in parallel), forward and backward; states depend
    only on the fast channels, so they are computed once and every fold only refits the linear readout."""
    rng = np.random.default_rng(seed)
    chans = [np.nan_to_num((v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)) for v in F.values()]
    if extra is not None:
        chans += [np.nan_to_num((e - np.nanmean(e)) / (np.nanstd(e) + 1e-12)) for e in extra]
    U = np.stack(chans, -1)                                       # (H, W, C)
    H, Wd, C = U.shape
    Wr = rng.standard_normal((N, N)) * (rng.random((N, N)) < 0.05)
    Wr *= rho / np.max(np.abs(np.linalg.eigvals(Wr)))
    Win = rng.uniform(-in_scale, in_scale, (C + 1, N))
    out = []
    for direction in (1, -1):
        x = np.zeros((H, N))
        S = np.zeros((H, Wd, N), np.float32)
        cols = range(Wd) if direction == 1 else range(Wd - 1, -1, -1)
        for j in cols:
            u = np.concatenate([U[:, j, :], np.ones((H, 1))], 1)
            x = (1 - leak) * x + leak * np.tanh(u @ Win + x @ Wr)
            S[:, j, :] = x
        out.append(S)
    return np.concatenate(out + [np.ones((H, Wd, 1), np.float32)], -1)


def ridge_fit(X, y, lams=(1e-3, 1e-2, 1e-1, 1, 10, 100), groups=None):
    """Ridge readout; lambda by 2-fold cross-validation over groups (kept lines), training data only."""
    Xs, ys = X.astype(np.float64), y.astype(np.float64)
    best = None
    if groups is not None and len(np.unique(groups)) >= 4:
        g = np.unique(groups)
        fold = np.isin(groups, g[::2])
        for lam in lams:
            err = 0.0
            for tr, te in ((fold, ~fold), (~fold, fold)):
                A = Xs[tr]
                w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ ys[tr])
                err += np.mean((Xs[te] @ w - ys[te]) ** 2)
            if best is None or err < best[0]:
                best = (err, lam)
        lam = best[1]
    else:
        lam = 1.0
    w = np.linalg.solve(Xs.T @ Xs + lam * len(Xs) * np.eye(Xs.shape[1]), Xs.T @ ys)
    return w, lam


def decode(trace, B, feats, valid, R, offset, method="physics+rc+interp", Phi=None):
    """Decode the full height map from every R-th trace line (starting at `offset`) plus the fast channels."""
    H, W = trace.shape
    rows = kept_rows(H, R, offset)
    kept = np.zeros((H, W), bool); kept[rows] = True
    train = kept & valid & np.isfinite(trace)
    if method == "interp":
        return interp_rows(np.where(np.isfinite(trace), trace, 0)[rows], rows, H), rows
    hA = stage_a(B, trace, train)
    g = np.zeros_like(trace)
    if method in ("physics+rc+interp", "physics+norc-lag+interp") and Phi is not None:
        X = Phi[train]
        t = (trace - hA)[train]
        w, lam = ridge_fit(X, t, groups=np.nonzero(train)[0])
        g = (Phi.reshape(-1, Phi.shape[-1]) @ w).reshape(H, W)
    res = np.where(train, trace - hA - g, np.nan)
    return hA + g + interp_rows(res[rows], rows, H), rows


# ------------------------------------------------------------------------------------- scoring

def tile_rq(img, mask, tile):
    H, W = img.shape
    out = []
    for i in range(0, H - tile + 1, tile):
        for j in range(0, W - tile + 1, tile):
            m = mask[i:i + tile, j:j + tile]
            if m.mean() < 0.95:
                out.append(np.nan); continue
            v = img[i:i + tile, j:j + tile]
            yy, xx = np.mgrid[0:tile, 0:tile]
            A = np.stack([np.ones(m.sum()), xx[m], yy[m]], 1)
            c, *_ = np.linalg.lstsq(A, v[m], rcond=None)
            out.append(float(np.std(v[m] - A @ c)))
    return np.array(out)


def native_inputs_map(bsd, se, fs_height, sem_px, ys, xs, basis_smooth=2.0):
    """Same inputs as native_inputs for any sample, given the native-pixel -> SEM-pixel coordinates (ys, xs)."""
    n = se.shape[0]
    valid = (ys >= 2) & (ys <= n - 3) & (xs >= 2) & (xs <= n - 3)

    def sample(img, blur=0.7):
        return map_coordinates(gaussian_filter(G.fill_nan(img), blur), [ys, xs], order=1, cval=np.nan)

    basis = G.height_basis(bsd, sem_px, smooth=basis_smooth, leak=True) + [G.fill_nan(fs_height)]
    B = [sample(bk, 0.0) for bk in basis]
    q = {k: gaussian_filter(G.fill_nan(v) / np.nanmedian(v), 1.0) for k, v in bsd.items()}
    s = q["NE"] + q["NW"] + q["SE"] + q["SW"]
    ch = {"S": s / np.median(s), "ex": (q["NE"] + q["SE"] - q["NW"] - q["SW"]) / s,
          "ny": (q["NE"] + q["NW"] - q["SE"] - q["SW"]) / s, "parity": (q["NE"] + q["SW"] - q["NW"] - q["SE"]) / s,
          "SE": G.fill_nan(se) / np.nanmedian(se)}
    F = {k: sample(v) for k, v in ch.items()}
    return B, F, valid
