"""Repo banner from the real data: the parity check lighting up at the brass pit, the EDS phase map decoded from
1/30 of the dwell, and the AFM surface decoded from 1 line in 30."""
import pickle, numpy as np, cairocffi as cairo
from pathlib import Path
import matplotlib
from scipy.ndimage import gaussian_filter, zoom
ROOT = Path(__file__).resolve().parents[1]
M = pickle.load(open(ROOT / "work" / "fig_maps.pkl", "rb"))
E, A = M["eds"], M["afm"]
W, H = 2400, 760
BG = (12 / 255, 10 / 255, 30 / 255)


def rgba(img, cmap, lo=1, hi=99, mask=None):
    v = img[np.isfinite(img)]
    a, b = np.percentile(v, lo), np.percentile(v, hi)
    x = np.clip((np.nan_to_num(img, nan=a) - a) / (b - a + 1e-12), 0, 1)
    out = (matplotlib.colormaps[cmap](x) * 255).astype(np.uint8)
    if mask is not None:
        out[~mask] = (np.array(BG + (1,)) * 255).astype(np.uint8)
    return out


def surface(arr, size):
    arr = zoom(arr, (size / arr.shape[0], size / arr.shape[1], 1), order=0 if arr.shape[0] < 200 else 1)
    arr = np.ascontiguousarray(arr[:size, :size])
    bgra = np.zeros((size, size, 4), np.uint8)
    bgra[..., 0], bgra[..., 1], bgra[..., 2], bgra[..., 3] = arr[..., 2], arr[..., 1], arr[..., 0], 255
    return cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, size, size, size * 4)


m = A["valid"]
syn = np.abs(gaussian_filter(np.nan_to_num(A["parity"] - gaussian_filter(np.nan_to_num(A["parity"]), 20)), 1.0))
t1 = rgba(np.where(m, syn, np.nan), "inferno", 1, 99.5, m)
ph = np.zeros(E["ec30"].shape + (4,), np.uint8); ph[...] = (59, 28, 107, 255); ph[E["ec30"]] = (252, 166, 54, 255)
t3 = rgba(np.where(m, A["dec"], np.nan), "magma", 1, 99, m)
S = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
c = cairo.Context(S)
c.set_source_rgb(*BG); c.paint()
size, top, gap, x0 = 430, 140, 30, 1010
for k, (tile, cap) in enumerate(((t1, "parity check fires at the pit"), (ph, "EDS phases from 1/30 of the dwell"), (t3, "AFM from 1 line in 30"))):
    x = x0 + k * (size + gap)
    c.save(); c.rectangle(x, top, size, size); c.clip()
    c.set_source_surface(surface(tile, size), x, top); c.paint(); c.restore()
    c.set_source_rgba(0.93, 0.91, 0.96, 0.85); c.select_font_face("Inter", 0, 0); c.set_font_size(24)
    c.move_to(x, top + size + 40); c.show_text(cap)
g = cairo.LinearGradient(880, 0, 1000, 0); g.add_color_stop_rgba(0, *BG, 1); g.add_color_stop_rgba(1, *BG, 0)
c.set_source(g); c.rectangle(880, 0, 120, H); c.fill()
c.set_source_rgb(0.93, 0.91, 0.96); c.select_font_face("Inter Display", 0, 1); c.set_font_size(76)
for i, line in enumerate(("Find It,", "Measure It,", "Prove It.")):
    c.move_to(80, 200 + i * 92); c.show_text(line)
c.select_font_face("Inter", 0, 0); c.set_font_size(30); c.set_source_rgba(0.93, 0.91, 0.96, 0.8)
c.move_to(82, 520); c.show_text("The microscope is a code.")
c.move_to(82, 560); c.show_text("Decode it faster, and prove it in Lean.")
chips = ("100× EDS", "30× AFM pit depth", "333/333 files", "Hanah Rahman")
x = 82
c.set_font_size(24)
for i, t in enumerate(chips):
    w = c.text_extents(t)[4] + 36
    col = (222 / 255, 73 / 255, 104 / 255) if i < 2 else (140 / 255, 41 / 255, 129 / 255)
    c.set_source_rgba(*col, 0.95)
    r, y = 22, 610
    c.new_sub_path(); c.arc(x + w - r, y + r, r, -1.5708, 1.5708); c.arc(x + r, y + r, r, 1.5708, 4.7124); c.close_path(); c.fill()
    c.set_source_rgb(1, 1, 1); c.move_to(x + 18, y + 30); c.show_text(t)
    x += w + 14
S.write_to_png(str(ROOT / "assets" / "banner.png"))
print("banner written")
