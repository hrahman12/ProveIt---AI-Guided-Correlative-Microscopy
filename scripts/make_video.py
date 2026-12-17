"""Two-minute video from the real-data figures: one 1920x1080 still per scene, drawn with cairo, encoded once each,
joined with the concat demuxer."""
import subprocess, os, sys
from pathlib import Path
import cairocffi as cairo
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "assets"
OUT = ROOT / "work" / "video"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080
BG = (12 / 255, 10 / 255, 30 / 255)
FG = (0.93, 0.91, 0.96)
MUTE = (0.61, 0.58, 0.72)
PINK = (222 / 255, 73 / 255, 104 / 255)
ORANGE = (252 / 255, 166 / 255, 54 / 255)


def surface_from_png(path, maxw, maxh):
    im = Image.open(path).convert("RGBA")
    s = min(maxw / im.width, maxh / im.height)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    a = np.asarray(im)
    bgra = np.zeros_like(a)
    bgra[..., 0], bgra[..., 1], bgra[..., 2], bgra[..., 3] = a[..., 2], a[..., 1], a[..., 0], a[..., 3]
    return cairo.ImageSurface.create_for_data(bytearray(bgra.tobytes()), cairo.FORMAT_ARGB32, im.width, im.height, im.width * 4), im.width, im.height


def text(c, s, x, y, size, col=FG, bold=False, face="Inter"):
    if s.startswith("theorem"):
        face, bold = "DejaVu Sans Mono", False
    c.select_font_face(face, 0, 1 if bold else 0)
    c.set_font_size(size)
    c.set_source_rgb(*col)
    c.move_to(x, y)
    c.show_text(s)
    return c.text_extents(s)[4]


def frame(name, title=None, kicker=None, image=None, lines=(), big=None, img_box=(120, 220, 1680, 700), line_y=None, accent=PINK):
    S = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    c = cairo.Context(S)
    c.set_source_rgb(*BG); c.paint()
    if kicker:
        text(c, kicker, 120, 110, 30, accent, bold=True)
    if title:
        text(c, title, 120, 175, 54, FG, bold=True, face="Inter Display")
    if big:
        for i, (s, size, col, bold) in enumerate(big):
            text(c, s, 120, 330 + sum(b[1] * 1.45 for b in big[:i]), size, col, bold, "Inter Display" if bold else "Inter")
    first = H - 95 - 50 * (len(lines) - 1)                      # captions anchored above the footer
    if image:
        avail = (first - 50) - img_box[1]
        surf, w, h = surface_from_png(A / image, img_box[2], min(img_box[3], avail))
        x = (W - w) // 2
        c.set_source_surface(surf, x, img_box[1]); c.paint()
    y = line_y if line_y else first
    for s in lines:
        if s.startswith("! "):
            text(c, s[2:], 120, y, 34, ORANGE, bold=True)
        else:
            text(c, s, 120, y, 32, FG)
        y += 50
    text(c, "Find It, Measure It, Prove It  ·  Hanah Rahman  ·  MIC Hackathon 3, challenge 1.22", 120, H - 40, 22, MUTE)
    p = OUT / (name + ".png")
    S.write_to_png(str(p))
    return p


SCENES = [
    ("s01", 8, dict(big=[("Find It, Measure It, Prove It.", 96, FG, True), ("The microscope is a code.", 56, PINK, True),
                         ("Decode it faster, and prove it in Lean 4.", 44, FG, False), ("", 30, FG, False),
                         ("Quantum Design FusionScope: SEM + AFM + EDS on brass, a polymer blend and a Nb₃Sn wire", 32, MUTE, False)])),
    ("s02", 10, dict(kicker="THE PROBLEM", title="The slow probes are the expensive part",
                     big=[("A full AFM scan of a 24 µm field: 500 lines, 16.7 minutes.", 46, FG, False),
                          ("A clean EDS map: a long dwell on every pixel.", 46, FG, False),
                          ("Can we get the same answer in a fraction of the time,", 46, ORANGE, True),
                          ("and prove it is the same?", 46, ORANGE, True)])),
    ("s03", 14, dict(kicker="THE IDEA", title="The instrument already measures everything twice", image="fig_code.png", img_box=(0, 210, 1700, 700),
                     lines=["4 BSD quadrants carry 3 signals + 1 parity check  ·  trace and retrace repeat every AFM line",
                            "K and L X-ray lines repeat every element  ·  where copies disagree, the syndrome fires"])),
    ("s04", 12, dict(kicker="PROVED IN LEAN 4", title="Codes, not heuristics",
                     big=[("theorem shading_is_codeword : (encode c gx gy).parity = 0", 34, ORANGE, False),
                          ("theorem syndrome_detects : q.parity ≠ 0 → ∀ c gx gy, q ≠ encode c gx gy", 34, ORANGE, False),
                          ("theorem median3_corrects_one : median3 v v e = v", 34, ORANGE, False),
                          ("theorem two_copies_cannot_correct : f a b ≠ a ∨ f a b ≠ b", 34, ORANGE, False),
                          ("theorem no_flip_yes_to_no : an error below 1σ never flips a verdict", 34, ORANGE, False),
                          ("", 30, FG, False),
                          ("Python measures. Lean decides every verdict and every speed-up.", 40, FG, True)])),
    ("s05", 16, dict(kicker="EDS ON BRASS", title="1/30 of the dwell: same phases, same compositions", image="fig_eds.png", img_box=(0, 200, 1700, 690),
                     lines=["! Exact: Poisson counts thinned to 1/30, scored on the other 29/30 (independent)",
                            "Zn fraction 0.3367 ± 0.0021 and 0.4008 ± 0.0025 vs 0.3378 and 0.4007 from the other 29/30",
                            "Self-check flags 57% of pixels, holding 98.9% of its mistakes  ·  THRML p-bits: 99.7% same map"])),
    ("s06", 16, dict(kicker="AFM ON BRASS", title="1 line in 30: the pit's depth comes back", image="fig_afm.png", img_box=(0, 200, 1700, 690),
                     lines=["! 17 lines instead of 500: 34 seconds instead of 16.7 minutes",
                            "Pit depth off by 10.1 nm, inside the scan's own 12.3 nm trace/retrace spread",
                            "Pixel-exact height needs ~2×; reservoir computing adds nothing measurable here"])),
    ("s07", 13, dict(kicker="CERTIFIED", title="What Lean signs off", image="fig_certificates.png", img_box=(0, 200, 1700, 740),
                     lines=["100× EDS composition and phase identity  ·  30× AFM pit depth  ·  10× task-3 measurement plan",
                            "5× roughness  ·  1–2× pixel-exact images: no free lunch, and we say so"])),
    ("s08", 11, dict(kicker="ERROR CORRECTION, LITERALLY", title="Seven errors in the challenge package itself", image="fig_package.png", img_box=(0, 210, 1700, 560),
                     lines=["Brass AFM overlay off 2.4 µm (r 0.20 → 0.92)  ·  brass EDS position off 4.9 µm",
                            "Polymer EDS labels one element low  ·  the wire's '60 µm' AFM is the 20 µm scan",
                            "All 333 files read  ·  a script applies all seven fixes and re-checks each one"])),
    ("s09", 12, dict(kicker="HONEST LIMITS", title="What this does not show",
                     big=[("Fast scans are simulated from real data: no creep, re-engagement or charging.", 38, FG, False),
                          ("One field per sample. Polymer and wire transfer: 2× and 5×.", 38, FG, False),
                          ("Lean proves the decision rules, not the physics behind the numbers.", 38, FG, False),
                          ("The redundancy does the work. The reservoir is an equalizer that had little to fix.", 38, ORANGE, True)])),
    ("s10", 8, dict(big=[("Find it. Measure it. Prove it.", 88, FG, True), ("", 20, FG, False),
                         ("github.com/hrahman12/ProveIt---AI-Guided-Correlative-Microscopy", 40, PINK, True),
                         ("Hanah Rahman  ·  MIC Hackathon 3, challenge 1.22", 36, MUTE, False)])),
]


def build(only=None, scenes=None):
    """only="frames": draw the stills only. scenes: names to draw and encode again; the other scenes reuse their
    encoded files from the last full build."""
    files = []
    for name, dur, kw in SCENES:
        if scenes and name not in scenes:
            files.append(OUT / (name + ".mp4"))
            continue
        p = frame(name, **kw)
        if only:
            continue
        tmp, mp4 = OUT / (name + ".tmp.mp4"), OUT / (name + ".mp4")
        vf = "format=yuv420p,loop=-1:1,trim=duration=%g,fade=in:st=0:d=0.5,fade=out:st=%g:d=0.5" % (dur, dur - 0.5)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(p), "-vf", vf, "-r", "30",
                        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(tmp)], check=True)
        os.replace(tmp, mp4)
        files.append(mp4)
    if only:
        return
    lst = OUT / "list.txt"
    lst.write_text("".join("file '%s'\n" % f for f in files))
    final = ROOT / "docs" / "ProveIt_2min.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(final)], check=True)
    print("video:", final, "%.1f MB" % (final.stat().st_size / 1e6))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--scenes":
        build(scenes=set(args[1].split(",")))
    else:
        build(only="frames" if args else None)
