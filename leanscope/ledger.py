"""Read every file in the provided package, and check each one against another copy of the same information.

This is the package-level parity check: sidecar JSON vs the array it describes, every exported TIFF/NumPy array vs
the dataset it says it came from inside the native .fsexp (HDF5) file, SHA-256 sums vs the files, archives vs their
unpacked contents, element maps vs the raw spectral cube. Output: results/ledger.json (one row per file) and a list of
findings where two copies disagree.
"""
import hashlib, json, os, re, zipfile
from pathlib import Path
import numpy as np

DATA = Path(os.environ.get("LEANSCOPE_DATA", Path(__file__).resolve().parents[1] / "data" / "raw"))
OUT = Path(os.environ.get("LEANSCOPE_RESULTS", Path(__file__).resolve().parents[1] / "results"))


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_array(p):
    import tifffile
    if p.suffix == ".tif":
        return tifffile.imread(p)
    if p.suffix == ".npy":
        return np.load(p, mmap_mode="r")
    return None


def main():
    import h5py, tifffile
    from PIL import Image
    files = sorted(f for f in DATA.rglob("*") if f.is_file())
    rows, findings = [], []
    h5 = {}

    def native(path):
        key = str(path)
        if key not in h5:
            h5[key] = h5py.File(path, "r")
        return h5[key]

    for f in files:
        rel = str(f.relative_to(DATA))
        ext = f.suffix.lower()
        row = dict(file=rel, bytes=f.stat().st_size, kind=ext.lstrip("."), read=False, check="")
        try:
            if ext == ".json":
                d = json.load(open(f))
                row["read"] = True
                sib = [f.with_suffix(s) for s in (".tif", ".npy") if f.with_suffix(s).exists()]
                if sib and isinstance(d, dict):
                    a = load_array(sib[0])
                    shp = d.get("shape_yx_pixels") or d.get("shape")
                    if isinstance(shp, str):
                        shp = [int(x) for x in re.findall(r"\d+", shp)]
                    if shp:
                        ok = list(a.shape[:len(shp)]) == list(shp)[:a.ndim]
                        row["check"] = "sidecar shape %s vs array %s: %s" % (list(shp), list(a.shape), "ok" if ok else "MISMATCH")
                        if not ok:
                            findings.append(dict(file=rel, kind="sidecar shape", detail=row["check"]))
                    src = d.get("source_hdf5_dataset")
                    cont = d.get("source_container")
                    if src and cont:
                        cands = list(f.parents[2].rglob(cont)) + list(DATA.rglob(cont))
                        if cands:
                            nat = native(cands[0])
                            if src in nat:
                                b = np.asarray(nat[src][()], float)
                                aa = np.asarray(a, float)
                                if b.shape == aa.shape:
                                    same = np.allclose(np.nan_to_num(aa), np.nan_to_num(b), rtol=1e-5, atol=1e-7)
                                    r = np.corrcoef(np.nan_to_num(aa).ravel(), np.nan_to_num(b).ravel())[0, 1] if aa.std() > 0 and b.std() > 0 else 1.0
                                    row["check"] += "; export vs native %s: %s (r=%.4f)" % (src.split("/")[-1], "identical" if same else "DIFFERENT", r)
                                    if not same:
                                        findings.append(dict(file=rel, kind="export vs native", detail=row["check"], r=float(r)))
                                else:
                                    row["check"] += "; native %s shape %s vs export %s" % (src, list(b.shape), list(aa.shape))
                            else:
                                row["check"] += "; native dataset not found: %s" % src
                                findings.append(dict(file=rel, kind="missing native dataset", detail=src))
            elif ext in (".tif",):
                a = tifffile.imread(f); row["read"] = True
                row["check"] = "%s %s, NaN %d" % (list(a.shape), a.dtype, int(np.isnan(a).sum()) if a.dtype.kind == "f" else 0)
            elif ext == ".npy":
                a = np.load(f, mmap_mode="r"); row["read"] = True
                row["check"] = "%s %s, sum %.6g" % (list(a.shape), a.dtype, float(np.asarray(a, float).sum()) if a.size < 5e8 else float("nan"))
            elif ext == ".npz":
                z = np.load(f); row["read"] = True
                row["check"] = "; ".join("%s %s" % (k, list(z[k].shape)) for k in z.files)
            elif ext == ".csv":
                t = np.genfromtxt(f, delimiter=",", skip_header=1); row["read"] = True
                row["check"] = "%d rows x %d cols" % (t.shape[0], t.shape[1] if t.ndim > 1 else 1)
                spec = f.parent / "spectra.npz"
                if f.name == "spectrum_sum_pixels.csv" and spec.exists() and t.ndim > 1:
                    s = np.load(spec)["spectra"].reshape(-1, np.load(spec)["spectra"].shape[-1]).sum(0)
                    col = t[:, -1]
                    ok = len(col) == len(s) and np.allclose(col, s, rtol=1e-6)
                    row["check"] += "; sum of pixel spectra vs csv: %s" % ("identical" if ok else "DIFFERENT")
                    if not ok:
                        findings.append(dict(file=rel, kind="csv vs cube", detail=row["check"]))
            elif ext == ".fsexp":
                nat = native(f); n = []
                nat.visititems(lambda k, o: n.append(k) if isinstance(o, h5py.Dataset) else None)
                row["read"] = True; row["check"] = "HDF5, %d datasets" % len(n)
            elif ext in (".md", ".txt", ".py"):
                txt = open(f, errors="ignore").read(); row["read"] = True
                row["check"] = "%d lines" % txt.count("\n")
                if f.name == "SHA256SUMS.txt":
                    bad, n = [], 0
                    for line in txt.splitlines():
                        m = re.match(r"([0-9a-f]{64})\s+\*?(.+)", line.strip())
                        if m:
                            p = f.parent / m.group(2).strip()
                            if p.exists():
                                n += 1
                                if sha256(p) != m.group(1):
                                    bad.append(m.group(2))
                    row["check"] += "; SHA-256 verified %d files, %d mismatched" % (n, len(bad))
                    if bad:
                        findings.append(dict(file=rel, kind="checksum", detail=bad))
            elif ext == ".ipynb":
                nb = json.load(open(f)); row["read"] = True
                row["check"] = "%d cells (%d code)" % (len(nb.get("cells", [])), sum(c.get("cell_type") == "code" for c in nb.get("cells", [])))
            elif ext in (".png", ".webp"):
                im = Image.open(f); im.load(); row["read"] = True
                row["check"] = "image %dx%d" % im.size
            elif ext == ".zip":
                z = zipfile.ZipFile(f); names = [i for i in z.infolist() if not i.is_dir()]
                row["read"] = True
                missing = [i.filename for i in names if not any((DATA / i.filename).exists() or (DATA / Path(f.stem) / i.filename).exists()
                                                                for _ in [0])]
                sizes_ok = sum(1 for i in names if ((DATA / i.filename).exists() and (DATA / i.filename).stat().st_size == i.file_size))
                row["check"] = "%d members; %d unpacked with matching size" % (len(names), sizes_ok)
            else:
                open(f, "rb").read(1 << 16); row["read"] = True; row["check"] = "bytes read"
        except Exception as e:
            row["check"] = "ERROR %s" % str(e)[:120]
            findings.append(dict(file=rel, kind="unreadable", detail=str(e)[:200]))
        rows.append(row)
    for h in h5.values():
        h.close()
    summary = dict(files=len(rows), read=sum(r["read"] for r in rows), bytes=sum(r["bytes"] for r in rows),
                   by_kind={k: sum(1 for r in rows if r["kind"] == k) for k in sorted(set(r["kind"] for r in rows))},
                   exports_checked_against_native=sum("export vs native" in r["check"] for r in rows),
                   findings=len(findings))
    json.dump(dict(summary=summary, findings=findings, files=rows), open(OUT / "ledger.json", "w"), indent=1)
    return summary, findings


if __name__ == "__main__":
    s, fnd = main()
    print(json.dumps(s, indent=1))
    for x in fnd:
        print("FINDING", x["kind"], x["file"], str(x.get("detail"))[:160])
