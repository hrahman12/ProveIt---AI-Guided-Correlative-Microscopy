"""Loaders for the three Quantum Design FusionScope packages (challenge 1.22).

The raw data are not redistributed. Point LEANSCOPE_DATA at the folder where the organizers' zip was unpacked
(the folder that holds the three FusionScope_Hackathon_* directories).
"""
import json, os
from pathlib import Path
import numpy as np
import tifffile

DATA = Path(os.environ.get("LEANSCOPE_DATA", Path(__file__).resolve().parents[1] / "data" / "raw"))


def _root(prefix):
    hits = sorted(p for p in DATA.glob(f"{prefix}*") if p.is_dir())
    if not hits:
        raise FileNotFoundError(f"{prefix}* not found under {DATA} (set LEANSCOPE_DATA)")
    r = hits[0]
    inner = [q for q in r.iterdir() if q.is_dir() and (q / "data").exists()]
    return inner[0] if inner else r


def ld(p):
    p = Path(p)
    return (np.load(p) if p.suffix == ".npy" else tifffile.imread(p)).astype(np.float64)


def brass():
    d = _root("FusionScope_Hackathon_Brass") / "data" / "Brass"
    s = d / "SEM_BSD_AFM"
    reg = json.load(open(d / "metadata" / "cross_modal_registration.json"))
    out = dict(name="brass", dir=d,
               se=ld(s / "sem_secondary_electron.tif"),
               bsd={q: ld(s / f"bsd_{q}.tif") for q in ("NE", "NW", "SE", "SW")},
               fs_composition=ld(s / "composition_processed.tif"),
               fs_height=ld(s / "height_shape_from_shading_processed.tif"),          # um, on the SEM grid
               afm_on_sem=ld(s / "afm_height_retrace_processed_feature_aligned_to_sem.npy"),   # um, NaN outside
               afm_trace_on_sem=ld(s / "afm_height_trace_processed_feature_aligned_to_sem.npy"),
               afm=ld(s / "afm_height_retrace_processed.tif"), afm_trace=ld(s / "afm_height_trace_processed.tif"),
               eds_Cu=ld(d / "EDS" / "eds_Cu_element_map.tif"), eds_Zn=ld(d / "EDS" / "eds_Zn_element_map.tif"),
               eds_Cu_on_sem=ld(d / "EDS" / "eds_Cu_map_on_sem_grid.npy"), eds_Zn_on_sem=ld(d / "EDS" / "eds_Zn_map_on_sem_grid.npy"),
               eds_cube=np.load(d / "EDS" / "eds_spectral_cube_counts.npy", mmap_mode="r"),
               eds_energy=np.load(d / "EDS" / "eds_spectral_energy_eV.npy"),
               eds_point=np.load(d / "EDS" / "eds_point_spectrum_counts.npy"),
               eds_point_energy=np.load(d / "EDS" / "eds_point_spectrum_energy_eV.npy"),
               reg=reg)
    sx = reg["eds6_to_sem5"]["sem5_extent_um"]["x"]
    out["sem_px_um"] = (sx[1] - sx[0]) / 1000.0                     # 27.9 nm
    out["afm_px_um"] = out["sem_px_um"] * reg["afm_to_sem"]["native_pixel_scale_ratio_sem_per_afm_x"]
    ex = reg["eds6_to_sem5"]["eds_map_extent_um"]["x"]
    out["eds_px_um"] = (ex[1] - ex[0]) / out["eds_Cu"].shape[1]       # 444 nm
    return out


def polymer():
    d = _root("FusionScope_Hackathon_Polymer") / "data" / "Polymer"
    f = d / "fine_area" / "SEM_BSD_AFM"
    reg = json.load(open(d / "metadata" / "registration_and_limitations.json"))
    m = reg["main_field"]
    out = dict(name="polymer", dir=d,
               se=ld(f / "sem_se_15kV.tif"), se_7p5=ld(f / "sem_se_7p5kV.tif"),
               bsd={q: ld(f / f"bsd_{q.lower()}.tif") for q in ("NE", "NW", "SE", "SW")},
               fs_composition=ld(f / "bsd_composition.tif"), fs_height=ld(f / "bsd_height_shape_from_shading.tif"),
               afm=ld(f / "afm_topography_retrace_processed.tif"), afm_trace=ld(f / "afm_topography_trace_processed.tif"),
               fire_topo=ld(f / "fire_topography_retrace_processed.tif"),
               stiffness=ld(f / "fire_stiffness_retrace.tif"), stiffness_trace=ld(f / "fire_stiffness_trace.tif"),
               adhesion=ld(f / "fire_adhesion_retrace.tif"), adhesion_trace=ld(f / "fire_adhesion_trace.tif"),
               eds_cube=np.load(d / "fine_area" / "EDS" / "eds_spectral_cube_counts.npy", mmap_mode="r"),
               eds_energy=np.load(d / "fine_area" / "EDS" / "eds_spectral_energy_eV.npy"),
               reg=reg)
    out["sem_px_um"] = m["sem_region"]["regionWidth"] / 1000.0          # 40 nm
    out["afm_px_um"] = m["afm_region"]["regionWidth"] / 500.0           # 44 nm
    out["afm_nominal_offset_um"] = (m["afm_region"]["regionXOrigin"] - m["sem_region"]["regionXOrigin"],
                                    m["afm_region"]["regionYOrigin"] - m["sem_region"]["regionYOrigin"])
    out["eds_px_um"] = m["eds_region"]["regionWidth"] / out["eds_cube"].shape[1]
    return out


def wire():
    d = _root("FusionScope_Hackathon_Superconducting_Wire") / "data" / "Superconducting_Wire"
    a = d / "AFM_SEM_EDS"
    meta = json.load(open(d / "metadata" / "dataset_metadata.json"))
    out = dict(name="wire", dir=d, meta=meta,
               se60=ld(a / "se_60um_4000px.tif"),
               eds60={el: ld(a / f"eds_{el}_60um_1000px.tif") for el in ("Cu", "Nb", "Sn", "Ta")},
               afm20=ld(a / "afm_topography_retrace_20um_500px.tif"), phase20=ld(a / "afm_phase_retrace_20um_500px.tif"),
               afm_file60=ld(a / "afm_topography_retrace_60um_500px.tif"),
               se700=ld(a / "se_700um_1000px.tif"),
               eds700={el: ld(a / f"eds_{el}_700um_1000px.tif") for el in ("C", "N", "O", "Al", "Si", "Cu", "Nb", "Sn")})
    out["se60_px_um"] = 60.0 / 4000
    out["eds60_px_um"] = 60.0 / 1000
    out["afm20_px_um"] = 20.0 / 500
    out["px700_um"] = 700.0 / 1000
    return out
