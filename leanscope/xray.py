"""X-ray line windows for the EDS spectral cubes, and the backscatter physics used to explain BSD contrast.

Only physical constants live here (characteristic line energies, atomic numbers and weights); every measured
quantity comes from the challenge package.
"""
import numpy as np

# characteristic line energies, keV (standard tables)
LINES = {
    "C Ka": 0.277, "N Ka": 0.392, "O Ka": 0.525, "Na Ka": 1.041, "Mg Ka": 1.254, "Al Ka": 1.487, "Si Ka": 1.740,
    "P Ka": 2.013, "S Ka": 2.307, "Cl Ka": 2.622, "K Ka": 3.313, "Ca Ka": 3.690, "Ti Ka": 4.511, "Cr Ka": 5.415,
    "Mn Ka": 5.899, "Fe Ka": 6.404, "Co Ka": 6.930, "Ni Ka": 7.478,
    "Cu La": 0.930, "Cu Ka": 8.048, "Cu Kb": 8.905, "Zn La": 1.012, "Zn Ka": 8.639, "Zn Kb": 9.572,
    "Nb La": 2.166, "Nb Ka": 16.615, "Sn La": 3.444, "Sn Lb": 3.663, "Ta Ma": 1.710, "Ta La": 8.146,
    "Pb Ma": 2.346, "Pb La": 10.551, "Ag La": 2.984, "Sb La": 3.605,
}
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "Si": 14, "Cu": 29, "Zn": 30, "Nb": 41, "Sn": 50, "Ta": 73}
A = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Si": 28.086, "Cu": 63.546, "Zn": 65.38, "Nb": 92.906,
     "Sn": 118.71, "Ta": 180.95}


def window(E_eV, center_keV, fwhm_keV=None):
    """Boolean energy window around a line: +-1 FWHM of a Si-drift detector (FWHM ~ 2.45*sqrt(2.5^2+...))."""
    e = E_eV / 1000.0
    if fwhm_keV is None:
        fwhm_keV = 2.355 * np.sqrt((0.120 / 2.355) ** 2 * 1.0 + 0.00379 * 0.115 * center_keV / 2.355 ** 0)  # ~0.12 keV at Mn Ka
        fwhm_keV = max(0.06, min(0.2, 0.06 + 0.012 * center_keV))
    return np.abs(e - center_keV) <= fwhm_keV


def line_counts(cube, E_eV, line, bg=True):
    """Net counts per pixel in a line window, with a linear background from two side windows."""
    c = 1000 * LINES[line]
    w = window(E_eV, LINES[line])
    width = w.sum()
    sig = cube[..., w].sum(-1)
    if not bg:
        return sig, np.sqrt(np.maximum(sig, 1))
    de = E_eV[1] - E_eV[0]
    lo = (E_eV < c - 1000 * 0.25) & (E_eV >= c - 1000 * 0.25 - width * de)
    hi = (E_eV > c + 1000 * 0.25) & (E_eV <= c + 1000 * 0.25 + width * de)
    b = 0.5 * (cube[..., lo].sum(-1) + cube[..., hi].sum(-1)) * width / max(1, 0.5 * (lo.sum() + hi.sum()))
    net = sig - b
    return net, np.sqrt(np.maximum(sig + b, 1))


def eta(Zn):
    """Backscatter coefficient of a pure element (Reuter 1972 polynomial, valid ~Z 6-80, 10-30 keV)."""
    Zn = np.asarray(Zn, float)
    e = -0.0254 + 0.016 * Zn - 1.86e-4 * Zn ** 2 + 8.3e-7 * Zn ** 3
    return np.where(Zn < 3, 0.0, e)


def eta_compound(atom_frac):
    """Mass-fraction-weighted backscatter coefficient (Castaing's rule) from atomic fractions {el: x}."""
    m = {el: x * A[el] for el, x in atom_frac.items()}
    tot = sum(m.values())
    return float(sum((m[el] / tot) * eta(Z[el]) for el in atom_frac))
