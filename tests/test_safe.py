"""SAFE dispersion against the exact Rayleigh-Lamb roots of an isotropic plate, and its group velocity against a
finite difference of the dispersion curve."""
import numpy as np
from scipy.optimize import brentq
from bcs.safe import Safe

E, NU, RHO, H = 70e9, 0.33, 2700.0, 2e-3
CL = np.sqrt(E * (1 - NU) / (RHO * (1 + NU) * (1 - 2 * NU))); CT = np.sqrt(E / (2 * (1 + NU) * RHO))


def rl(cp, f, sym):
    w = 2 * np.pi * f; k = w / cp; p2 = (w / CL) ** 2 - k * k; q2 = (w / CT) ** 2 - k * k
    p = np.sqrt(p2 + 0j); q = np.sqrt(q2 + 0j); d = H / 2
    tq = np.tan(q * d) / q; tp = np.tan(p * d) / p                 # real for real or imaginary p, q
    if sym:      # tan(qd)/q + 4 k^2 p tan(pd) / (q^2 - k^2)^2 = 0, multiplied through
        v = tq * (q * q - k * k) ** 2 + 4 * k * k * (p * p) * tp
    else:        # q tan(qd) + (q^2 - k^2)^2 tan(pd) / (4 k^2 p) = 0, multiplied by 4 k^2
        v = 4 * k * k * (q * q) * tq + (q * q - k * k) ** 2 * tp
    return float(np.real(v))


def root(f, sym, lo, hi):
    c = np.linspace(lo, hi, 4000); v = [rl(x, f, sym) for x in c]
    for a, b, va, vb in zip(c[:-1], c[1:], v[:-1], v[1:]):
        if np.sign(va) != np.sign(vb):
            r = brentq(rl, a, b, args=(f, sym))
            if abs(rl(r, f, sym)) < 1e-6 * (abs(va) + abs(vb)):        # a root, not a pole of tan
                return r


def test_isotropic_phase_speeds():
    S = Safe(isotropic=(E, NU, RHO, H), n_el=2)
    for f in (50e3, 150e3, 250e3):
        cpA = root(f, False, 200, CT * 0.999); cpS = root(f, True, CT * 1.01, CL * 0.999)
        assert abs(S.group(f, 0.3, "A0")[0] / cpA - 1) < 2e-3, (f, S.group(f, 0.3, "A0")[0], cpA)
        assert abs(S.group(f, 0.3, "S0")[0] / cpS - 1) < 2e-3, (f, S.group(f, 0.3, "S0")[0], cpS)


def test_group_is_derivative():
    S = Safe(n_el=2)
    for br in ("S0", "A0"):
        f = 100e3; th = 0.4; _, cg = S.group(f, th, br)
        k1, k2 = S.k_at(f * 0.999, th, br), S.k_at(f * 1.001, th, br)
        cg_fd = 2 * np.pi * f * 0.002 / (k2 - k1)      # projection of the group velocity on the wave normal
        assert abs((cg @ [np.cos(th), np.sin(th)]) / cg_fd - 1) < 2e-3
