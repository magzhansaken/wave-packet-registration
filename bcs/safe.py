"""Semi-analytical finite element (SAFE) dispersion of the laminate: three-dimensional elasticity through the thickness.

Used in revision 1 to check the group velocities of the first-order shear deformation model (bcs/system.py) that place
the packet windows. Displacement u(x, y, z, t) = U(z) exp(i (k1 x + k2 y - w t)); quadratic Lagrange elements through the
thickness (n_el per ply), three displacement components per node. For a real in-plane wave vector k the stiffness
K(k) = K0 + k_a K1a + k_a k_b K2ab is Hermitian, so w^2 are the eigenvalues of (K, M). Group velocity by Hellmann-Feynman:
d w / d k_a = U^H (dK/dk_a) U / (2 w U^H M U).
Modes are told apart by symmetry about the mid-plane (the laminate is symmetric): A0 is the lowest antisymmetric branch
(u_z even), S0 and SH0 the two lowest symmetric branches; S0 is the one polarised along k."""
import functools
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from .laminate import M21_T700, LAYUP_OGW1

# Voigt order: 11, 22, 33, 23, 13, 12
GP = np.array([-np.sqrt(3 / 5), 0.0, np.sqrt(3 / 5)]); GW = np.array([5 / 9, 8 / 9, 5 / 9])


def ply_C(m, theta_deg):
    """3D stiffness (Voigt 6x6) of an orthotropic ply rotated by theta about z."""
    C = np.zeros((6, 6))
    C[0, 0], C[1, 1], C[2, 2] = m["C11"], m["C22"], m["C33"]
    C[0, 1] = C[1, 0] = m["C12"]; C[0, 2] = C[2, 0] = m["C13"]; C[1, 2] = C[2, 1] = m["C23"]
    C[3, 3], C[4, 4], C[5, 5] = m["G23"], m["G13"], m["G12"]
    t = np.deg2rad(theta_deg); c, s = np.cos(t), np.sin(t)
    a = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])          # material -> plate axes
    # Bond matrix for stresses (Voigt 11,22,33,23,13,12)
    K = np.array([[a[0, 0] ** 2, a[0, 1] ** 2, a[0, 2] ** 2, 2 * a[0, 1] * a[0, 2], 2 * a[0, 2] * a[0, 0], 2 * a[0, 0] * a[0, 1]],
                  [a[1, 0] ** 2, a[1, 1] ** 2, a[1, 2] ** 2, 2 * a[1, 1] * a[1, 2], 2 * a[1, 2] * a[1, 0], 2 * a[1, 0] * a[1, 1]],
                  [a[2, 0] ** 2, a[2, 1] ** 2, a[2, 2] ** 2, 2 * a[2, 1] * a[2, 2], 2 * a[2, 2] * a[2, 0], 2 * a[2, 0] * a[2, 1]],
                  [a[1, 0] * a[2, 0], a[1, 1] * a[2, 1], a[1, 2] * a[2, 2], a[1, 1] * a[2, 2] + a[1, 2] * a[2, 1], a[1, 0] * a[2, 2] + a[1, 2] * a[2, 0], a[1, 1] * a[2, 0] + a[1, 0] * a[2, 1]],
                  [a[2, 0] * a[0, 0], a[2, 1] * a[0, 1], a[2, 2] * a[0, 2], a[0, 1] * a[2, 2] + a[0, 2] * a[2, 1], a[0, 2] * a[2, 0] + a[0, 0] * a[2, 2], a[0, 0] * a[2, 1] + a[0, 1] * a[2, 0]],
                  [a[0, 0] * a[1, 0], a[0, 1] * a[1, 1], a[0, 2] * a[1, 2], a[0, 1] * a[1, 2] + a[0, 2] * a[1, 1], a[0, 2] * a[1, 0] + a[0, 0] * a[1, 2], a[0, 0] * a[1, 1] + a[0, 1] * a[1, 0]]])
    return K @ C @ K.T


# strain (Voigt, engineering shear) = Lx d/dx + Ly d/dy + Lz d/dz applied to u = (ux, uy, uz)
LX = np.zeros((6, 3)); LY = np.zeros((6, 3)); LZ = np.zeros((6, 3))
LX[0, 0] = 1; LX[4, 2] = 1; LX[5, 1] = 1
LY[1, 1] = 1; LY[3, 2] = 1; LY[5, 0] = 1
LZ[2, 2] = 1; LZ[3, 1] = 1; LZ[4, 0] = 1


class Safe:
    def __init__(self, m=M21_T700, layup=LAYUP_OGW1, n_el=2, s=1.0, isotropic=None):
        """isotropic=(E, nu, rho, h) builds a homogeneous isotropic plate instead (for the check against Rayleigh-Lamb)."""
        if isotropic is not None:
            E, nu, rho, h = isotropic; lam_ = E * nu / ((1 + nu) * (1 - 2 * nu)); mu = E / (2 * (1 + nu))
            Ci = np.zeros((6, 6)); Ci[:3, :3] = lam_; Ci[[0, 1, 2], [0, 1, 2]] += 2 * mu; Ci[[3, 4, 5], [3, 4, 5]] = mu
            plies = [(Ci, rho)] * 8; tp = h / 8
        else:
            mm = dict(m)
            for k in ("C11", "C12", "C13", "C22", "C23", "C33", "G23", "G13", "G12"):
                mm[k] = mm[k] * s
            plies = [(ply_C(mm, th), mm["rho"]) for th in layup]; tp = mm["t_ply"]
        ne = len(plies) * n_el; nn = 2 * ne + 1; nd = 3 * nn
        self.h = tp * len(plies); self.z = np.linspace(-self.h / 2, self.h / 2, nn)
        K = {k: np.zeros((nd, nd)) for k in ("00", "x0", "y0", "xx", "yy", "xy")}
        Mg = np.zeros((nd, nd)); le = tp / n_el
        for e in range(ne):
            C, rho = plies[e // n_el]
            dof = np.r_[[3 * (2 * e + j) + d for j in range(3) for d in range(3)]]
            for xi, w in zip(GP, GW):
                N = np.array([xi * (xi - 1) / 2, 1 - xi ** 2, xi * (xi + 1) / 2]); dN = np.array([xi - 0.5, -2 * xi, xi + 0.5]) * 2 / le
                Nm = np.kron(N[None, :], np.eye(3)); Dm = np.kron(dN[None, :], np.eye(3)); J = w * le / 2
                Bx, By, Bz = LX @ Nm, LY @ Nm, LZ @ Dm
                Mg[np.ix_(dof, dof)] += rho * Nm.T @ Nm * J
                K["00"][np.ix_(dof, dof)] += Bz.T @ C @ Bz * J
                K["x0"][np.ix_(dof, dof)] += (Bx.T @ C @ Bz) * J          # multiplied by i kx (and its transpose by -i kx)
                K["y0"][np.ix_(dof, dof)] += (By.T @ C @ Bz) * J
                K["xx"][np.ix_(dof, dof)] += Bx.T @ C @ Bx * J
                K["yy"][np.ix_(dof, dof)] += By.T @ C @ By * J
                K["xy"][np.ix_(dof, dof)] += (Bx.T @ C @ By + By.T @ C @ Bx) * J
        self.K, self.M = K, Mg
        uz = np.arange(2, nd, 3); ip = np.r_[np.arange(0, nd, 3), np.arange(1, nd, 3)]
        self.uz, self.ip = uz, ip
        zz = np.repeat(self.z, 3)
        self.zsign = zz

    def Kk(self, kx, ky):
        K = self.K
        A = K["x0"] * kx + K["y0"] * ky
        return K["00"] + 1j * (A - A.T) + kx * kx * K["xx"] + ky * ky * K["yy"] + kx * ky * K["xy"]

    def dK(self, kx, ky):
        K = self.K
        dkx = 1j * (K["x0"] - K["x0"].T) + 2 * kx * K["xx"] + ky * K["xy"]
        dky = 1j * (K["y0"] - K["y0"].T) + 2 * ky * K["yy"] + kx * K["xy"]
        return dkx, dky

    def modes(self, k, theta, n=4):
        """Lowest n modes at wave number k (rad/m) along the wave-normal angle theta: w (rad/s), vectors, labels."""
        kx, ky = k * np.cos(theta), k * np.sin(theta)
        w2, V = eigh(self.Kk(kx, ky), self.M, subset_by_index=[0, n - 1])
        w = np.sqrt(np.maximum(w2, 0)); labs = [self.label(V[:, j], theta) for j in range(n)]
        return w, V, labs

    def label(self, v, theta):
        """A0 / S0 / SH0 / other from the symmetry about the mid-plane and the in-plane polarisation."""
        nn = len(self.z); U = v.reshape(nn, 3); Ur = U[::-1]
        sym = np.linalg.norm(U[:, :2] - Ur[:, :2]) + np.linalg.norm(U[:, 2] + Ur[:, 2])     # small for symmetric modes
        asym = np.linalg.norm(U[:, :2] + Ur[:, :2]) + np.linalg.norm(U[:, 2] - Ur[:, 2])
        if asym < sym:
            return "A"
        kdir = np.array([np.cos(theta), np.sin(theta)]); tdir = np.array([-np.sin(theta), np.cos(theta)])
        lon = np.sum(np.abs(U[:, :2] @ kdir) ** 2); tra = np.sum(np.abs(U[:, :2] @ tdir) ** 2)
        return "S0" if lon >= tra else "SH0"

    def branch_w(self, k, theta, branch):
        w, V, labs = self.modes(k, theta, 6)
        if branch == "A0":
            idx = [j for j, l in enumerate(labs) if l == "A"]
        else:
            idx = [j for j, l in enumerate(labs) if l == branch]
        if not idx:
            return np.nan, None
        j = idx[0]
        return w[j], V[:, j]

    def k_at(self, f, theta, branch):
        """Wave number of a branch at frequency f (Hz) along theta."""
        w0 = 2 * np.pi * f
        c_guess = {"S0": 5500.0, "SH0": 3000.0, "A0": 1000.0}[branch]
        g = lambda k: self.branch_w(k, theta, branch)[0] - w0
        for span, n in ((3.0, 14), (10.0, 40)):
            ks = np.geomspace(w0 / (c_guess * span), w0 / (c_guess / span), n); vals = [g(k) for k in ks]
            for a, b, va, vb in zip(ks[:-1], ks[1:], vals[:-1], vals[1:]):
                if np.isfinite(va) and np.isfinite(vb) and (va <= 0 <= vb or vb <= 0 <= va):
                    return brentq(g, a, b, xtol=1e-10 * a)
        raise RuntimeError("no root")

    def group(self, f, theta, branch):
        """Phase speed and group velocity vector of a branch at f along the wave-normal angle theta."""
        k = self.k_at(f, theta, branch); w, v = self.branch_w(k, theta, branch)
        kx, ky = k * np.cos(theta), k * np.sin(theta); dkx, dky = self.dK(kx, ky)
        den = 2 * w * np.real(v.conj() @ self.M @ v)
        cg = np.array([np.real(v.conj() @ dkx @ v), np.real(v.conj() @ dky @ v)]) / den
        return w / k, cg


@functools.lru_cache(maxsize=256)
def group_curve_safe(f, branch, s=1.0, n_theta=72):
    """|c_g| as a function of the ray angle psi (same format as rays.group_curve)."""
    S = Safe(s=s, n_el=1); th = np.linspace(0, np.pi, n_theta, endpoint=False)   # one element per ply: within 0.01% of two or three
    cg = np.array([S.group(f, t, branch)[1] for t in th])
    psi = np.mod(np.arctan2(cg[:, 1], cg[:, 0]), np.pi); mag = np.linalg.norm(cg, axis=1); o = np.argsort(psi)
    psi, mag = psi[o], mag[o]
    return np.concatenate([psi - np.pi, psi, psi + np.pi]), np.concatenate([mag, mag, mag])


def packet_table_safe(src, rcv, fk, modes=("S0", "A0"), order=1, tmax=1.0e-3, ncyc=5, s=1.0):
    """bcs.rays.packet_table with group velocities from SAFE."""
    from .rays import images
    f = fk * 1e3; tc = ncyc / 2 / f; rows = []
    for mode in modes:
        P, M = group_curve_safe(f, mode, s)
        for name, L, psi in images(src, rcv, order=order):
            c = float(np.interp(np.mod(psi, np.pi), P, M)); t = tc + L / c
            if t <= tmax:
                rows.append((mode, name, L, psi, t))
    return sorted(rows, key=lambda r: r[-1])
