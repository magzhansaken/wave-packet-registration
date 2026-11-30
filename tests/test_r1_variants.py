"""The revision-1 variants reproduce the frozen method exactly with default options."""
import numpy as np
from surrogates import core
from experiments import r1_variants as V


def _case(seed=0):
    rng = np.random.default_rng(seed); fs = 2.5e6; t = np.arange(2500) / fs; f = 60e3
    T = np.sort(rng.uniform(20, 30, 14)); pk = [("S0", "direct", 0.3, 0.0, 200e-6), ("A0", "direct", 0.3, 0.0, 600e-6)]
    def pulse(tc, d): return np.exp(-((t - tc - d) * f / 1.5) ** 2) * np.sin(2 * np.pi * f * (t - tc - d))
    S = np.array([pulse(200e-6, 2e-8 * (x - 20)) + 0.8 * pulse(600e-6, 9e-8 * (x - 20)) + 0.01 * rng.standard_normal(len(t)) for x in T])
    return t, S, T, pk


def test_laws_equal():
    t, S, T, pk = _case()
    for lam in (0.0, 1000.0):
        a = core.br_laws(t, S, T, "up", 60, pk, {"S0": 1e-4, "A0": 1e-4}, lam=lam)
        b = V.br_laws_v(t, S, T, "up", 60, pk, {"S0": 1e-4, "A0": 1e-4}, lam=lam)
        assert np.allclose(a[4], b[4], rtol=0, atol=1e-18) and a[0] == b[0]


def test_fit_equal():
    t, S, T, pk = _case(1); Tq = np.array([31.0, 33.0])
    P0, _ = core.fit_br_gp(t, S, T, Tq, "up", fk=60, packets=pk, kappa={}, lam=0.0, resid="gp")
    P1 = V.fit_br_gp_v(t, S, T, Tq, "up", fk=60, packets=pk, kappa={}, lam=0.0, resid="gp")
    assert np.allclose(P0, P1, atol=1e-12)


def test_leg_term_recovers_hysteresis():
    t, _, T, pk = _case(2); h = np.where(np.arange(len(T)) % 2 == 0, 0.5, -0.5); f = 60e3
    def pulse(tc, d): return np.exp(-((t - tc - d) * f / 1.5) ** 2) * np.sin(2 * np.pi * f * (t - tc - d))
    for hy in (0.0, 2e-8):
        S = np.array([pulse(200e-6, 2e-8 * (x - 20)) + 0.8 * pulse(600e-6, 9e-8 * (x - 20) + hy * hv) for x, hv in zip(T, h)])
        out = V.br_laws_v(t, S, T, "up", 60, pk, {}, lam=0.0, h=h, leg=True)
        k = int(np.argmin(np.abs(out[3] - 600e-6)))
        assert abs(out[5][k] - hy) < 1.2e-8, (out[5][k], hy)
