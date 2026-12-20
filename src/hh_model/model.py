from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class HHParams:
    """Classical Hodgkin-Huxley membrane parameters (ms, mV, uA/cm^2, mS/cm^2)."""

    c_m: float = 1.0
    g_na: float = 120.0
    g_k: float = 36.0
    g_l: float = 0.3
    e_na: float = 50.0
    e_k: float = -77.0
    e_l: float = -54.387


def _alpha_m(v: float) -> float:
    denom = np.exp(-(v + 40.0) / 10.0) - 1.0
    return 0.1 * (v + 40.0) / denom if abs(denom) > 1e-12 else 1.0


def _beta_m(v: float) -> float:
    return 4.0 * np.exp(-(v + 65.0) / 18.0)


def _alpha_h(v: float) -> float:
    return 0.07 * np.exp(-(v + 65.0) / 20.0)


def _beta_h(v: float) -> float:
    return 1.0 / (np.exp(-(v + 35.0) / 10.0) + 1.0)


def _alpha_n(v: float) -> float:
    denom = np.exp(-(v + 55.0) / 10.0) - 1.0
    return 0.01 * (v + 55.0) / denom if abs(denom) > 1e-12 else 0.1


def _beta_n(v: float) -> float:
    return 0.125 * np.exp(-(v + 65.0) / 80.0)


def hh_derivatives(
    t: float,
    state: np.ndarray,
    i_ext_fn,
    params: HHParams,
) -> np.ndarray:
    """Compute dV/dt and gating derivatives [dm/dt, dh/dt, dn/dt]."""
    v, m, h, n = state

    a_m, b_m = _alpha_m(v), _beta_m(v)
    a_h, b_h = _alpha_h(v), _beta_h(v)
    a_n, b_n = _alpha_n(v), _beta_n(v)

    i_na = params.g_na * (m**3) * h * (v - params.e_na)
    i_k = params.g_k * (n**4) * (v - params.e_k)
    i_l = params.g_l * (v - params.e_l)
    i_inj = float(i_ext_fn(t))

    dv_dt = (i_inj - i_na - i_k - i_l) / params.c_m
    dm_dt = a_m * (1.0 - m) - b_m * m
    dh_dt = a_h * (1.0 - h) - b_h * h
    dn_dt = a_n * (1.0 - n) - b_n * n

    return np.array([dv_dt, dm_dt, dh_dt, dn_dt], dtype=float)


def simulate_hh(
    t_span: tuple[float, float] = (0.0, 100.0),
    dt: float = 0.05,
    i_amp: float = 10.0,
    i_window: tuple[float, float] = (10.0, 80.0),
    params: HHParams | None = None,
) -> dict[str, np.ndarray]:
    """Run a current-clamp Hodgkin-Huxley simulation and return time series."""
    cfg = params or HHParams()
    t_start, t_end = t_span
    t_eval = np.arange(t_start, t_end + dt, dt, dtype=float)

    def i_ext(t: float) -> float:
        return i_amp if (i_window[0] <= t <= i_window[1]) else 0.0

    v0 = -65.0
    m0 = _alpha_m(v0) / (_alpha_m(v0) + _beta_m(v0))
    h0 = _alpha_h(v0) / (_alpha_h(v0) + _beta_h(v0))
    n0 = _alpha_n(v0) / (_alpha_n(v0) + _beta_n(v0))
    y0 = np.array([v0, m0, h0, n0], dtype=float)

    sol = solve_ivp(
        fun=lambda t, y: hh_derivatives(t, y, i_ext, cfg),
        t_span=(t_start, t_end),
        y0=y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    v, m, h, n = sol.y
    return {"t": sol.t, "v": v, "m": m, "h": h, "n": n}
