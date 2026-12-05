"""Crank-Nicolson finite differences for the Black-Scholes PDE (a fourth method).

In log-price x = ln S the PDE has constant coefficients:

    V_t + 0.5 sigma^2 V_xx + (r - q - 0.5 sigma^2) V_x - r V = 0.

Crank-Nicolson averages the explicit and implicit schemes, giving second-order
accuracy in time and space and unconditional stability. A few fully implicit
Rannacher steps first damp the oscillations the kinked payoff causes
(Rannacher 1984). American options use projected successive over-relaxation
(PSOR) to enforce V >= payoff at each step (Wilmott, Howison & Dewynne 1995).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_banded

from optlab.contracts import Option


def crank_nicolson(o: Option, n_space: int = 400, n_time: int = 400, width: float = 5.0, rannacher_steps: int = 4) -> float:
    vol_t = o.sigma * math.sqrt(o.T)
    x0 = math.log(o.S)
    x = np.linspace(x0 - width * vol_t, x0 + width * vol_t, n_space + 1)
    dx = x[1] - x[0]
    dt = o.T / n_time
    s = np.exp(x)
    payoff = o.payoff(s)
    v = payoff.copy()

    a = 0.5 * o.sigma**2 / dx**2
    b = (o.r - o.q - 0.5 * o.sigma**2) / (2 * dx)
    lo, di, up = a - b, -2 * a - o.r, a + b  # L V_i = lo V_{i-1} + di V_i + up V_{i+1}

    def boundaries(tau: float) -> tuple[float, float]:
        if o.is_call:
            hi = s[-1] * math.exp(-o.q * tau) - o.K * math.exp(-o.r * tau)
            if o.style == "american":
                hi = max(hi, s[-1] - o.K)
            return 0.0, hi
        lo_v = o.K * math.exp(-o.r * tau) - s[0] * math.exp(-o.q * tau)
        if o.style == "american":
            lo_v = max(lo_v, o.K - s[0])
        return lo_v, 0.0

    m = n_space - 1
    for step in range(1, n_time + 1):
        tau = step * dt
        theta = 1.0 if step <= rannacher_steps else 0.5
        # (I - theta dt L) V^{n+1} = (I + (1 - theta) dt L) V^n
        ab = np.zeros((3, m))
        ab[0, 1:] = -theta * dt * up
        ab[1, :] = 1 - theta * dt * di
        ab[2, :-1] = -theta * dt * lo
        inner = v[1:-1]
        rhs = inner + (1 - theta) * dt * (lo * v[:-2] + di * inner + up * v[2:])
        b0, b1 = boundaries(tau)
        rhs[0] += theta * dt * lo * b0
        rhs[-1] += theta * dt * up * b1
        if o.style == "european":
            new = solve_banded((1, 1), ab, rhs)
        else:
            new = _psor(ab, rhs, payoff[1:-1], np.maximum(inner, payoff[1:-1]))
        v = np.concatenate([[b0], new, [b1]])
    return float(np.interp(x0, x, v))


def _psor(ab: np.ndarray, rhs: np.ndarray, floor: np.ndarray, guess: np.ndarray, omega: float = 1.2, tol: float = 1e-9, max_iter: int = 10_000) -> np.ndarray:
    upper, diag, lower = ab[0], ab[1], ab[2]
    v = guess.copy()
    m = len(v)
    for _ in range(max_iter):
        err = 0.0
        for i in range(m):
            acc = rhs[i]
            if i > 0:
                acc -= lower[i - 1] * v[i - 1]
            if i < m - 1:
                acc -= upper[i + 1] * v[i + 1]
            new = max(floor[i], v[i] + omega * (acc / diag[i] - v[i]))
            err += (new - v[i]) ** 2
            v[i] = new
        if err < tol**2:
            break
    return v
