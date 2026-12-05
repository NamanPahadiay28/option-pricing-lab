"""Binomial lattices: Cox-Ross-Rubinstein (1979) and Leisen-Reimer (1996).

At each of N steps the stock moves up by u or down by d = 1/u. The
risk-neutral up probability p = (e^{(r-q)dt} - d) / (u - d) makes the
discounted stock a martingale. The option is valued by backward induction;
for American options each node takes max(continuation, exercise).

CRR prices oscillate with N (odd/even). Leisen-Reimer centres the tree on the
strike with a Peizer-Pratt inversion and converges roughly as 1/N^2 for
European options, so it is a useful contrast in the convergence study.
"""

from __future__ import annotations

import math

import numpy as np

from optlab.contracts import Option


def _backward(o: Option, n: int, u: float, d: float, p: float) -> float:
    dt = o.T / n
    disc = math.exp(-o.r * dt)
    j = np.arange(n + 1)
    s = o.S * u ** (n - j) * d**j
    v = o.payoff(s)
    american = o.style == "american"
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if american:
            s = o.S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
            v = np.maximum(v, o.payoff(s))
    return float(v[0])


def crr(o: Option, n: int = 500) -> float:
    dt = o.T / n
    u = math.exp(o.sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((o.r - o.q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("risk-neutral probability outside (0,1); increase n")
    return _backward(o, n, u, d, p)


def _peizer_pratt(z: float, n: int) -> float:
    return 0.5 + math.copysign(1, z) * 0.5 * math.sqrt(
        1 - math.exp(-((z / (n + 1 / 3 + 0.1 / (n + 1))) ** 2) * (n + 1 / 6))
    )


def leisen_reimer(o: Option, n: int = 201) -> float:
    if n % 2 == 0:
        n += 1  # LR is defined for odd n
    dt = o.T / n
    vs = o.sigma * math.sqrt(o.T)
    d1 = (math.log(o.S / o.K) + (o.r - o.q + 0.5 * o.sigma**2) * o.T) / vs
    d2 = d1 - vs
    p = _peizer_pratt(d2, n)
    pbar = _peizer_pratt(d1, n)
    growth = math.exp((o.r - o.q) * dt)
    u = growth * pbar / p
    d = (growth - p * u) / (1 - p)
    return _backward(o, n, u, d, p)


def crr_greeks(o: Option, n: int = 500) -> dict[str, float]:
    """Delta and gamma read off the first two layers of the tree (works for American)."""
    dt = o.T / n
    u = math.exp(o.sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((o.r - o.q) * dt) - d) / (u - d)
    disc = math.exp(-o.r * dt)
    j = np.arange(n + 1)
    v = o.payoff(o.S * u ** (n - j) * d**j)
    layers = {}
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if o.style == "american":
            v = np.maximum(v, o.payoff(o.S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)))
        if i <= 2:
            layers[i] = v.copy()
    s2 = o.S * np.array([u * u, 1.0, d * d])
    v2 = layers[2]
    delta_up = (v2[0] - v2[1]) / (s2[0] - s2[1])
    delta_dn = (v2[1] - v2[2]) / (s2[1] - s2[2])
    gamma = (delta_up - delta_dn) / (0.5 * (s2[0] - s2[2]))
    delta = (layers[1][0] - layers[1][1]) / (o.S * u - o.S * d)
    return {"price": float(layers[0][0]), "delta": float(delta), "gamma": float(gamma)}
