"""Monte Carlo pricing under risk-neutral GBM.

European options need only the terminal price,
    S_T = S exp((r - q - sigma^2/2) T + sigma sqrt(T) Z),
and the price is the discounted mean payoff. Its standard error falls as
1/sqrt(n), so variance reduction matters:

* antithetic variates: pair each Z with -Z (Boyle 1977);
* control variate: the discounted terminal stock, whose mean S e^{-qT} is
  known exactly (Glasserman 2003, ch. 4).

American options use Longstaff-Schwartz (2001) least-squares Monte Carlo:
simulate paths, step backward, regress discounted future cash flows on
polynomial basis functions of the current price over in-the-money paths, and
exercise where the immediate payoff beats the fitted continuation value.

Pathwise Greeks (Broadie & Glasserman 1996) give delta and vega from the same
paths, without bumping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from optlab.contracts import Option


@dataclass
class MCResult:
    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.std_error, self.price + 1.96 * self.std_error


def _terminal(o: Option, z: np.ndarray) -> np.ndarray:
    return o.S * np.exp((o.r - o.q - 0.5 * o.sigma**2) * o.T + o.sigma * math.sqrt(o.T) * z)


def european(o: Option, n_paths: int = 100_000, seed: int | None = 0, antithetic: bool = True, control_variate: bool = True) -> MCResult:
    if o.style != "european":
        raise ValueError("use longstaff_schwartz for American options")
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal(half)
    disc = math.exp(-o.r * o.T)
    if antithetic:
        st_a, st_b = _terminal(o, z), _terminal(o, -z)
        y = disc * 0.5 * (o.payoff(st_a) + o.payoff(st_b))
        x = disc * 0.5 * (st_a + st_b)
    else:
        st = _terminal(o, z)
        y = disc * o.payoff(st)
        x = disc * st
    if control_variate:
        cov = np.cov(y, x)
        b = cov[0, 1] / cov[1, 1]
        y = y - b * (x - o.S * math.exp(-o.q * o.T))
    return MCResult(float(y.mean()), float(y.std(ddof=1) / math.sqrt(len(y))), n_paths)


def pathwise_greeks(o: Option, n_paths: int = 200_000, seed: int | None = 0) -> dict[str, float]:
    """Pathwise delta and vega for a European option."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    st = _terminal(o, z)
    disc = math.exp(-o.r * o.T)
    itm = (st > o.K) if o.is_call else (st < o.K)
    sign = 1.0 if o.is_call else -1.0
    delta = disc * np.mean(sign * itm * st / o.S)
    dst_dsigma = st * (-o.sigma * o.T + math.sqrt(o.T) * z)
    vega = disc * np.mean(sign * itm * dst_dsigma)
    return {"delta": float(delta), "vega": float(vega)}


def gbm_paths(o: Option, n_paths: int, n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """Antithetic GBM paths, shape (n_steps + 1, n_paths)."""
    dt = o.T / n_steps
    half = n_paths // 2
    z = rng.standard_normal((n_steps, half))
    z = np.concatenate([z, -z], axis=1)
    inc = (o.r - o.q - 0.5 * o.sigma**2) * dt + o.sigma * math.sqrt(dt) * z
    logs = np.vstack([np.zeros(z.shape[1]), np.cumsum(inc, axis=0)])
    return o.S * np.exp(logs)


def _basis(x: np.ndarray, degree: int) -> np.ndarray:
    """Weighted Laguerre polynomials of the moneyness, as in Longstaff-Schwartz."""
    cols = [np.ones_like(x), 1 - x]
    if degree >= 2:
        cols.append(1 - 2 * x + x**2 / 2)
    if degree >= 3:
        cols.append(1 - 3 * x + 1.5 * x**2 - x**3 / 6)
    return np.exp(-x / 2)[:, None] * np.column_stack(cols)


def longstaff_schwartz(o: Option, n_paths: int = 100_000, n_steps: int = 50, degree: int = 3, seed: int | None = 0) -> MCResult:
    rng = np.random.default_rng(seed)
    s = gbm_paths(o, n_paths, n_steps, rng)
    dt = o.T / n_steps
    disc = math.exp(-o.r * dt)
    cash = o.payoff(s[-1])
    for t in range(n_steps - 1, 0, -1):
        cash *= disc
        ex = o.payoff(s[t])
        itm = ex > 0
        if itm.sum() > degree + 1:
            X = _basis(s[t, itm] / o.K, degree)
            beta, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
            cont = X @ beta
            exercise = ex[itm] > cont
            idx = np.flatnonzero(itm)[exercise]
            cash[idx] = ex[idx]
    cash *= disc
    value = max(cash.mean(), float(o.payoff(o.S)))
    return MCResult(float(value), float(cash.std(ddof=1) / math.sqrt(n_paths)), n_paths)
