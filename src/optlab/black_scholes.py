"""Black-Scholes-Merton closed form, analytic Greeks and implied volatility.

Under risk-neutral GBM dS = (r - q) S dt + sigma S dW, a European call is

    C = S e^{-qT} N(d1) - K e^{-rT} N(d2),
    d1 = [ln(S/K) + (r - q + sigma^2/2) T] / (sigma sqrt T),  d2 = d1 - sigma sqrt T,

and a put follows from put-call parity: C - P = S e^{-qT} - K e^{-rT}.
(Black & Scholes 1973; Merton 1973.)
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from optlab.contracts import Option


def _d1_d2(o: Option) -> tuple[float, float]:
    vs = o.sigma * math.sqrt(o.T)
    d1 = (math.log(o.S / o.K) + (o.r - o.q + 0.5 * o.sigma**2) * o.T) / vs
    return d1, d1 - vs


def price(o: Option) -> float:
    """European price. Raises for American puts (no closed form)."""
    if o.style == "american" and not (o.is_call and o.q == 0):
        raise ValueError("closed form is European only (an American call without dividends equals the European)")
    d1, d2 = _d1_d2(o)
    df_q, df_r = math.exp(-o.q * o.T), math.exp(-o.r * o.T)
    if o.is_call:
        return float(o.S * df_q * norm.cdf(d1) - o.K * df_r * norm.cdf(d2))
    return float(o.K * df_r * norm.cdf(-d2) - o.S * df_q * norm.cdf(-d1))


def greeks(o: Option) -> dict[str, float]:
    """Analytic Greeks. Theta is per year, vega and rho per 1.00 (not per 1%)."""
    d1, d2 = _d1_d2(o)
    sq = math.sqrt(o.T)
    df_q, df_r = math.exp(-o.q * o.T), math.exp(-o.r * o.T)
    pdf = norm.pdf(d1)
    gamma = df_q * pdf / (o.S * o.sigma * sq)
    vega = o.S * df_q * pdf * sq
    if o.is_call:
        delta = df_q * norm.cdf(d1)
        theta = -o.S * df_q * pdf * o.sigma / (2 * sq) - o.r * o.K * df_r * norm.cdf(d2) + o.q * o.S * df_q * norm.cdf(d1)
        rho = o.K * o.T * df_r * norm.cdf(d2)
    else:
        delta = -df_q * norm.cdf(-d1)
        theta = -o.S * df_q * pdf * o.sigma / (2 * sq) + o.r * o.K * df_r * norm.cdf(-d2) - o.q * o.S * df_q * norm.cdf(-d1)
        rho = -o.K * o.T * df_r * norm.cdf(-d2)
    return {k: float(v) for k, v in {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}.items()}


def implied_vol(o: Option, market_price: float, tol: float = 1e-10, max_iter: int = 50) -> float:
    """Implied volatility: Newton-Raphson on vega, falling back to Brent's method.

    Returns NaN when the price violates no-arbitrage bounds.
    """
    df_q, df_r = math.exp(-o.q * o.T), math.exp(-o.r * o.T)
    lower = max(o.S * df_q - o.K * df_r, 0.0) if o.is_call else max(o.K * df_r - o.S * df_q, 0.0)
    upper = o.S * df_q if o.is_call else o.K * df_r
    if not (lower - 1e-12 <= market_price <= upper + 1e-12):
        return float("nan")
    # Brenner-Subrahmanyam (1988) at-the-money starting guess.
    sigma = max(math.sqrt(2 * math.pi / o.T) * market_price / o.S, 1e-3)
    for _ in range(max_iter):
        trial = o.with_(sigma=sigma, style="european")
        diff = price(trial) - market_price
        if abs(diff) < tol:
            return sigma
        v = greeks(trial)["vega"]
        if v < 1e-8:
            break
        step = diff / v
        sigma -= step
        if not (1e-4 < sigma < 5.0):
            break
    f = lambda s: price(o.with_(sigma=s, style="european")) - market_price  # noqa: E731
    try:
        return brentq(f, 1e-4, 5.0, xtol=tol)
    except ValueError:
        return float("nan")


def price_vec(S, K, T, r, sigma, q=0.0, call=True):
    """Vectorised European price for arrays (used for surfaces and plots)."""
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    vs = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vs
    d2 = d1 - vs
    if call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
