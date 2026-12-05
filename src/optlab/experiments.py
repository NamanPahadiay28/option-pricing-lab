"""Experiments that compare the pricing methods. Each returns a DataFrame and
``run_all`` writes CSVs and charts to an output folder."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from optlab import binomial as bn
from optlab import black_scholes as bs
from optlab import finite_difference as fd
from optlab import monte_carlo as mc
from optlab.contracts import Option

BASE = Option(S=100, K=100, T=1.0, r=0.05, sigma=0.2)


def _timed(fn, *a, **kw):
    t = time.perf_counter()
    out = fn(*a, **kw)
    return out, time.perf_counter() - t


def lattice_convergence(o: Option = BASE, steps=(10, 25, 50, 100, 200, 400, 800, 1600)) -> pd.DataFrame:
    """Absolute pricing error of CRR and Leisen-Reimer against the closed form."""
    exact = bs.price(o)
    rows = []
    for n in steps:
        for name, fn in (("CRR", bn.crr), ("Leisen-Reimer", bn.leisen_reimer)):
            v, secs = _timed(fn, o, n)
            rows.append({"method": name, "steps": n, "price": v, "abs_error": abs(v - exact), "seconds": secs})
    return pd.DataFrame(rows)


def mc_convergence(o: Option = BASE, paths=(1_000, 4_000, 16_000, 64_000, 256_000, 1_024_000), seeds: int = 20) -> pd.DataFrame:
    """Root-mean-square error over many seeds, with and without variance reduction."""
    exact = bs.price(o)
    variants = {
        "plain": dict(antithetic=False, control_variate=False),
        "antithetic": dict(antithetic=True, control_variate=False),
        "antithetic + control variate": dict(antithetic=True, control_variate=True),
    }
    rows = []
    for n in paths:
        for name, kw in variants.items():
            errs, secs = [], 0.0
            for s in range(seeds):
                r, dt = _timed(mc.european, o, n, seed=s, **kw)
                errs.append(r.price - exact)
                secs += dt
            rows.append({"method": name, "paths": n, "rmse": float(np.sqrt(np.mean(np.square(errs)))), "seconds": secs / seeds})
    return pd.DataFrame(rows)


def method_comparison(o: Option = BASE) -> pd.DataFrame:
    """One table: every method, European call and put, American put."""
    rows = []
    cases = {
        "European call": o,
        "European put": o.with_(kind="put"),
        "American put": o.with_(kind="put", style="american"),
    }
    ref_am = bn.leisen_reimer(cases["American put"], 2001)
    for label, c in cases.items():
        ref = bs.price(c) if c.style == "european" else ref_am
        methods = {
            "Black-Scholes": (lambda c=c: bs.price(c)) if c.style == "european" else None,
            "CRR tree (1,000 steps)": lambda c=c: bn.crr(c, 1000),
            "Leisen-Reimer (201 steps)": lambda c=c: bn.leisen_reimer(c, 201),
            "Monte Carlo (100k paths)": (lambda c=c: mc.european(c, 100_000).price) if c.style == "european" else (lambda c=c: mc.longstaff_schwartz(c, 100_000, 50).price),
            "Crank-Nicolson (400 x 400)": lambda c=c: fd.crank_nicolson(c),
        }
        for m, fn in methods.items():
            if fn is None:
                continue
            v, secs = _timed(fn)
            rows.append({"contract": label, "method": m, "price": v, "error_vs_reference": v - ref, "milliseconds": 1000 * secs})
    return pd.DataFrame(rows)


def greek_profiles(o: Option = BASE, spots=None) -> pd.DataFrame:
    spots = np.linspace(60, 140, 81) if spots is None else spots
    rows = []
    for T in (0.1, 0.5, 1.0):
        for s in spots:
            g = bs.greeks(o.with_(S=float(s), T=T))
            rows.append({"T": T, "spot": s, **g})
    return pd.DataFrame(rows)


def greek_check(o: Option = BASE) -> pd.DataFrame:
    """Analytic Greeks vs tree Greeks vs pathwise Monte Carlo Greeks."""
    a = bs.greeks(o)
    t = bn.crr_greeks(o, 2000)
    p = mc.pathwise_greeks(o, 400_000)
    return pd.DataFrame(
        {"analytic": {"delta": a["delta"], "gamma": a["gamma"], "vega": a["vega"]},
         "CRR tree": {"delta": t["delta"], "gamma": t["gamma"], "vega": np.nan},
         "pathwise MC": {"delta": p["delta"], "gamma": np.nan, "vega": p["vega"]}}
    )


def early_exercise_premium(o: Option = BASE, vols=(0.1, 0.2, 0.3, 0.4), rates=(0.0, 0.02, 0.05, 0.08)) -> pd.DataFrame:
    """American minus European put value across volatility and rates."""
    rows = []
    for sig in vols:
        for r in rates:
            eu = o.with_(kind="put", sigma=sig, r=r)
            am = eu.with_(style="american")
            rows.append({"sigma": sig, "r": r, "european": bs.price(eu), "american": bn.leisen_reimer(am, 501),
                         "premium": bn.leisen_reimer(am, 501) - bs.price(eu)})
    return pd.DataFrame(rows)


def exercise_boundary(o: Option = BASE, n: int = 1000) -> pd.DataFrame:
    """Critical stock price below which an American put is exercised, by time."""
    import math

    put = o.with_(kind="put", style="american")
    dt = put.T / n
    u = math.exp(put.sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((put.r - put.q) * dt) - d) / (u - d)
    disc = math.exp(-put.r * dt)
    j = np.arange(n + 1)
    v = put.payoff(put.S * u ** (n - j) * d**j)
    rows = []
    for i in range(n - 1, 0, -1):
        s = put.S * u ** (i - np.arange(i + 1)) * d ** np.arange(i + 1)
        cont = disc * (p * v[:-1] + (1 - p) * v[1:])
        ex = put.payoff(s)
        v = np.maximum(cont, ex)
        hit = s[(ex >= cont) & (ex > 0)]
        if len(hit) and i % 10 == 0:
            rows.append({"time_to_expiry": put.T - i * dt, "boundary": hit.max()})
    return pd.DataFrame(rows).sort_values("time_to_expiry")


def run_all(out_dir: str | Path, quick: bool = False) -> dict[str, pd.DataFrame]:
    from optlab.plots import make_charts

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {
        "method_comparison": method_comparison(),
        "lattice_convergence": lattice_convergence(steps=(10, 50, 200, 800) if quick else (10, 25, 50, 100, 200, 400, 800, 1600)),
        "mc_convergence": mc_convergence(paths=(1_000, 16_000, 64_000) if quick else (1_000, 4_000, 16_000, 64_000, 256_000, 1_024_000), seeds=5 if quick else 20),
        "greek_check": greek_check(),
        "greek_profiles": greek_profiles(),
        "early_exercise_premium": early_exercise_premium(),
        "exercise_boundary": exercise_boundary(),
    }
    for k, df in res.items():
        df.to_csv(out / f"{k}.csv", index=(k == "greek_check"))
    make_charts(res, out)
    return res
