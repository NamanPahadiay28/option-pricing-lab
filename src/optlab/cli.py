"""Command line.

  optlab price --S 100 --K 100 --T 1 --r 0.05 --sigma 0.2 --kind put --style american
  optlab experiments [--quick] [--out outputs]
  optlab smile AAPL --r 0.045           # needs the [data] extra and internet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from optlab import binomial as bn
from optlab import black_scholes as bs
from optlab import finite_difference as fd
from optlab import monte_carlo as mc
from optlab.contracts import Option


def cmd_price(a) -> int:
    o = Option(a.S, a.K, a.T, a.r, a.sigma, a.q, a.kind, a.style)
    rows = []
    if o.style == "european":
        rows.append(("Black-Scholes", bs.price(o), ""))
        r = mc.european(o, a.paths)
        rows.append(("Monte Carlo", r.price, f"± {1.96 * r.std_error:.4f} (95%)"))
    else:
        r = mc.longstaff_schwartz(o, a.paths)
        rows.append(("Longstaff-Schwartz MC", r.price, f"± {1.96 * r.std_error:.4f} (95%)"))
    rows.append(("CRR tree", bn.crr(o, a.steps), f"{a.steps} steps"))
    rows.append(("Leisen-Reimer tree", bn.leisen_reimer(o, 201), "201 steps"))
    rows.append(("Crank-Nicolson PDE", fd.crank_nicolson(o), "400 x 400 grid"))
    print(f"{o.style.title()} {o.kind}: S={o.S} K={o.K} T={o.T} r={o.r} sigma={o.sigma} q={o.q}")
    for name, v, note in rows:
        print(f"  {name:<24} {v:10.4f}  {note}")
    if o.style == "european":
        print("  Greeks:", {k: round(v, 4) for k, v in bs.greeks(o).items()})
    return 0


def cmd_experiments(a) -> int:
    from optlab.experiments import run_all

    res = run_all(a.out, quick=a.quick)
    print(res["method_comparison"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nCSV files and summary.png written to {a.out}")
    return 0


def cmd_smile(a) -> int:
    from optlab.market import clean_quotes, implied_vol_table, load_chain

    spot, chain = load_chain(a.ticker, a.expiry)
    iv = implied_vol_table(spot, clean_quotes(chain), a.r, a.q)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    iv.to_csv(out / f"smile_{a.ticker}.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(iv["strike"], iv["implied_vol"], marker="o", ms=3, color="#2563eb")
    ax.axvline(spot, color="#6b7280", ls="--", lw=0.8)
    ax.set_title(f"{a.ticker} implied volatility smile", loc="left")
    ax.set_xlabel("strike")
    ax.set_ylabel("implied vol")
    fig.tight_layout()
    fig.savefig(out / f"smile_{a.ticker}.png", dpi=130)
    print(f"spot {spot:.2f}; {len(iv)} quotes -> {out}")
    return 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="optlab")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("price", help="price one option every way")
    for name, default in (("S", 100.0), ("K", 100.0), ("T", 1.0), ("r", 0.05), ("sigma", 0.2), ("q", 0.0)):
        pr.add_argument(f"--{name}", type=float, default=default)
    pr.add_argument("--kind", choices=["call", "put"], default="call")
    pr.add_argument("--style", choices=["european", "american"], default="european")
    pr.add_argument("--paths", type=int, default=100_000)
    pr.add_argument("--steps", type=int, default=1000)
    pr.set_defaults(fn=cmd_price)

    ex = sub.add_parser("experiments", help="run the convergence and comparison studies")
    ex.add_argument("--quick", action="store_true")
    ex.add_argument("--out", default="outputs")
    ex.set_defaults(fn=cmd_experiments)

    sm = sub.add_parser("smile", help="implied vol smile from a live option chain")
    sm.add_argument("ticker")
    sm.add_argument("--expiry")
    sm.add_argument("--r", type=float, default=0.045)
    sm.add_argument("--q", type=float, default=0.0)
    sm.add_argument("--out", default="outputs")
    sm.set_defaults(fn=cmd_smile)

    a = p.parse_args(argv)
    sys.exit(a.fn(a))
