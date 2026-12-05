# option-pricing-lab

Price European and American options four ways, then measure how fast and how
accurately each method converges. Everything is written from scratch in
NumPy/SciPy and checked against closed-form answers and published benchmarks.

| Method | Module | Works for | Idea |
|---|---|---|---|
| Black-Scholes-Merton | `black_scholes.py` | European | Closed-form price, analytic Greeks, implied vol (Newton-Raphson + Brent fallback) |
| Binomial trees (CRR, Leisen-Reimer) | `binomial.py` | European + American | Backward induction on a recombining lattice; Greeks from the first layers |
| Monte Carlo | `monte_carlo.py` | European + American | Risk-neutral GBM; antithetic + control variates; Longstaff-Schwartz for early exercise; pathwise Greeks |
| Crank-Nicolson PDE | `finite_difference.py` | European + American | Black-Scholes PDE in log-price; Rannacher start; PSOR for early exercise |

## Results (S = K = 100, T = 1y, r = 5%, σ = 20%)

| Contract | Black-Scholes | CRR (1,000 steps) | Leisen-Reimer (201) | Monte Carlo (100k paths) | Crank-Nicolson (400×400) |
|---|---|---|---|---|---|
| European call | **10.4506** | 10.4486 | 10.4506 | 10.4577 ± 0.017 | 10.4500 |
| European put | **5.5735** | 5.5715 | 5.5735 | 5.5807 ± 0.017 | 5.5729 |
| American put | n/a | 6.0896 | 6.0888 | 6.0607 (LSM) | 6.0893 |

Reference for the American put: Leisen-Reimer with 2,001 steps = 6.0902.

Findings:

* **Lattices**: CRR error falls roughly as 1/N (0.20 at 10 steps → 0.0012 at 1,600).
  Leisen-Reimer falls roughly as 1/N² (0.0025 → 1.4e-7), so 201 LR steps beat
  1,600 CRR steps by four orders of magnitude.
* **Monte Carlo**: error falls as 1/√N for every variant. Antithetic sampling
  plus a control variate (the discounted stock) cut RMSE about 5× at 1M paths,
  which is worth about 25× more paths.
* **American put**: early exercise is worth $0.52 here. Longstaff-Schwartz is
  biased low by ~$0.03 with 50 exercise dates, as the method predicts
  (it uses a sub-optimal exercise rule).
* **Greeks**: analytic, tree and pathwise-MC delta agree to 3 decimals.

![summary](docs/summary.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                          # 18 tests
optlab price --kind put --style american
optlab experiments                 # ~7 s; CSVs + summary.png in outputs/
pip install -e ".[data]" && optlab smile AAPL   # live implied-vol smile
```

## What the tests check

Textbook Black-Scholes values, put-call parity, Greeks vs finite differences,
implied-vol round trips (including a synthetic smile), tree and PDE convergence
to the closed form, Monte Carlo confidence intervals and variance reduction, an
American put benchmark across three methods, and American call = European call
without dividends.

## Maths in one page

See [docs/METHODS.md](docs/METHODS.md).

## Ideas to extend

1. Fit an SVI volatility surface to the `smile` output across expiries.
2. Heston stochastic volatility via the characteristic function (Carr-Madan FFT).
3. Barrier and Asian options with Monte Carlo and a Brownian-bridge correction.
4. Delta-hedging simulation: P&L distribution vs hedge frequency.
