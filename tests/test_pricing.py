import math

import numpy as np
import pandas as pd
import pytest

from optlab import Option
from optlab import binomial as bn
from optlab import black_scholes as bs
from optlab import finite_difference as fd
from optlab import monte_carlo as mc
from optlab.market import clean_quotes, implied_vol_table

ATM = Option(S=100, K=100, T=1.0, r=0.05, sigma=0.2)


def test_black_scholes_textbook_value():
    # Hull, Options Futures and Other Derivatives: S=K=100, T=1, r=5%, sigma=20%
    assert bs.price(ATM) == pytest.approx(10.4506, abs=1e-4)
    assert bs.price(ATM.with_(kind="put")) == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("S,K,T,q", [(100, 90, 0.5, 0.0), (80, 100, 2.0, 0.03), (120, 100, 0.25, 0.01)])
def test_put_call_parity(S, K, T, q):
    c = Option(S, K, T, 0.03, 0.3, q)
    lhs = bs.price(c) - bs.price(c.with_(kind="put"))
    assert lhs == pytest.approx(S * math.exp(-q * T) - K * math.exp(-0.03 * T), abs=1e-10)


def test_greeks_match_finite_differences():
    g = bs.greeks(ATM)
    h = 1e-4
    up, dn = bs.price(ATM.with_(S=100 + h)), bs.price(ATM.with_(S=100 - h))
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((up - 2 * bs.price(ATM) + dn) / h**2, rel=1e-3)
    assert g["vega"] == pytest.approx((bs.price(ATM.with_(sigma=0.2 + h)) - bs.price(ATM.with_(sigma=0.2 - h))) / (2 * h), rel=1e-6)
    assert g["rho"] == pytest.approx((bs.price(ATM.with_(r=0.05 + h)) - bs.price(ATM.with_(r=0.05 - h))) / (2 * h), rel=1e-6)
    theta_fd = -(bs.price(ATM.with_(T=1 + h)) - bs.price(ATM.with_(T=1 - h))) / (2 * h)
    assert g["theta"] == pytest.approx(theta_fd, rel=1e-6)


@pytest.mark.parametrize("sigma,K,kind", [(0.1, 90, "call"), (0.35, 110, "put"), (0.8, 100, "call"), (0.15, 130, "put")])
def test_implied_vol_round_trip(sigma, K, kind):
    o = Option(100, K, 0.5, 0.02, sigma, kind=kind)
    assert bs.implied_vol(o, bs.price(o)) == pytest.approx(sigma, abs=1e-7)


def test_implied_vol_rejects_arbitrage_price():
    assert math.isnan(bs.implied_vol(ATM, 200.0))


def test_trees_converge_to_closed_form():
    exact = bs.price(ATM)
    assert abs(bn.crr(ATM, 2000) - exact) < 2e-3
    assert abs(bn.leisen_reimer(ATM, 201) - exact) < 1e-4
    # Leisen-Reimer should beat CRR at equal steps
    assert abs(bn.leisen_reimer(ATM, 101) - exact) < abs(bn.crr(ATM, 101) - exact)


def test_monte_carlo_within_confidence_interval():
    exact = bs.price(ATM)
    r = mc.european(ATM, 200_000, seed=1)
    lo, hi = r.ci95
    assert lo - 1e-3 < exact < hi + 1e-3
    plain = mc.european(ATM, 200_000, seed=1, antithetic=False, control_variate=False)
    assert r.std_error < plain.std_error / 3  # variance reduction pays off


def test_crank_nicolson_european():
    assert fd.crank_nicolson(ATM) == pytest.approx(bs.price(ATM), abs=2e-3)
    put = ATM.with_(kind="put")
    assert fd.crank_nicolson(put) == pytest.approx(bs.price(put), abs=2e-3)


def test_american_put_methods_agree_and_exceed_european():
    am = ATM.with_(kind="put", style="american")
    ref = bn.leisen_reimer(am, 1001)
    assert ref == pytest.approx(6.0904, abs=2e-3)  # published benchmark for these inputs
    assert ref > bs.price(ATM.with_(kind="put"))
    assert bn.crr(am, 1000) == pytest.approx(ref, abs=3e-3)
    assert fd.crank_nicolson(am) == pytest.approx(ref, abs=5e-3)
    lsm = mc.longstaff_schwartz(am, 100_000, 50, seed=2)
    assert abs(lsm.price - ref) < 0.05  # LSM is slightly low-biased by construction


def test_american_call_without_dividends_equals_european():
    am = ATM.with_(style="american")
    assert bn.leisen_reimer(am, 501) == pytest.approx(bs.price(ATM), abs=1e-3)


def test_tree_and_pathwise_greeks():
    a = bs.greeks(ATM)
    t = bn.crr_greeks(ATM, 2000)
    assert t["delta"] == pytest.approx(a["delta"], abs=1e-3)
    assert t["gamma"] == pytest.approx(a["gamma"], abs=1e-3)
    p = mc.pathwise_greeks(ATM, 400_000, seed=3)
    assert p["delta"] == pytest.approx(a["delta"], abs=5e-3)
    assert p["vega"] == pytest.approx(a["vega"], rel=2e-2)


def test_implied_vol_table_recovers_known_smile():
    spot, r = 100.0, 0.03
    strikes = np.arange(80, 121, 5.0)
    true_iv = 0.2 + 0.5 * np.log(strikes / spot) ** 2  # a synthetic smile
    rows = []
    for k, v in zip(strikes, true_iv):
        kind = "call" if k >= spot else "put"
        px = bs.price(Option(spot, k, 0.5, r, v, kind=kind))
        rows.append({"strike": k, "bid": px * 0.99, "ask": px * 1.01, "kind": kind, "expiry_years": 0.5})
    iv = implied_vol_table(spot, clean_quotes(pd.DataFrame(rows)), r)
    assert np.allclose(iv["implied_vol"], true_iv, atol=1e-6)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Option(100, 100, -1, 0.05, 0.2)
    with pytest.raises(ValueError):
        bs.price(ATM.with_(kind="put", style="american"))
