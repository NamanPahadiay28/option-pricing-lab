"""Real market data: implied volatilities from an option chain.

``load_chain`` pulls a chain from Yahoo Finance (optional ``yfinance`` extra).
``implied_vol_table`` works on any DataFrame with columns
``strike, mid, kind, expiry_years`` so you can also feed it a CSV from your
broker. Mid prices are (bid + ask) / 2; quotes with no bid or a wide spread
are dropped because they carry little information.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from optlab.black_scholes import implied_vol
from optlab.contracts import Option


def load_chain(ticker: str, expiry: str | None = None) -> tuple[float, pd.DataFrame]:
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install 'optlab[data]' to download option chains") from e
    tk = yf.Ticker(ticker)
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    expiry = expiry or tk.options[min(2, len(tk.options) - 1)]
    chain = tk.option_chain(expiry)
    now = datetime.now(timezone.utc)
    T = (datetime.fromisoformat(expiry).replace(tzinfo=timezone.utc) - now).days / 365.0
    frames = []
    for kind, df in (("call", chain.calls), ("put", chain.puts)):
        frames.append(pd.DataFrame({"strike": df["strike"], "bid": df["bid"], "ask": df["ask"], "kind": kind, "expiry_years": max(T, 1 / 365)}))
    return spot, pd.concat(frames, ignore_index=True)


def clean_quotes(chain: pd.DataFrame, max_rel_spread: float = 0.5) -> pd.DataFrame:
    c = chain.copy()
    c = c[(c["bid"] > 0) & (c["ask"] > c["bid"])]
    c["mid"] = (c["bid"] + c["ask"]) / 2
    c = c[(c["ask"] - c["bid"]) / c["mid"] <= max_rel_spread]
    return c.reset_index(drop=True)


def implied_vol_table(spot: float, chain: pd.DataFrame, r: float, q: float = 0.0, otm_only: bool = True) -> pd.DataFrame:
    """Implied vol per quote. Out-of-the-money quotes are the liquid ones, so by
    default calls are used above spot and puts below."""
    c = chain.copy()
    if "mid" not in c:
        c = clean_quotes(c)
    if otm_only:
        c = c[((c["kind"] == "call") & (c["strike"] >= spot)) | ((c["kind"] == "put") & (c["strike"] < spot))]
    ivs = [
        implied_vol(Option(spot, float(k), float(t), r, 0.2, q, kind), float(m))
        for k, t, kind, m in zip(c["strike"], c["expiry_years"], c["kind"], c["mid"])
    ]
    c = c.assign(implied_vol=ivs, moneyness=np.log(c["strike"] / spot))
    return c.dropna(subset=["implied_vol"]).sort_values("strike").reset_index(drop=True)
