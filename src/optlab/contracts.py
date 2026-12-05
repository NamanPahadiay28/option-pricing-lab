"""Contract definition shared by every pricer."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Option:
    """A vanilla option on a stock paying a continuous dividend yield.

    S: spot, K: strike, T: years to expiry, r: continuously compounded risk-free
    rate, sigma: volatility, q: dividend yield, kind: 'call' or 'put',
    style: 'european' or 'american'.
    """

    S: float
    K: float
    T: float
    r: float
    sigma: float
    q: float = 0.0
    kind: str = "call"
    style: str = "european"

    def __post_init__(self):
        if self.kind not in ("call", "put"):
            raise ValueError("kind must be 'call' or 'put'")
        if self.style not in ("european", "american"):
            raise ValueError("style must be 'european' or 'american'")
        if self.S <= 0 or self.K <= 0 or self.T <= 0 or self.sigma <= 0:
            raise ValueError("S, K, T and sigma must be positive")

    @property
    def is_call(self) -> bool:
        return self.kind == "call"

    def payoff(self, s: np.ndarray | float) -> np.ndarray | float:
        return np.maximum(s - self.K, 0.0) if self.is_call else np.maximum(self.K - s, 0.0)

    def with_(self, **kw) -> "Option":
        return replace(self, **kw)
