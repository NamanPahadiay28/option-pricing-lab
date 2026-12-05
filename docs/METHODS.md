# Methods

All prices are under the risk-neutral measure, where the stock follows
geometric Brownian motion

    dS = (r − q) S dt + σ S dW

and an option's price is the discounted expected payoff, V = e^{−rT} E[payoff(S_T)].

## 1. Black-Scholes-Merton (closed form)

    d1 = [ln(S/K) + (r − q + σ²/2) T] / (σ √T),   d2 = d1 − σ √T
    Call = S e^{−qT} N(d1) − K e^{−rT} N(d2)
    Put  = K e^{−rT} N(−d2) − S e^{−qT} N(−d1)

Greeks are the partial derivatives: delta ∂V/∂S, gamma ∂²V/∂S², vega ∂V/∂σ,
theta ∂V/∂t, rho ∂V/∂r. Implied volatility solves BS(σ) = market price with
Newton-Raphson (σ ← σ − (BS(σ) − P)/vega), started at the Brenner-Subrahmanyam
guess σ₀ ≈ √(2π/T)·P/S, with Brent's method as a fallback.

## 2. Binomial trees

Over a step dt the stock moves to S·u or S·d. Matching risk-neutral drift gives
p = (e^{(r−q)dt} − d)/(u − d). Values roll back node by node:
V = e^{−r dt}[p V_up + (1 − p) V_down], and for American options
V = max(V, exercise value).

* **Cox-Ross-Rubinstein**: u = e^{σ√dt}, d = 1/u. Error ~ 1/N and oscillates.
* **Leisen-Reimer**: chooses p from a Peizer-Pratt approximation of N(d2) so
  the tree is centred on the strike. Error ~ 1/N² for European options.

## 3. Monte Carlo

Sample S_T = S·exp((r − q − σ²/2)T + σ√T·Z), Z ~ N(0,1). The standard error is
σ_payoff/√N, so accuracy improves only with √N. Two variance reducers:

* **Antithetic variates**: average the payoffs from Z and −Z.
* **Control variate**: e^{−rT}S_T has known mean S e^{−qT}; subtract
  b·(X − E[X]) with b = Cov(Y, X)/Var(X).

**Longstaff-Schwartz (2001)** prices American options: simulate paths, then at
each exercise date regress the discounted future cash flow on Laguerre
polynomials of S/K over in-the-money paths, and exercise where the payoff beats
the fitted continuation value. The rule is sub-optimal, so the estimate is
biased low.

**Pathwise Greeks**: differentiate the discounted payoff along each path,
e.g. call delta = e^{−rT} E[1{S_T > K} S_T/S].

## 4. Crank-Nicolson finite differences

In x = ln S the Black-Scholes PDE is

    V_t + ½σ² V_xx + (r − q − ½σ²) V_x − rV = 0.

Discretise x on a uniform grid ±5σ√T around today's price and step backward
from expiry with the θ-scheme (I − θ dt L)V^{n+1} = (I + (1−θ) dt L)V^n.
θ = ½ is Crank-Nicolson (second order); the first four steps use θ = 1
(Rannacher smoothing) to damp the payoff kink. American options solve a linear
complementarity problem each step with projected SOR: V ≥ payoff.

## References

Black & Scholes (1973); Merton (1973); Cox, Ross & Rubinstein (1979);
Leisen & Reimer (1996); Boyle (1977); Broadie & Glasserman (1996);
Longstaff & Schwartz (2001); Rannacher (1984); Glasserman, *Monte Carlo
Methods in Financial Engineering* (2003); Hull, *Options, Futures and Other
Derivatives*; Wilmott, Howison & Dewynne, *The Mathematics of Financial
Derivatives* (1995).
