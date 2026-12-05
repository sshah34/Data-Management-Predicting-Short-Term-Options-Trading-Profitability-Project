"""
American option pricing, implied volatility and Greeks (pure NumPy/SciPy, no database).

Valuation method
----------------
Every option in this project is American-style, so the plain Black-Scholes formula
(which is for European options) is not used. Instead we use the
Barone-Adesi & Whaley (1987) quadratic approximation:

    American price = European price (with a continuous dividend yield)
                     + early-exercise premium

It is a closed-form approximation, so it can be evaluated for hundreds of thousands
of options at once with NumPy. A slow binomial tree is only used in
test_american_options.py to check that this approximation is accurate.

Symbols
-------
S = underlying price      K = strike         T = time to expiration in years
r = risk-free rate        q = dividend yield sigma = volatility (decimal, 0.30 = 30%)
b = r - q = cost of carry
All rates and volatilities are decimals, not percentages.
"""

import numpy as np
from scipy.special import ndtr  # standard normal CDF, fast and vectorized

SQRT_2PI = np.sqrt(2.0 * np.pi)
MAX_NEWTON_STEPS = 60
NEWTON_TOLERANCE = 1e-7

# Bounds used when solving for implied volatility (decimal)
IV_MIN = 0.01   # 1%
IV_MAX = 5.00   # 500%


def _pdf(x):
    """Standard normal probability density."""
    return np.exp(-0.5 * x * x) / SQRT_2PI


def _d1(S, K, T, b, sigma):
    return (np.log(S / K) + (b + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))


def european_call(S, K, T, r, b, sigma):
    d1 = _d1(S, K, T, b, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp((b - r) * T) * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)


def european_put(S, K, T, r, b, sigma):
    d1 = _d1(S, K, T, b, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * ndtr(-d2) - S * np.exp((b - r) * T) * ndtr(-d1)


def _baw_call(S, K, T, r, b, sigma):
    """American call (arrays of equal length, all inputs valid and T > 0)."""
    price = european_call(S, K, T, r, b, sigma)

    # An American call is only worth more than a European call when q > 0 (b < r)
    active = np.where(b < r - 1e-12)[0]
    if active.size == 0:
        return price

    s, k, t, rr, bb, sg = (a[active] for a in (S, K, T, r, b, sigma))
    sqrt_t = np.sqrt(t)

    big_m = 2.0 * rr / sg ** 2
    big_n = 2.0 * bb / sg ** 2
    k_factor = 1.0 - np.exp(-rr * t)
    q2 = (-(big_n - 1.0) + np.sqrt((big_n - 1.0) ** 2 + 4.0 * big_m / k_factor)) / 2.0

    # Starting guess for the critical stock price S* (above it, exercise immediately)
    q2_inf = (-(big_n - 1.0) + np.sqrt((big_n - 1.0) ** 2 + 4.0 * big_m)) / 2.0
    s_inf = k / (1.0 - 1.0 / q2_inf)
    h2 = -(bb * t + 2.0 * sg * sqrt_t) * k / (s_inf - k)
    s_star = k + (s_inf - k) * (1.0 - np.exp(h2))

    carry = np.exp((bb - rr) * t)
    for _ in range(MAX_NEWTON_STEPS):
        d1 = _d1(s_star, k, t, bb, sg)
        lhs = s_star - k
        rhs = (european_call(s_star, k, t, rr, bb, sg)
               + (1.0 - carry * ndtr(d1)) * s_star / q2)
        slope = (carry * ndtr(d1) * (1.0 - 1.0 / q2)
                 + (1.0 - carry * _pdf(d1) / (sg * sqrt_t)) / q2)
        if np.all(np.abs(lhs - rhs) / k < NEWTON_TOLERANCE):
            break
        s_star = (k + rhs - slope * s_star) / (1.0 - slope)

    d1_star = _d1(s_star, k, t, bb, sg)
    a2 = (s_star / q2) * (1.0 - carry * ndtr(d1_star))
    american = np.where(
        s >= s_star,
        s - k,                                            # exercise immediately
        price[active] + a2 * (s / s_star) ** q2           # European + premium
    )

    # If the numerical search failed for a row, fall back to the European value
    american = np.where(np.isfinite(american), american, price[active])
    price[active] = np.maximum(american, price[active])
    return price


def _baw_put(S, K, T, r, b, sigma):
    """American put (arrays of equal length, all inputs valid and T > 0)."""
    price = european_put(S, K, T, r, b, sigma)

    # Early exercise of a put matters whenever r > 0
    active = np.where(r > 1e-12)[0]
    if active.size == 0:
        return price

    s, k, t, rr, bb, sg = (a[active] for a in (S, K, T, r, b, sigma))
    sqrt_t = np.sqrt(t)

    big_m = 2.0 * rr / sg ** 2
    big_n = 2.0 * bb / sg ** 2
    k_factor = 1.0 - np.exp(-rr * t)
    q1 = (-(big_n - 1.0) - np.sqrt((big_n - 1.0) ** 2 + 4.0 * big_m / k_factor)) / 2.0

    # Starting guess for the critical stock price S** (below it, exercise immediately)
    q1_inf = (-(big_n - 1.0) - np.sqrt((big_n - 1.0) ** 2 + 4.0 * big_m)) / 2.0
    s_inf = k / (1.0 - 1.0 / q1_inf)
    h1 = (bb * t - 2.0 * sg * sqrt_t) * k / (k - s_inf)
    s_star = s_inf + (k - s_inf) * np.exp(h1)

    carry = np.exp((bb - rr) * t)
    for _ in range(MAX_NEWTON_STEPS):
        d1 = _d1(s_star, k, t, bb, sg)
        lhs = k - s_star
        rhs = (european_put(s_star, k, t, rr, bb, sg)
               - (1.0 - carry * ndtr(-d1)) * s_star / q1)
        slope = (-carry * ndtr(-d1) * (1.0 - 1.0 / q1)
                 - (1.0 + carry * _pdf(-d1) / (sg * sqrt_t)) / q1)
        if np.all(np.abs(lhs - rhs) / k < NEWTON_TOLERANCE):
            break
        s_star = (k - rhs + slope * s_star) / (1.0 + slope)

    d1_star = _d1(s_star, k, t, bb, sg)
    a1 = -(s_star / q1) * (1.0 - carry * ndtr(-d1_star))
    american = np.where(
        s <= s_star,
        k - s,                                            # exercise immediately
        price[active] + a1 * (s / s_star) ** q1           # European + premium
    )

    american = np.where(np.isfinite(american), american, price[active])
    price[active] = np.maximum(american, price[active])
    return price


def american_price(S, K, T, r, q, sigma, is_call):
    """
    Price American calls and puts at once.

    All arguments are NumPy arrays (or scalars) of the same length; is_call is boolean.
    Rows with T <= 0 are valued at intrinsic value. Rows with invalid inputs return NaN.
    """
    S, K, T, r, q, sigma = np.broadcast_arrays(
        *[np.atleast_1d(np.asarray(a, dtype=float)) for a in (S, K, T, r, q, sigma)]
    )
    is_call = np.broadcast_to(np.atleast_1d(np.asarray(is_call, dtype=bool)), S.shape)

    S, K, T, r, q, sigma = (a.copy() for a in (S, K, T, r, q, sigma))
    out = np.full(S.shape, np.nan)

    intrinsic = np.where(is_call, np.maximum(S - K, 0.0), np.maximum(K - S, 0.0))
    valid_inputs = (S > 0) & (K > 0) & np.isfinite(r) & np.isfinite(q)

    expired = valid_inputs & (T <= 0)
    out[expired] = intrinsic[expired]

    live = valid_inputs & (T > 0) & np.isfinite(sigma) & (sigma > 0)

    with np.errstate(all="ignore"):
        for want_call, function in ((True, _baw_call), (False, _baw_put)):
            idx = np.where(live & (is_call == want_call))[0]
            if idx.size == 0:
                continue
            b = r - q
            result = function(S[idx], K[idx], T[idx], r[idx], b[idx], sigma[idx])
            # An option can never be worth less than its intrinsic value
            out[idx] = np.maximum(result, intrinsic[idx])

    return out


def implied_volatility(price, S, K, T, r, q, is_call, steps=30):
    """
    Solve for the volatility whose American price equals the observed option price.

    Uses bisection on [IV_MIN, IV_MAX], applied to all rows at once. Price rises with
    volatility, so bisection always converges. Returns (iv, status) where status is
    'ok' or the reason no solution exists:
        'iv_below_min'  the price is already at/under the price for 1% volatility
        'iv_above_max'  the price is above the price for 500% volatility
    """
    price = np.asarray(price, dtype=float)
    n = price.shape[0]
    S, K, T, r, q = (np.broadcast_to(np.asarray(a, dtype=float), (n,)) for a in (S, K, T, r, q))
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), (n,))

    low = np.full(n, IV_MIN)
    high = np.full(n, IV_MAX)

    price_at_low = american_price(S, K, T, r, q, low, is_call)
    price_at_high = american_price(S, K, T, r, q, high, is_call)

    below = ~(price_at_low < price)
    above = ~(price_at_high >= price)
    solvable = ~below & ~above & np.isfinite(price_at_low) & np.isfinite(price_at_high)

    for _ in range(steps):
        mid = 0.5 * (low + high)
        price_mid = american_price(S, K, T, r, q, mid, is_call)
        too_low = price_mid < price
        low = np.where(too_low, mid, low)
        high = np.where(too_low, high, mid)

    iv = np.where(solvable, 0.5 * (low + high), np.nan)
    status = np.where(solvable, "ok", np.where(below, "iv_below_min", "iv_above_max"))
    return iv, status


def greeks(S, K, T, r, q, sigma, is_call):
    """
    Greeks by finite differences on the American price (so they are consistent with
    the American valuation). Conventions (the source data provides no Greeks):

        delta  change in option price per +$1 in the stock
        gamma  change in delta per +$1 in the stock
        theta  change in option price per +1 calendar day passing (usually negative)
        vega   change in option price per +1 percentage point of volatility
        rho    change in option price per +1 percentage point of interest rate
    """
    S, K, T, r, q, sigma = (np.asarray(a, dtype=float) for a in (S, K, T, r, q, sigma))
    is_call = np.asarray(is_call, dtype=bool)

    def price(s=S, t=T, rate=r, vol=sigma):
        return american_price(s, K, t, rate, q, vol, is_call)

    base = price()

    h = 0.01 * S                                   # 1% stock bump
    up, down = price(s=S + h), price(s=S - h)
    delta = (up - down) / (2.0 * h)
    gamma = (up - 2.0 * base + down) / (h ** 2)

    one_day = 1.0 / 365.0
    theta = price(t=np.maximum(T - one_day, 0.0)) - base

    vega = (price(vol=sigma + 0.01) - price(vol=np.maximum(sigma - 0.01, 1e-4))) / 2.0
    # Use a one-sided bump for vega when sigma - 0.01 would hit the floor
    vega = np.where(sigma > 0.0101, vega,
                    price(vol=sigma + 0.01) - base)

    rho = price(rate=r + 0.01) - base

    return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega, "rho": rho,
            "model_price": base}
