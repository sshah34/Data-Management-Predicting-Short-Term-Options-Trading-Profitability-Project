"""
Self-test for american_options.py. No database needed.

Run from the repository root:
    python database/feature_engineering/test_american_options.py

It checks the American-option approximation against a slow but very accurate
binomial tree, then checks implied volatility and the Greeks.
"""

import time
import numpy as np

from american_options import american_price, european_call, european_put, implied_volatility, greeks


def binomial_american(S, K, T, r, q, sigma, is_call, steps=1500):
    """Cox-Ross-Rubinstein binomial tree for an American option (reference answer)."""
    dt = T / steps
    up = np.exp(sigma * np.sqrt(dt))
    down = 1.0 / up
    growth = np.exp((r - q) * dt)
    p = (growth - down) / (up - down)
    discount = np.exp(-r * dt)

    j = np.arange(steps + 1)
    prices = S * up ** (steps - j) * down ** j
    values = np.maximum(prices - K, 0.0) if is_call else np.maximum(K - prices, 0.0)

    for i in range(steps - 1, -1, -1):
        j = np.arange(i + 1)
        prices = S * up ** (i - j) * down ** j
        values = discount * (p * values[:i + 1] + (1 - p) * values[1:i + 2])
        exercise = np.maximum(prices - K, 0.0) if is_call else np.maximum(K - prices, 0.0)
        values = np.maximum(values, exercise)
    return values[0]


def main():
    rng = np.random.default_rng(42)
    failures = 0

    # 1. American approximation vs binomial tree ---------------------------------
    print("1. Approximation vs 1500-step binomial tree (60 random cases)")
    errors, rel_errors = [], []
    for _ in range(60):
        S = rng.uniform(20, 400)
        K = S * rng.uniform(0.8, 1.2)
        T = rng.integers(3, 120) / 365
        r = rng.uniform(0.01, 0.06)
        q = rng.choice([0.0, rng.uniform(0.0, 0.04)])
        sigma = rng.uniform(0.15, 0.8)
        is_call = bool(rng.integers(0, 2))

        approx = float(american_price(S, K, T, r, q, sigma, is_call)[0])
        exact = binomial_american(S, K, T, r, q, sigma, is_call)
        errors.append(abs(approx - exact))
        if exact > 0.5:
            rel_errors.append(abs(approx - exact) / exact)

    print(f"   max absolute error : ${max(errors):.4f}")
    print(f"   mean absolute error: ${np.mean(errors):.4f}")
    print(f"   max relative error (price > $0.50): {max(rel_errors) * 100:.2f}%")
    ok = max(rel_errors) < 0.02 and max(errors) < 0.15
    print("   PASS" if ok else "   FAIL")
    failures += not ok

    # 2. American call with no dividends equals the European call ------------------
    print("2. American call without dividends equals the European call")
    S, K, T, r, sigma = 100.0, 95.0, 60 / 365, 0.04, 0.3
    am = float(american_price(S, K, T, r, 0.0, sigma, True)[0])
    eu = float(european_call(S, K, T, r, r, sigma))
    ok = abs(am - eu) < 1e-9
    print(f"   American {am:.6f} vs European {eu:.6f}  ", "PASS" if ok else "FAIL")
    failures += not ok

    # 3. American put is worth at least the European put and at least intrinsic ------
    print("3. American put >= European put and >= intrinsic value")
    S, K, T, r, sigma = 80.0, 100.0, 90 / 365, 0.05, 0.25
    am = float(american_price(S, K, T, r, 0.0, sigma, False)[0])
    eu = float(european_put(S, K, T, r, r, sigma))
    ok = am >= eu and am >= K - S - 1e-12
    print(f"   American {am:.4f}, European {eu:.4f}, intrinsic {K - S:.4f}  ", "PASS" if ok else "FAIL")
    failures += not ok

    # 4. Implied volatility round trip ------------------------------------------------
    print("4. Implied volatility round trip (10,000 random options)")
    n = 10_000
    S = rng.uniform(20, 400, n)
    K = S * rng.uniform(0.85, 1.15, n)
    T = rng.integers(2, 100, n) / 365
    r = rng.uniform(0.02, 0.05, n)
    q = rng.uniform(0.0, 0.03, n)
    true_sigma = rng.uniform(0.15, 0.9, n)
    is_call = rng.integers(0, 2, n).astype(bool)
    price = american_price(S, K, T, r, q, true_sigma, is_call)
    iv, status = implied_volatility(price, S, K, T, r, q, is_call)
    solved = status == "ok"
    # Options that are almost pure intrinsic value carry no volatility information
    # (price barely moves with volatility), so only count options with real time value.
    intrinsic = np.where(is_call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    informative = solved & (price - intrinsic > 0.05)
    err = np.abs(iv[informative] - true_sigma[informative])
    print(f"   solved: {solved.mean() * 100:.1f}%   informative options: {informative.sum()}")
    print(f"   max IV error: {err.max():.6f}   mean IV error: {err.mean():.8f}")
    ok = np.percentile(err, 99) < 1e-3
    print("   PASS" if ok else "   FAIL")
    failures += not ok

    # 5. Greeks have the right signs --------------------------------------------------
    print("5. Greek signs for typical at-the-money options")
    n = 2000
    S = np.full(n, 100.0)
    K = rng.uniform(95, 105, n)
    T = rng.integers(10, 60, n) / 365
    r = np.full(n, 0.04)
    q = np.full(n, 0.01)
    sigma = rng.uniform(0.2, 0.5, n)
    for label, flag in (("call", True), ("put", False)):
        is_call = np.full(n, flag)
        g = greeks(S, K, T, r, q, sigma, is_call)
        delta_ok = (g["delta"] > 0).all() if flag else (g["delta"] < 0).all()
        rho_ok = (g["rho"] > 0).all() if flag else (g["rho"] < 0).all()
        checks = {
            "delta sign": delta_ok,
            "gamma > 0": (g["gamma"] > 0).all(),
            "vega > 0": (g["vega"] > 0).all(),
            "theta < 0": (g["theta"] < 0).all(),
            "rho sign": rho_ok,
        }
        for name, passed in checks.items():
            print(f"   {label} {name}: {'PASS' if passed else 'FAIL'}")
            failures += not passed

    # 6. Speed ----------------------------------------------------------------------
    print("6. Speed test: implied volatility + Greeks for 200,000 options")
    n = 200_000
    S = rng.uniform(20, 400, n)
    K = S * rng.uniform(0.85, 1.15, n)
    T = rng.integers(2, 100, n) / 365
    r = np.full(n, 0.04)
    q = rng.uniform(0.0, 0.03, n)
    sigma = rng.uniform(0.15, 0.9, n)
    is_call = rng.integers(0, 2, n).astype(bool)
    price = american_price(S, K, T, r, q, sigma, is_call)
    start = time.time()
    iv, status = implied_volatility(price, S, K, T, r, q, is_call)
    g = greeks(S, K, T, r, q, np.where(np.isfinite(iv), iv, 0.3), is_call)
    elapsed = time.time() - start
    print(f"   {elapsed:.1f} seconds -> about {elapsed / n * 1_474_464 / 60:.1f} minutes for 1.47 million options")

    print("\nALL TESTS PASSED" if failures == 0 else f"\n{failures} TEST(S) FAILED")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
