"""
Turns joined source rows into the option_features columns (no database access here).

Everything is calculated from information available on the observation date itself
(the end-of-day option quote, the same day's stock close, and rates and dividends
published on or before that day). Nothing from the three-day exit is used.

Input DataFrames
----------------
obs        one row per option observation, columns:
           contract_id, observation_date, ticker, expiration_date, strike_price,
           option_type ('CALL'/'PUT'), bid, ask, crossed_quote, underlying_price
rates      one row per date from market_indicators: observation_date, dgs1mo, dgs3mo, dgs1
           (percent, e.g. 4.25 means 4.25%)
dividends  rows from the dividends table: ticker, ex_dividend_date, dividend_per_share
"""

import numpy as np
import pandas as pd

from american_options import american_price, implied_volatility, greeks

DAYS_IN_YEAR = 365.0

# Treasury maturities (in years) matching the three rate columns we have
TENORS = {"dgs1mo": 1.0 / 12.0, "dgs3mo": 0.25, "dgs1": 1.0}

# Largest value NUMERIC(18,8) can hold is just under 10 billion; anything bigger is a bug
MAX_ABS_VALUE = 1e9

# Columns written to the option_features table, in table order
DB_COLUMNS = [
    "contract_id", "observation_date", "underlying_price", "implied_volatility",
    "delta", "gamma", "theta", "vega", "rho",
    "days_to_expiration", "moneyness", "bid_ask_spread", "bid_ask_spread_pct",
]

FEATURE_COLUMNS = [c for c in DB_COLUMNS if c not in ("contract_id", "observation_date")]


def prepare_rates(market):
    """
    Sort by date and fill a missing Treasury value with the most recent EARLIER value.
    Only past data is used to fill gaps, never future data.
    """
    rates = market.copy()
    rates["observation_date"] = pd.to_datetime(rates["observation_date"])
    rates = rates.sort_values("observation_date").set_index("observation_date")
    for column in TENORS:
        rates[column] = pd.to_numeric(rates[column], errors="coerce")
    return rates[list(TENORS)].ffill()


def interpolate_risk_free_rate(observation_dates, years_to_expiry, rates):
    """
    Risk-free rate (decimal) for each option: linear interpolation between the 1-month,
    3-month and 1-year Treasury yields on the observation date, flat outside that range.
    A tenor that is missing on a date is simply left out of that date's interpolation.
    """
    result = np.full(len(years_to_expiry), np.nan)
    dates = pd.Series(pd.to_datetime(observation_dates).to_numpy())

    for date, positions in dates.groupby(dates).indices.items():
        if date not in rates.index:
            continue
        row = rates.loc[date]
        xs = [TENORS[c] for c in TENORS if pd.notna(row[c])]
        ys = [row[c] / 100.0 for c in TENORS if pd.notna(row[c])]
        if xs:
            result[positions] = np.interp(years_to_expiry[positions], xs, ys)
    return result


def trailing_dividend_yield(obs, dividends):
    """
    Continuous dividend yield q = (dividends per share with an ex-dividend date in the
    365 days up to and including the observation date) / underlying price.
    Only dividends that have already gone ex are counted, so no future information is used.
    """
    div = dividends.copy()
    div["ex_dividend_date"] = pd.to_datetime(div["ex_dividend_date"])
    div["dividend_per_share"] = pd.to_numeric(div["dividend_per_share"], errors="coerce")

    pairs = obs[["ticker", "observation_date"]].drop_duplicates()
    sums = []
    for ticker, date in pairs.itertuples(index=False):
        recent = div[
            (div["ticker"] == ticker)
            & (div["ex_dividend_date"] <= date)
            & (div["ex_dividend_date"] > date - pd.Timedelta(days=365))
        ]
        sums.append(recent["dividend_per_share"].sum())
    pairs = pairs.assign(trailing_dividends=sums)

    merged = obs[["ticker", "observation_date"]].merge(
        pairs, on=["ticker", "observation_date"], how="left"
    )
    price = obs["underlying_price"].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        q = np.where(price > 0, merged["trailing_dividends"].to_numpy() / price, np.nan)
    return q


def _clean(values):
    """Round to 8 decimals and turn infinities / absurdly large numbers into missing values."""
    values = np.asarray(values, dtype=float)
    bad = ~np.isfinite(values) | (np.abs(values) >= MAX_ABS_VALUE)
    values = np.round(values, 8)
    values[bad] = np.nan
    return values


def build_features(obs, rates, dividends):
    """
    Returns a DataFrame with the option_features columns plus two helper columns that
    are NOT stored in the database:
        iv_status         'ok' or the reason implied volatility (and the Greeks) is missing
        price_check_error |model price at the solved IV - observed mid price|
    """
    obs = obs.reset_index(drop=True).copy()
    obs["observation_date"] = pd.to_datetime(obs["observation_date"])
    obs["expiration_date"] = pd.to_datetime(obs["expiration_date"])

    bid = obs["bid"].to_numpy(dtype=float)
    ask = obs["ask"].to_numpy(dtype=float)
    strike = obs["strike_price"].to_numpy(dtype=float)
    stock = obs["underlying_price"].to_numpy(dtype=float)
    is_call = (obs["option_type"] == "CALL").to_numpy()
    crossed = obs["crossed_quote"].to_numpy(dtype=bool)

    # --- Simple features ---------------------------------------------------------
    # Days to expiration: calendar days from the observation date to expiration
    dte = (obs["expiration_date"] - obs["observation_date"]).dt.days.to_numpy()
    years = dte / DAYS_IN_YEAR

    stock_ok = np.isfinite(stock) & (stock > 0)
    stock_clean = np.where(stock_ok, stock, np.nan)

    # Moneyness: calls use S/K, puts use K/S, so 1.0 is at-the-money and
    # values above 1.0 mean in-the-money for BOTH calls and puts
    with np.errstate(all="ignore"):
        moneyness = np.where(is_call, stock_clean / strike, strike / stock_clean)

    # Bid-ask spread (dollars) and spread as a percent of the midpoint
    quote_ok = np.isfinite(bid) & np.isfinite(ask) & (ask >= bid) & (ask > 0) & ~crossed
    mid = (bid + ask) / 2.0
    spread = np.where(quote_ok, ask - bid, np.nan)
    with np.errstate(all="ignore"):
        spread_pct = np.where(quote_ok & (mid > 0), (ask - bid) / mid * 100.0, np.nan)

    # --- Inputs for implied volatility and Greeks -----------------------------------
    rate = interpolate_risk_free_rate(obs["observation_date"], years, rates)
    div_yield = trailing_dividend_yield(
        obs.assign(underlying_price=stock_clean), dividends
    )
    div_yield = np.where(np.isfinite(div_yield), div_yield, np.nan)

    intrinsic = np.where(is_call, np.maximum(stock_clean - strike, 0.0),
                         np.maximum(strike - stock_clean, 0.0))
    upper_bound = np.where(is_call, stock_clean, strike)

    # Reason an option cannot be given an implied volatility (first matching reason wins)
    with np.errstate(all="ignore"):
        status = np.select(
            [
                ~quote_ok,
                bid <= 0,
                ~stock_ok,
                dte < 1,
                ~np.isfinite(rate) | ~np.isfinite(div_yield),
                mid < intrinsic - 1e-9,
                mid >= upper_bound,
            ],
            [
                "invalid_or_crossed_quote",
                "zero_bid",
                "missing_underlying_price",
                "expires_today_or_earlier",
                "missing_rate_or_dividend",
                "mid_below_intrinsic_value",
                "mid_at_or_above_upper_bound",
            ],
            default="candidate",
        ).astype(object)

    n = len(obs)
    iv = np.full(n, np.nan)
    greek_values = {name: np.full(n, np.nan) for name in ("delta", "gamma", "theta", "vega", "rho")}
    price_check = np.full(n, np.nan)

    candidates = np.where(status == "candidate")[0]
    if candidates.size:
        c = candidates
        iv_c, solver_status = implied_volatility(
            mid[c], stock_clean[c], strike[c], years[c], rate[c], div_yield[c], is_call[c]
        )
        iv[c] = iv_c
        status[c] = solver_status

        solved = c[solver_status == "ok"]
        if solved.size:
            g = greeks(stock_clean[solved], strike[solved], years[solved], rate[solved],
                       div_yield[solved], iv[solved], is_call[solved])
            for name in greek_values:
                greek_values[name][solved] = g[name]
            price_check[solved] = np.abs(g["model_price"] - mid[solved])

    features = pd.DataFrame({
        "contract_id": obs["contract_id"].to_numpy(),
        "observation_date": obs["observation_date"],
        "underlying_price": _clean(stock_clean),
        "implied_volatility": _clean(iv),
        "delta": _clean(greek_values["delta"]),
        "gamma": _clean(greek_values["gamma"]),
        "theta": _clean(greek_values["theta"]),
        "vega": _clean(greek_values["vega"]),
        "rho": _clean(greek_values["rho"]),
        "days_to_expiration": dte.astype("int64"),
        "moneyness": _clean(moneyness),
        "bid_ask_spread": _clean(spread),
        "bid_ask_spread_pct": _clean(spread_pct),
        "iv_status": status,
        "price_check_error": price_check,
    })

    # If the IV was thrown away as out of range, the Greeks must be missing too
    features.loc[features["implied_volatility"].isna(), ["delta", "gamma", "theta", "vega", "rho"]] = np.nan
    return features
