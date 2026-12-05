# Feature Engineering (Person 3)

## Objective

Fill the existing `option_features` table with entry-date predictor variables for every option observation that can be an entry in Person 2's profitability analysis. The profitability labels (Person 2) are the target; these features are the inputs.

No schema changes were made. No existing tables or rows are dropped, truncated, deleted, or modified.

## Key finding about the source data

The raw option data contains only prices and quote information (bid, ask, open/high/low/close, volume, count, sizes). It does **not** contain implied volatility or Greeks. All six of those features are therefore calculated here.

## Where each feature comes from

| Column | Source | Calculation |
|---|---|---|
| `underlying_price` | `stock_observations.close` | Stock close on the observation date, matched by ticker and date (same source Person 2 uses) |
| `implied_volatility` | calculated | Volatility that makes the American option price equal the mid price `(bid + ask) / 2`. Stored as a decimal (0.30 = 30%) |
| `delta` | calculated | Change in option price per +$1 in the stock |
| `gamma` | calculated | Change in delta per +$1 in the stock |
| `theta` | calculated | Change in option price per +1 calendar day (usually negative) |
| `vega` | calculated | Change in option price per +1 percentage point of volatility |
| `rho` | calculated | Change in option price per +1 percentage point of interest rate |
| `days_to_expiration` | `option_contracts.expiration_date` | `expiration_date - observation_date` in **calendar** days (not the 3-trading-day holding period) |
| `moneyness` | calculated | Calls: `S / K`. Puts: `K / S`. 1.0 = at the money; above 1.0 = in the money for both calls and puts |
| `bid_ask_spread` | `option_observations` | `ask - bid` |
| `bid_ask_spread_pct` | `option_observations` | `(ask - bid) / ((ask + bid) / 2) * 100` (percent of the midpoint) |

`S` = underlying price, `K` = strike price.

If the team prefers the plain `S / K` moneyness for both types, it can be recovered in SQL as `underlying_price / strike_price`.

## Valuation method (American options)

The options are American-style, so plain Black-Scholes (European) is not used. Prices come from the **Barone-Adesi & Whaley (1987) approximation**, which adds an early-exercise premium to the European price. It is closed-form, so it can be vectorized over about 1.4 million options.

- Time to expiration: `days_to_expiration / 365`.
- Risk-free rate: Treasury yields in `market_indicators` (`dgs1mo`, `dgs3mo`, `dgs1`, in percent), linearly interpolated at the option's time to expiration on the observation date and divided by 100.
- Dividend yield `q`: dividends per share whose ex-dividend date falls in the 365 days up to and including the observation date, divided by the underlying price (continuous-yield approximation).
- Implied volatility: bisection between 1% and 500%, using the American price.
- Greeks: finite differences on the same American price (1% stock bump for delta and gamma, 1 volatility point for vega, 1 day for theta, 1 rate point for rho).

Accuracy was checked against a 1,500-step binomial tree (`test_american_options.py`): maximum relative error 1.5% on random cases, implied volatility round trip exact.

## Missing values and exclusions

Missing values are stored as NULL, never as zero. Implied volatility and the Greeks are NULL when:

| Reason | Meaning |
|---|---|
| `zero_bid` | Bid is 0, so the midpoint is not a reliable price |
| `expires_today_or_earlier` | Fewer than 1 calendar day to expiration |
| `mid_below_intrinsic_value` | Midpoint is below intrinsic value (an American option cannot be worth less) |
| `mid_at_or_above_upper_bound` | Midpoint is at or above the stock (calls) or strike (puts) |
| `iv_below_min` / `iv_above_max` | No volatility between 1% and 500% matches the price |
| `missing_underlying_price`, `missing_rate_or_dividend`, `invalid_or_crossed_quote` | Required input missing or invalid |

A missing Treasury value is filled only from an **earlier** date. If a tenor is missing it is left out of the interpolation.

**Rows excluded from the feature table (default):**
1. Observations whose date is not in `market_indicators` (the foreign key requires it).
2. Observations that can never be an entry: `ask <= 0`, `bid < 0`, `ask < bid`, or `crossed_quote = TRUE`. These are exactly the entry-side conditions in Person 2's `calculate_profitability.py`, so every one of her eligible trades still has a feature row. Use `--all-observations` to keep them.

The exact counts are printed by `generate_features.py` and saved in `reports/`.

A matching feature row is not the same as a fully usable row. Rows with NULL implied volatility or Greeks need imputation or exclusion at the modeling stage, fitted on training data only.

## Preventing data leakage

All features use information from the observation date or earlier:
- the end-of-day option quote on the observation date,
- the stock close on the observation date (the stock snapshot is taken minutes before the option snapshot, consistent with entry at that day's ask),
- Treasury rates on that date, filled only from earlier dates,
- dividends already past their ex-dividend date.

No exit-date price, quote, intrinsic value, return, profitability label, future implied volatility, future Greeks, or future market indicator is used.

## How to run

From the repository root, with the virtual environment active and `.env` containing `DATABASE_URL`:

```bash
python database/feature_engineering/test_american_options.py      # math self-test, no database
python database/feature_engineering/check_storage.py             # read-only
python database/feature_engineering/generate_features.py --sample # calculates ~3,000 rows, writes nothing
python database/feature_engineering/generate_features.py          # full calculation, writes nothing
python database/feature_engineering/generate_features.py --write  # inserts into Neon (asks for APPROVED)
python database/feature_engineering/validate_features.py          # read-only validation
python database/integrate_prediction_dataset.py                   # Person 2's coverage preview
```

Re-running `--write` is safe: existing rows are skipped. `--overwrite` updates feature values for existing rows if the formulas change.

## Final modeling query

`sql/modeling_dataset.sql` joins `prediction_dataset`, `option_features`, option type and strike, liquidity columns (volume, trade count, quote sizes) and the market indicators (VIX, EPU, GPR, Treasury rates) on the entry date. It does not select any exit-date value.

## Limitations

- IV and Greeks are model-based estimates from end-of-day mid quotes; wide spreads add noise.
- The dividend yield is a trailing continuous approximation, not an exact discrete-dividend model.
- Moneyness is type-aware (puts use `K / S`).
- Same-day market indicators such as EPU and GPR may be published with a delay in reality; the project treats them as known at the end-of-day snapshot.
- Storage on Neon free plan is limited; run `check_storage.py` before writing.
