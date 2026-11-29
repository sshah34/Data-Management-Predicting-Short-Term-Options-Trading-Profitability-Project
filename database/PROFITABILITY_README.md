# Options Profitability Analysis

## Objective

Determine whether purchasing an American-style call or put option and holding it for three trading days results in a positive return. The resulting binary profitability labels serve as the target variable for the project's machine learning models.

## Data Source

All source data is retrieved from the shared Neon PostgreSQL database.

Tables used:
- `option_contracts`
- `option_observations`
- `stock_observations`
- `market_indicators`
- `option_features`
- `prediction_dataset`

## Methodology

Each eligible option contract is purchased at its observed ask price on trading day T and evaluated three trading days later, on T+3.

Trading dates are determined using distinct stock observation dates rather than calendar days.

The exit value is calculated by comparing the option's bid price with its intrinsic value.

Call intrinsic value:

`max(exit_stock_price - strike_price, 0)`

Put intrinsic value:

`max(strike_price - exit_stock_price, 0)`

Optimal exit value:

`max(exit_bid, intrinsic_value)`

Profit per share:

`exit_value - entry_ask`

Percentage return:

`((exit_value - entry_ask) / entry_ask) * 100`

Binary profitability label:

- 1: Profit is strictly positive.
- 0: Profit is zero or negative.

## Data Filtering

Trades are excluded when:

- The entry ask price is zero, negative, or missing.
- Required entry or exit quotes are invalid or missing.
- Entry or exit quotes are crossed.
- The contract expires before the intended exit date.
- The corresponding T+3 option observation is unavailable.
- The required underlying stock price is invalid or unavailable.

## Implementation Files

| File | Purpose |
|---|---|
| `retrieve_data.py` | Retrieves and verifies source records from Neon. |
| `calculate_profitability.py` | Calculates intrinsic value, optimal exit value, profit, returns, and profitability labels. |
| `generate_profitability_dataset.py` | Generates and validates the full local profitability dataset. |
| `exploratory_analysis.py` | Produces visualizations and descriptive statistics. |
| `validate_profitability.py` | Investigates extreme returns and compares Python and SQL aggregate results. |
| `integrate_prediction_dataset.py` | Checks feature coverage and inserts eligible prediction records into Neon when authorized. |

## Results

| Metric | Result |
|---|---:|
| Original option observations | 1,474,464 |
| Eligible trades | 1,312,647 |
| Unique eligible contracts | 51,482 |
| Companies | 8 |
| Profitable trades | 303,468 |
| Unprofitable trades | 1,009,179 |
| Profitability rate | 23.12% |
| Average return | -23.82% |
| Median return | -9.25% |
| Call profitability rate | 29.55% |
| Put profitability rate | 16.69% |
| Optimal selling outcomes | 966,069 |
| Optimal exercise outcomes | 346,578 |

## Validation

The following checks were completed successfully:

- Database record counts and foreign key integrity.
- Missing values in the generated profitability dataset.
- Duplicate contract and entry-date combinations.
- Valid entry and exit date ordering.
- Contract expiration constraints.
- Positive entry prices and nonnegative exit values.
- Finite percentage returns.
- Correct binary profitability labels.
- Agreement between Python and SQL aggregate calculations.

Both implementations produced 1,312,647 eligible trades, 303,468 profitable trades, and an average return of -23.821459%.

## Exploratory Data Analysis

The `analysis_results` directory contains:

- Profitability label distribution.
- Profitability by company.
- Profitability by option type.
- Three-day return distribution.
- Optimal exit method distribution.
- Profitability over time.
- Company-level summary statistics.

The return histogram displays returns between -100% and +100% for readability. All observations are retained in the underlying dataset.

## Machine Learning Considerations

The dataset exhibits class imbalance, with approximately 76.88% of observations labeled unprofitable.

Model evaluation should include precision, recall, F1-score, precision-recall AUC, and confusion matrices in addition to accuracy.

Future exit prices, exit intrinsic values, and realized returns must not be used as input features because doing so would introduce data leakage.

Chronological data splitting should be used, with training outcomes completed before the test period begins.

## Running the Analysis

From the repository root:

```bash
python database/retrieve_data.py
python database/calculate_profitability.py
python database/generate_profitability_dataset.py
python database/exploratory_analysis.py
python database/validate_profitability.py
python database/integrate_prediction_dataset.py
```

The integration script runs in preview mode by default.

Once the required feature records are populated and the team approves the insertion, database integration can be performed using:

```bash
python database/integrate_prediction_dataset.py --write
```

## Integration Status

The integration preview successfully identified 1,312,647 eligible trades.

Final database insertion is pending population of the `option_features` table because `prediction_dataset` references that table through a composite foreign key.

## Limitations

- Returns represent theoretical profitability before transaction costs, exercise fees, slippage, and execution constraints.
- Extreme percentage returns can occur when entry premiums are very small.
- Results describe the observed dataset and do not guarantee future profitability.
- Individual trades may overlap in time and are not necessarily statistically independent.
- Python and SQL validation confirms aggregate consistency, not exhaustive row-by-row equivalence.
- The generated profitability CSV is excluded from GitHub because of its size and can be reproduced using the provided scripts.
