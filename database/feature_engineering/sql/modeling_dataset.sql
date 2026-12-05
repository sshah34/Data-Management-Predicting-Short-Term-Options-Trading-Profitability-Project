-- Final modeling dataset: entry-date features + target. READ-ONLY query, changes nothing.
-- Run it in the Neon SQL editor or from Python with pd.read_sql, once Person 2 has filled prediction_dataset.
--
-- Every column below is known on the entry date (end-of-day snapshot of day T).
-- exit_date is selected ONLY so the train/test split can drop overlapping windows.
-- exit_price and return_pct are deliberately NOT selected; profitable is the TARGET only.

SELECT
    -- identifiers and dates: keep for tracking and the chronological split, do NOT feed to the model as numbers
    p.prediction_id,
    p.contract_id,
    oc.ticker,
    p.entry_date,
    p.exit_date,        -- tracking only: used to avoid overlapping windows in the train/test split, NEVER a predictor

    -- categorical / contract description
    oc.option_type,
    oc.strike_price,

    -- Person 3 features (option_features)
    f.underlying_price,
    f.implied_volatility,
    f.delta, f.gamma, f.theta, f.vega, f.rho,
    f.days_to_expiration,
    f.moneyness,
    f.bid_ask_spread,
    f.bid_ask_spread_pct,

    -- liquidity and trading activity on the entry date
    o.volume,
    o.trade_count,
    o.bid_size,
    o.ask_size,

    -- market and economic indicators on the entry date
    m.vix_close, m.vix_open, m.vix_high, m.vix_low,
    m.epu,
    m.gprd, m.gprd_act, m.gprd_threat, m.gprd_ma7, m.gprd_ma30,
    m.dgs1mo, m.dgs3mo, m.dgs1,

    -- TARGET
    p.profitable

FROM prediction_dataset p
JOIN option_features f
    ON f.contract_id = p.contract_id AND f.observation_date = p.entry_date
JOIN option_observations o
    ON o.contract_id = p.contract_id AND o.observation_date = p.entry_date
JOIN option_contracts oc
    ON oc.contract_id = p.contract_id
JOIN market_indicators m
    ON m.observation_date = p.entry_date
ORDER BY p.entry_date, p.contract_id;

-- Optional: save it as a view so teammates can write SELECT * FROM modeling_dataset.
-- A view stores no data (no extra storage) but it IS a schema addition, so get team approval first.
-- CREATE VIEW modeling_dataset AS <the SELECT above, without ORDER BY>;
