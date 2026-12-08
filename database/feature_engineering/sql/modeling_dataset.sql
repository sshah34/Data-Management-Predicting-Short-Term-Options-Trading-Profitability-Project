SELECT
    -- identifiers and dates: keep for tracking and the chronological split, don't feed to the model as numbers
    p.prediction_id,
    p.contract_id,
    oc.ticker,
    p.entry_date,
    p.exit_date,        -- tracking only: used to avoid overlapping windows in the train/test split, not used as a predictor

    -- categorical / contract description
    oc.option_type,
    oc.strike_price,

    -- option features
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

