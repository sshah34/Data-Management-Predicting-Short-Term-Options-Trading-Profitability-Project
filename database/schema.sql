
-- 1. Companies
CREATE TABLE companies (
    ticker VARCHAR(10) PRIMARY KEY,
    company_name VARCHAR(100) NOT NULL
);


-- 2. Option Contracts
CREATE TABLE option_contracts (
    contract_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticker VARCHAR(10) NOT NULL,
    expiration_date DATE NOT NULL,
    strike_price NUMERIC(18, 8) NOT NULL CHECK (strike_price > 0),
    option_type VARCHAR(4) NOT NULL
        CHECK (option_type IN ('CALL', 'PUT')),

    CONSTRAINT fk_option_contracts_company
        FOREIGN KEY (ticker) REFERENCES companies(ticker),

    CONSTRAINT uq_option_contract
        UNIQUE (ticker, expiration_date, strike_price, option_type)
);


-- 3. Stock Observations
CREATE TABLE stock_observations (
    ticker VARCHAR(10) NOT NULL,
    observation_date DATE NOT NULL,
    created TIMESTAMPTZ NOT NULL,
    last_trade TIMESTAMPTZ NOT NULL,

    open NUMERIC(18, 8),
    high NUMERIC(18, 8),
    low NUMERIC(18, 8),
    close NUMERIC(18, 8),

    volume BIGINT CHECK (volume >= 0),
    trade_count BIGINT CHECK (trade_count >= 0),

    bid_size BIGINT CHECK (bid_size >= 0),
    bid_exchange TEXT,
    bid NUMERIC(18, 8) CHECK (bid >= 0),
    bid_condition TEXT,

    ask_size BIGINT CHECK (ask_size >= 0),
    ask_exchange TEXT,
    ask NUMERIC(18, 8) CHECK (ask >= 0),
    ask_condition TEXT,

    PRIMARY KEY (ticker, observation_date),

    CONSTRAINT fk_stock_observations_company
        FOREIGN KEY (ticker) REFERENCES companies(ticker)
);


-- 4. Market Indicators
CREATE TABLE market_indicators (
    observation_date DATE PRIMARY KEY,

    vix_open NUMERIC(18, 8),
    vix_high NUMERIC(18, 8),
    vix_low NUMERIC(18, 8),
    vix_close NUMERIC(18, 8),

    epu NUMERIC(18, 8),

    n10d NUMERIC(18, 8),
    gprd NUMERIC(18, 8),
    gprd_act NUMERIC(18, 8),
    gprd_threat NUMERIC(18, 8),
    gprd_ma30 NUMERIC(18, 8),
    gprd_ma7 NUMERIC(18, 8),

    dgs1 NUMERIC(18, 8),
    dgs1mo NUMERIC(18, 8),
    dgs3mo NUMERIC(18, 8)
);


-- 5. Dividends
CREATE TABLE dividends (
    ticker VARCHAR(10) NOT NULL,
    ex_dividend_date DATE NOT NULL,
    dividend_per_share NUMERIC(18, 8) NOT NULL
        CHECK (dividend_per_share > 0),

    PRIMARY KEY (ticker, ex_dividend_date),

    CONSTRAINT fk_dividends_company
        FOREIGN KEY (ticker) REFERENCES companies(ticker)
);


-- 6. Option Observations
CREATE TABLE option_observations (
    contract_id BIGINT NOT NULL,
    observation_date DATE NOT NULL,
    created TIMESTAMPTZ NOT NULL,
    last_trade TIMESTAMPTZ NOT NULL,

    open NUMERIC(18, 8),
    high NUMERIC(18, 8),
    low NUMERIC(18, 8),
    close NUMERIC(18, 8),

    volume BIGINT CHECK (volume >= 0),
    trade_count BIGINT CHECK (trade_count >= 0),

    bid_size BIGINT CHECK (bid_size >= 0),
    bid_exchange TEXT,
    bid NUMERIC(18, 8) CHECK (bid >= 0),
    bid_condition TEXT,

    ask_size BIGINT CHECK (ask_size >= 0),
    ask_exchange TEXT,
    ask NUMERIC(18, 8) CHECK (ask >= 0),
    ask_condition TEXT,

    crossed_quote BOOLEAN NOT NULL,

    PRIMARY KEY (contract_id, observation_date),

    CONSTRAINT fk_option_observations_contract
        FOREIGN KEY (contract_id)
        REFERENCES option_contracts(contract_id)
);


-- 7. Option Features
CREATE TABLE option_features (
    contract_id BIGINT NOT NULL,
    observation_date DATE NOT NULL,

    underlying_price NUMERIC(18, 8),
    implied_volatility NUMERIC(18, 8),

    delta NUMERIC(18, 8),
    gamma NUMERIC(18, 8),
    theta NUMERIC(18, 8),
    vega NUMERIC(18, 8),
    rho NUMERIC(18, 8),

    days_to_expiration INTEGER,
    moneyness NUMERIC(18, 8),
    bid_ask_spread NUMERIC(18, 8),
    bid_ask_spread_pct NUMERIC(18, 8),

    PRIMARY KEY (contract_id, observation_date),

    CONSTRAINT fk_option_features_observation
        FOREIGN KEY (contract_id, observation_date)
        REFERENCES option_observations(contract_id, observation_date),

    CONSTRAINT fk_option_features_market_date
        FOREIGN KEY (observation_date)
        REFERENCES market_indicators(observation_date)
);


-- 8. Prediction Dataset
CREATE TABLE prediction_dataset (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    contract_id BIGINT NOT NULL,
    entry_date DATE NOT NULL,
    exit_date DATE NOT NULL,

    entry_price NUMERIC(18, 8) NOT NULL CHECK (entry_price > 0),
    exit_price NUMERIC(18, 8) NOT NULL CHECK (exit_price >= 0),

    return_pct NUMERIC(18, 8) NOT NULL,
    profitable BOOLEAN NOT NULL,

    CONSTRAINT uq_prediction_window
        UNIQUE (contract_id, entry_date, exit_date),

    CONSTRAINT chk_prediction_dates
        CHECK (exit_date > entry_date),

    CONSTRAINT fk_prediction_entry_features
        FOREIGN KEY (contract_id, entry_date)
        REFERENCES option_features(contract_id, observation_date),

    CONSTRAINT fk_prediction_exit_observation
        FOREIGN KEY (contract_id, exit_date)
        REFERENCES option_observations(contract_id, observation_date)
);


-- Helpful indexes for common lookups
CREATE INDEX idx_option_contracts_ticker
    ON option_contracts(ticker);

CREATE INDEX idx_option_observations_date
    ON option_observations(observation_date);

CREATE INDEX idx_prediction_dataset_entry_date
    ON prediction_dataset(entry_date);

CREATE INDEX idx_prediction_dataset_contract
    ON prediction_dataset(contract_id);

