"""Shared settings for the modeling scripts (feature lists, folders, constants)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent            # .../modeling
REPO_DIR = BASE_DIR.parent
DATABASE_DIR = REPO_DIR / "database"                  # contains connection.py
SQL_PATH = DATABASE_DIR / "feature_engineering" / "sql" / "modeling_dataset.sql"

DATA_DIR = BASE_DIR / "data"                          # local cache of the dataset (NOT committed)
MODEL_DIR = BASE_DIR / "models"                       # saved models (NOT committed)
OUTPUT_DIR = BASE_DIR / "outputs"                     # small reports and charts (committed)
DATASET_PATH = DATA_DIR / "modeling_dataset.csv"

for folder in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    folder.mkdir(exist_ok=True)

TARGET = "profitable"                                 # 1 = profitable, 0 = not profitable
ID_COLUMNS = ["prediction_id", "contract_id", "ticker", "entry_date", "exit_date"]

# Predictor columns, organised into the groups the project wants analysed.
# Every one of these is known on the entry date.
FEATURE_GROUPS = {
    "Implied volatility": ["implied_volatility"],
    "Greeks": ["delta", "gamma", "theta", "vega", "rho"],
    "Contract terms": ["is_call", "strike_price", "days_to_expiration", "moneyness"],
    "Underlying price": ["underlying_price"],
    "Quote spread": ["bid_ask_spread", "bid_ask_spread_pct"],
    "Liquidity and activity": ["volume", "trade_count", "bid_size", "ask_size"],
    "Market volatility (VIX)": ["vix_open", "vix_high", "vix_low", "vix_close"],
    "Economic uncertainty (EPU)": ["epu"],
    "Geopolitical risk (GPR)": ["gprd", "gprd_act", "gprd_threat", "gprd_ma7", "gprd_ma30"],
    "Interest rates": ["dgs1mo", "dgs3mo", "dgs1"],
}
FEATURES = [column for group in FEATURE_GROUPS.values() for column in group]

# Skewed, non-negative columns: log(1 + x) makes them friendlier for Logistic Regression
LOG_COLUMNS = ["volume", "trade_count", "bid_size", "ask_size", "bid_ask_spread_pct"]

# These describe the OUTCOME. They must never be used as predictors.
FORBIDDEN_AS_FEATURES = ["profitable", "exit_date", "exit_price", "return_pct",
                         "profit", "exit_value", "exit_method", "prediction_id"]

TEST_FRACTION = 0.20                                  # last 20% of entry dates are the test set
RANDOM_STATE = 42
