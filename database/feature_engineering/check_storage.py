"""
Read-only check of how full the Neon database is.

Run from the repository root:
    python database/feature_engineering/check_storage.py

Neon's free plan has a small storage limit (check the real number in the Neon console
under Billing / Usage; the team notes say 1 GB, but verify). Tell this script the limit:

    NEON_STORAGE_LIMIT_MB=512 python database/feature_engineering/check_storage.py

The default is a cautious 512 MB. The row-size numbers below are rough estimates, so
treat the projection as a warning, not a guarantee.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # database/ (connection.py)

from sqlalchemy import text
from connection import engine

LIMIT_MB = float(os.getenv("NEON_STORAGE_LIMIT_MB", "512"))
SAFETY_FRACTION = 0.90                 # never plan to fill more than 90% of the limit

# Rough bytes per row including the primary-key index (estimates, verified after insert)
BYTES_PER_FEATURE_ROW = 200
BYTES_PER_PREDICTION_ROW = 260         # Person 2's table: more indexes
PREDICTION_ROWS = 1_312_647


def get_sizes(connection):
    total = connection.execute(text("SELECT pg_database_size(current_database())")).scalar_one()
    tables = connection.execute(text("""
        SELECT c.relname, pg_total_relation_size(c.oid) AS bytes
        FROM pg_class c
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relkind = 'r'
        ORDER BY bytes DESC
    """)).all()
    return total, tables


def check_storage(new_feature_rows):
    """Print storage status. Returns True if the feature insert fits comfortably."""
    mb = 1024 * 1024
    with engine.connect() as connection:
        total, tables = get_sizes(connection)

    print("--- NEON STORAGE ---")
    print(f"Assumed storage limit: {LIMIT_MB:,.0f} MB (set NEON_STORAGE_LIMIT_MB to change)")
    print(f"Database size now    : {total / mb:,.1f} MB ({total / mb / LIMIT_MB * 100:.1f}% of limit)")
    for name, size in tables:
        print(f"   {name:<22}{size / mb:>9,.1f} MB")

    feature_mb = new_feature_rows * BYTES_PER_FEATURE_ROW / mb
    prediction_mb = PREDICTION_ROWS * BYTES_PER_PREDICTION_ROW / mb
    after_features = total / mb + feature_mb
    after_both = after_features + prediction_mb
    budget = LIMIT_MB * SAFETY_FRACTION

    print(f"\nEstimated size of {new_feature_rows:,} feature rows: about {feature_mb:,.0f} MB")
    print(f"Estimated database size after features        : {after_features:,.0f} MB")
    print(f"Estimated size after Person 2's prediction table: {after_both:,.0f} MB (budget {budget:,.0f} MB)")

    fits_features = after_features <= budget
    fits_both = after_both <= budget
    print("\nFeature insert fits within budget:", "YES" if fits_features else "NO")
    if fits_features and not fits_both:
        print("WARNING: the prediction table afterwards may not fit. Tell the team before writing.")
    return fits_features


if __name__ == "__main__":
    check_storage(new_feature_rows=1_400_000)
