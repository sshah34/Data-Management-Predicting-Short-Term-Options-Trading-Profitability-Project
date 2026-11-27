from sqlalchemy import inspect
from connection import engine

inspector = inspect(engine)

print("--- DATABASE SCHEMA VERIFICATION ---")

tables = sorted(inspector.get_table_names())

for table in tables:
    print(f"\n{'=' * 55}")
    print(f"TABLE: {table}")
    print(f"{'=' * 55}")

    print("\nColumns:")
    for column in inspector.get_columns(table):
        print(f"  {column['name']} - {column['type']}")

    print("\nPrimary Key:")
    print(inspector.get_pk_constraint(table)["constrained_columns"])

    print("\nForeign Keys:")
    for fk in inspector.get_foreign_keys(table):
        print(
            f"  {fk['constrained_columns']} -> "
            f"{fk['referred_table']}.{fk['referred_columns']}"
        )

    print("\nUnique Constraints:")
    for constraint in inspector.get_unique_constraints(table):
        print(
            f"  {constraint['column_names']}"
        )

print("\n--- VERIFICATION COMPLETE ---")
print(f"Total tables: {len(tables)}")
