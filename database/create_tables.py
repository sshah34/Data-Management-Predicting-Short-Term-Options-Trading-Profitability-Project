from pathlib import Path
from sqlalchemy import inspect, text
from connection import engine

# Locate and read the SQL schema
schema_file = Path(__file__).with_name("schema.sql")
schema_sql = schema_file.read_text()

# Execute all SQL statements in one transaction
statements = [
    statement.strip()
    for statement in schema_sql.split(";")
    if statement.strip()
]

print(f"Found {len(statements)} SQL statements.")
print("Connecting to Neon PostgreSQL...")

with engine.begin() as connection:
    for statement in statements:
        connection.execute(text(statement))

# Verify the tables
inspector = inspect(engine)
tables = inspector.get_table_names()

print("\n--- DATABASE TABLES CREATED ---")

for table in sorted(tables):
    print(table)

print(f"\nTotal tables found: {len(tables)}")

if len(tables) != 8:
    raise RuntimeError("Expected 8 tables. Please investigate.")

print("\nSchema creation and verification successful!")

