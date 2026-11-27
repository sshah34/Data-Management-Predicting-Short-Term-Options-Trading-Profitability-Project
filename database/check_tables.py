from connection import engine
from sqlalchemy import text

query = text("""
    SELECT table_name
    FROM information_schema.tables
    WHERE table_schema = 'public'
    ORDER BY table_name;
""")

with engine.connect() as connection:
    results = connection.execute(query)

    tables = results.fetchall()

    if tables:
        print("Tables currently in your database:")
        for table in tables:
            print(table[0])
    else:
        print("Your database currently has no tables.")
