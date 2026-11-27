from connection import engine
from sqlalchemy import text

try:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT version();"))
        print("Successfully connected to Neon!")
        print(result.fetchone()[0])

except Exception as error:
    print("Database connection failed:")
    print(error)
