from sqlalchemy import text
from connection import engine

companies = [
    ("AAPL", "Apple Inc."),
    ("AMZN", "Amazon.com Inc."),
    ("JPM", "JPMorgan Chase & Co."),
    ("KO", "The Coca-Cola Company"),
    ("MSFT", "Microsoft Corporation"),
    ("NVDA", "NVIDIA Corporation"),
    ("TSLA", "Tesla Inc."),
    ("XOM", "Exxon Mobil Corporation"),
]

with engine.begin() as connection:
    for ticker, company_name in companies:
        connection.execute(
            text("""
                INSERT INTO companies (ticker, company_name)
                VALUES (:ticker, :company_name)
                ON CONFLICT (ticker) DO NOTHING
            """),
            {
                "ticker": ticker,
                "company_name": company_name
            }
        )

    result = connection.execute(
        text("SELECT ticker, company_name FROM companies ORDER BY ticker")
    )

    print("--- COMPANIES IN DATABASE ---")
    for row in result:
        print(f"{row.ticker}: {row.company_name}")

    count = connection.execute(
        text("SELECT COUNT(*) FROM companies")
    ).scalar_one()

    print(f"\nTotal companies: {count}")

    if count != 8:
        raise RuntimeError("Expected exactly 8 companies.")

print("\nCompany import successful!")
