import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Load the environment variables from our .env file
load_dotenv()

# Retrieve the Neon database connection string
DATABASE_URL = os.getenv("DATABASE_URL")

# Make sure the connection string exists
if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from the .env file")

# Create the database engine
engine = create_engine(DATABASE_URL)
