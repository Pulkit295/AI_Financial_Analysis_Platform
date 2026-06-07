import sqlite3
import pandas as pd
import os


class DatabaseManager:

    def __init__(self):
        """
        Initialize database path
        """
        self.db_path = os.path.join(
            os.path.dirname(
                os.path.dirname(
                    os.path.abspath(__file__)
                )
            ),
            "data",
            "financial_data.db"
        )

    def connect(self):
        """
        Create SQLite connection
        """
        return sqlite3.connect(self.db_path)

    def create_database(self):
        """
        Create stock_data table
        """

        conn = self.connect()
        cursor = conn.cursor()

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS stock_data (

            ticker TEXT NOT NULL,
            date TEXT NOT NULL,

            open REAL,
            high REAL,
            low REAL,
            close REAL,

            volume INTEGER,

            ma_7 REAL,
            ma_30 REAL,
            ma_90 REAL,

            rsi REAL,
            volatility REAL,

            daily_return REAL,
            sharpe_ratio REAL,

            PRIMARY KEY (ticker, date)
        )
        """)

        conn.commit()
        conn.close()

        print("✅ Database created successfully")

    def load_parquet_data(self):
        """
        Load processed parquet file into SQLite
        """

        parquet_path = os.path.join(
            os.path.dirname(
                os.path.dirname(
                    os.path.abspath(__file__)
                )
            ),
            "data",
            "processed",
            "processed_stocks.parquet"
        )

        if not os.path.exists(parquet_path):
            print(f"❌ File not found: {parquet_path}")
            return

        df = pd.read_parquet(parquet_path)

        print(f"Loaded {len(df)} rows from parquet")

        # Rename columns to lowercase
        df.columns = [
            "ticker",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "ma_7",
            "ma_30",
            "ma_90",
            "rsi",
            "volatility",
            "daily_return",
            "sharpe_ratio"
        ]

        conn = self.connect()

        df.to_sql(
            "stock_data",
            conn,
            if_exists="replace",
            index=False
        )

        conn.close()

        print(f"✅ {len(df)} rows inserted into SQLite")

    def get_stock_data(self, ticker):
        """
        Get all data for a specific ticker
        """

        conn = self.connect()

        query = """
        SELECT *
        FROM stock_data
        WHERE ticker = ?
        ORDER BY date
        """

        df = pd.read_sql_query(
            query,
            conn,
            params=(ticker,)
        )

        conn.close()

        return df

    def get_latest_prices(self):
        """
        Get latest record for each stock
        """

        conn = self.connect()

        query = """
        SELECT s.*
        FROM stock_data s
        INNER JOIN (
            SELECT ticker,
                   MAX(date) AS latest_date
            FROM stock_data
            GROUP BY ticker
        ) latest

        ON s.ticker = latest.ticker
        AND s.date = latest.latest_date
        """

        result = pd.read_sql_query(
            query,
            conn
        )

        conn.close()

        return result


if __name__ == "__main__":

    db = DatabaseManager()

    # Create database table
    db.create_database()

    # Load parquet data into SQLite
    db.load_parquet_data()

    # Test stock query
    print("\nAAPL Data (Last 5 Rows):")
    print(
        db.get_stock_data("AAPL").tail()
    )

    # Test latest prices query
    print("\nLatest Prices:")
    print(
        db.get_latest_prices()
    )