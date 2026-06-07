"""
PySpark Data Preprocessing and Feature Engineering

STUDENT TASK (30 points):
Implement PySpark-based data preprocessing and feature engineering for stock data

LEARNING OBJECTIVES:
- Load data into Spark DataFrames
- Use Window functions for time series features
- Calculate technical indicators (MA, RSI, Volatility)
- Handle missing values
- Save processed data as Parquet

EXPECTED OUTPUT:
- Parquet file: data/processed_stocks.parquet
- Columns: Ticker, Date, Open, High, Low, Close, Volume,
           MA_7, MA_30, MA_90, RSI, Volatility, Daily_Return, Sharpe_Ratio
- ~6270 rows (1254 per ticker × 5 tickers)
"""

import os
import glob
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
import shutil

os.environ["PYSPARK_PYTHON"] = r"C:\Users\Phulkit\OneDrive\Desktop\Pulkit\project_template\venv\Scripts\python.exe"
os.environ["PYSPARK_DRIVER_PYTHON"] = r"C:\Users\Phulkit\OneDrive\Desktop\Pulkit\project_template\venv\Scripts\python.exe"

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    STOCK_DATA_DIR, PROCESSED_DATA_DIR,
    MA_WINDOWS, RSI_WINDOW, VOLATILITY_WINDOW
)


class SparkPreprocessor:
    """PySpark-based data preprocessing and feature engineering"""

    def __init__(self, spark=None):
        """
        Initialize preprocessor with Spark session

        Args:
            spark: SparkSession (creates new one if None)

        TODO: Students - Complete initialization
        """
        # Spark Session is an entry point to pyspark
        # Give Title
        if spark is None:
            self.spark = SparkSession.builder \
                .appName("StockPreprocessing") \
                .config("spark.driver.memory", "4g") \
                .getOrCreate()
        
        else:
            self.spark=spark
        
    
    import glob

    def load_csv_files(self, data_dir):

        print("\nLoading CSV files...")

        csv_files = glob.glob(
            os.path.join(data_dir, "*.csv")
        )

        print("\nFiles Found:")

        for file in csv_files:
            print(file)

        df = self.spark.read \
            .option("header", "true") \
            .option("inferSchema", "true") \
            .csv(csv_files)

        print(f"\nLoaded {df.count()} rows")
        print(f"Columns: {df.columns}")

        return df

    def calculate_moving_averages(self, df, windows=[7, 30, 90]):
        """
        Calculate moving averages using PySpark Window functions

        Args:
            df: Spark DataFrame
            windows: List of window sizes (e.g., [7, 30, 90])

        Returns:
            DataFrame with MA columns added

        TODO: Students - Implement this function (8 points)

        HINTS:
        1. Window specification: Window.partitionBy('Ticker').orderBy('Date').rowsBetween(-N+1, 0)
        2. For 7-day MA: rowsBetween(-6, 0) means current row + previous 6 rows = 7 total
        3. Use F.avg('Close').over(window) to calculate average
        4. Create columns: MA_7, MA_30, MA_90
        5. Loop through window sizes to avoid code duplication

        FORMULA:
            MA_N = Average of last N closing prices
        """
        print(f"\nCalculating moving averages: {windows}")

        # YOUR CODE HERE
        for w in windows :
            ma_window=Window\
            .partitionBy("Ticker")\
            .orderBy("Date")\
            .rowsBetween(-(w-1),0) # (start,end) look at current row and few rows behind it and ignore everything else 

            df=df.withColumn(
                f"MA_{w}", # create new column
                F.avg("Close").over(ma_window) # apply formula
            )
        print("MA_7 MA_30 MA_90 created")
        return df

    def calculate_rsi(self, df, window=14):
        """
        Calculate RSI (Relative Strength Index)

        Args:
            df: Spark DataFrame
            window: RSI window size (default: 14)

        Returns:
            DataFrame with RSI column added

        TODO: Students - Implement this function (10 points)

        RSI FORMULA (5 steps):
        1. Calculate price changes: Change = Close - Previous Close
        2. Separate gains and losses:
           - Gain = Change if Change > 0 else 0
           - Loss = -Change if Change < 0 else 0
        3. Calculate average gain and loss over window (14 days)
           - Avg Gain = Average of Gains over window
           - Avg Loss = Average of Losses over window
        4. Calculate RS = Avg Gain / Avg Loss
        5. Calculate RSI = 100 - (100 / (1 + RS))

        HINTS:
        1. Use F.lag('Close', 1) to get previous day's close
        2. Use F.when() for conditional logic (separate gains/losses)
        3. Use Window.partitionBy('Ticker').orderBy('Date') for each stock
        4. Use rolling window: rowsBetween(-(window-1), 0) for averages
        5. Drop intermediate columns at the end to keep DataFrame clean

        RSI INTERPRETATION:
        - RSI > 70: Overbought (potential sell signal)
        - RSI < 30: Oversold (potential buy signal)
        - RSI = 50: Neutral
        """
        print(f"\nCalculating RSI (window={window})...")

        # YOUR CODE HERE
        order_window=Window\
        .partitionBy("Ticker")\
        .orderBy("Date")

        rolling_window=Window\
        .partitionBy("Ticker")\
        .orderBy("Date")\
        .rowsBetween(-(window-1),0)

        df=df.withColumn(
            "Prev_Close",
            F.lag("Close",1).over(order_window)
        )

        df = df.withColumn(
            "Change",
            F.col("Close") - F.col("Prev_Close")
        )

        df = df.withColumn(
            "Gain",
            F.when(F.col("Change") > 0,
               F.col("Change")).otherwise(0)
        )

        df = df.withColumn(
            "Loss",
            F.when(F.col("Change") < 0,
               -F.col("Change")).otherwise(0)
        )

        df = df.withColumn(
            "Avg_Gain",
            F.avg("Gain").over(rolling_window)
        )

        df = df.withColumn(
            "Avg_Loss",
            F.avg("Loss").over(rolling_window)
        )

        df = df.withColumn(
            "RS",
            F.col("Avg_Gain") / F.col("Avg_Loss")
        )

        df = df.withColumn(
            "RSI",
           F.lit(100) - (
               F.lit(100) / 
               (F.lit(1) + F.col("RS"))
               )
        )

        df = df.drop(
            "Prev_Close",
            "Change",
            "Gain",
            "Loss",
            "Avg_Gain",
            "Avg_Loss",
            "RS"
        )

        print("✅ RSI created")

        return df


    def calculate_volatility(self, df, window=30):
        """
        Calculate rolling volatility (standard deviation of close prices)

        Args:
            df: Spark DataFrame
            window: Volatility window size (default: 30)

        Returns:
            DataFrame with Volatility column added

        TODO: Students - Implement this function (3 points)

        FORMULA:
            Volatility = Standard Deviation of Close price over rolling window

        HINTS:
        1. Use Window.partitionBy('Ticker').orderBy('Date').rowsBetween(-(window-1), 0)
        2. Use F.stddev('Close').over(window) to calculate rolling std dev
        3. Higher volatility = more risky stock
        """
        print(f"\nCalculating volatility (window={window})...")

        # YOUR CODE HERE
        vol_window = Window\
        .partitionBy("Ticker")\
        .orderBy("Date")\
        .rowsBetween(-(window-1),0)

        df=df.withColumn(
            "Volatility",
            F.stddev("Close").over(vol_window)
        )
        print("Volatility Created")
        return df


    def calculate_returns(self, df):
        """
        Calculate daily returns and Sharpe ratio

        Args:
            df: Spark DataFrame

        Returns:
            DataFrame with Daily_Return and Sharpe_Ratio columns

        TODO: Students - Implement this function (4 points)

        DAILY RETURN FORMULA:
            Daily_Return = (Close - Previous Close) / Previous Close

        SHARPE RATIO FORMULA:
            Sharpe_Ratio = Mean(Daily_Return) / Std_Dev(Daily_Return)

        HINTS:
        1. Use lag() to get previous close
        2. Use Window functions for mean and stddev
        """
        print(f"\nCalculating returns and Sharpe ratio...")
        
        order_window=Window\
        .partitionBy("Ticker")\
        .orderBy("Date")

        sharpe_window=Window\
        .partitionBy("Ticker")

        df=df.withColumn(
            "Prev_Close",
            F.lag("Close",1).over(order_window)
        )

        df=df.withColumn(
            "Daily_Return",
            (F.col("Close")-F.col("Prev_Close"))
            / F.col("Prev_Close")
        )

        df=df.withColumn(
            "Mean_Return",
            F.avg("Daily_Return").over(sharpe_window)
        )

        df=df.withColumn(
            "Std_Return",
            F.stddev("Daily_Return").over(sharpe_window)

        )

        df=df.withColumn(
            "Sharpe_Ratio",
            F.col("Mean_Return")
            / F.col("Std_Return")
        )

        df=df.drop(
            "Prev_Close",
            "Mean_Return",
            "Std_Return"
        )

        print(f"  ✅ Created Daily_Return and Sharpe_Ratio columns")
        return df

    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset

        Args:
            df: Spark DataFrame

        Returns:
            DataFrame with missing values handled

        TODO: Students - Implement missing value handling

        STRATEGIES:
        1. Drop rows with missing critical values (Open, High, Low, Close, Volume)
        2. Forward fill missing indicator values (MA, RSI, etc.)
        3. Or drop rows with any missing values

        HINTS:
        - Use df.dropna() to drop rows with null values
        - Or use df.na.fill() to fill with specific values
        """
        print(f"\nHandling missing values...")
        before=df.count()
        df=df.dropna()
        after=df.count()
        print(f"Removed {before-after} rows")
        return df

    def save_to_parquet(self, df, output_path):
        """
        Save processed data to Parquet format

        Args:
            df: Processed Spark DataFrame
            output_path: Path to save Parquet file

        TODO: Students - Save DataFrame as Parquet (2 points)

        HINTS:
        - Use df.write.parquet()
        - Use mode='overwrite' to replace existing files
        - Parquet is columnar format, faster than CSV
        """
        print(f"\nSaving to Parquet: {output_path}")
        
        pandas_df = df.toPandas()

        
        # Delete old output if it exists
        if os.path.exists(output_path):
            if os.path.isdir(output_path):
                shutil.rmtree(output_path)
            else:
                os.remove(output_path)

        pandas_df.to_parquet(
            output_path,
            index=False
        )

        print(f"✅ Saved processed data to {output_path}")


def run_preprocessing(spark=None):
    """
    Main function to run preprocessing pipeline

    TODO: Students - Complete this function

    STEPS:
    1. Create SparkPreprocessor instance
    2. Load CSV files
    3. Run preprocessing
    4. Save to Parquet
    5. Show sample data
    """
    print("="*60)
    print("PYSPARK DATA PREPROCESSING")
    print("="*60)
    
    preprocessor = SparkPreprocessor(spark)

    # Load CSV files
    df = preprocessor.load_csv_files(STOCK_DATA_DIR)

    # Feature Engineering
    df = preprocessor.calculate_moving_averages(df)

    df = preprocessor.calculate_rsi(df)

    df = preprocessor.calculate_volatility(df)

    df = preprocessor.calculate_returns(df)
    
    # Clean data
    df = preprocessor.handle_missing_values(df)

    # Show schema
    print("\nFinal Schema:")
    df.printSchema()

    # Show sample rows
    print("\nSample Data:")
    df.show(5, truncate=False)

    # Save output
    output_path = os.path.join(
        PROCESSED_DATA_DIR,
        "processed_stocks.parquet"
    )

    preprocessor.save_to_parquet(
        df,
        output_path
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)

    print(f"Total Rows : {df.count()}")
    print(f"Total Columns : {len(df.columns)}")


    return df


if __name__ == "__main__":
    spark = SparkSession.builder \
        .appName("StockPreprocessing") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    run_preprocessing(spark)

    spark.stop()
