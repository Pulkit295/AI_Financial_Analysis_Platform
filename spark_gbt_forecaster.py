"""
Spark MLlib Gradient Boosted Trees for Time Series Forecasting

STUDENT TASK (35 points):
Implement time series forecasting using Spark MLlib GBT Regressor

LEARNING OBJECTIVES:
- Create lagged features for time series
- Train Gradient Boosted Trees model
- Make multi-step predictions
- Evaluate model performance

EXPECTED OUTPUT:
- Trained model saved to data/models/spark_gbt_forecaster/
- Test R² Score: 0.90+ (90%+ accuracy)
- Test RMSE: $25-40
- Mean % Error: < 10%
"""

from pyspark.sql import SparkSession
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
from pyspark.sql.functions import col, lag,lead
from pyspark.sql.window import Window
import os
import sys
import pandas as pd
import random
from datetime import timedelta
import shutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import MODEL_DIR, LOOKBACK_DAYS, FORECAST_DAYS, \
    GBT_MAX_ITER, GBT_MAX_DEPTH, GBT_LEARNING_RATE


class SparkGBTForecaster:
    """
    Time Series Forecasting using Spark MLlib Gradient Boosted Trees

    TODO: Students - Complete all methods marked with TODO
    """

    def __init__(self, spark=None, lookback_days=30, forecast_days=7):
        """
        Initialize forecaster

        Args:
            spark: SparkSession
            lookback_days: Number of historical days to use as features
            forecast_days: Number of days to forecast

        TODO: Complete initialization
        """
        self.spark = spark
        self.lookback_days = lookback_days
        self.forecast_days = forecast_days
        self.model = None
        self.pipeline_model = None
        self.feature_columns = []

    def create_lagged_features(self, df):
        """
        Create lagged features for time series forecasting

        Args:
            df: Spark DataFrame with columns [Ticker, Date, Open, High, Low, Close, Volume]

        Returns:
            DataFrame with lagged features

        TODO: Students - Implement this function (15 points)

        TASK:
        Create 150 lagged features:
        - Close_lag_1 to Close_lag_30 (30 features)
        - Open_lag_1 to Open_lag_30 (30 features)
        - High_lag_1 to High_lag_30 (30 features)
        - Low_lag_1 to Low_lag_30 (30 features)
        - Volume_lag_1 to Volume_lag_30 (30 features)

        IMPORTANT: Create features in BATCHES to avoid StackOverflowError!

        HINTS:
        1. Use Window.partitionBy('Ticker').orderBy('Date')
        2. Use lag(col, N) to get value N days ago
        3. Create in batches: 1-10, 11-20, 21-30
        4. Use .cache() and .count() after each batch

        EXAMPLE:
            window = Window.partitionBy('Ticker').orderBy('Date')
            for lag_days in range(1, 11):  # Batch 1: lag 1-10
                df = df.withColumn(f'Close_lag_{lag_days}',
                                   lag(col('Close'), lag_days).over(window))
            df = df.cache()
            df.count()  # Force computation

            # Repeat for batches 11-20 and 21-30
        """
        print(f"Creating {self.lookback_days}-day lagged features...")
        
        window=Window.partitionBy("Ticker").orderBy("Date")

        columns_to_lag=[   # columns from which we are creating lag
            "Close",
            "Open",
            "High",
            "Low",
            "Volume"
        ]

        self.feature_columns=[] # all the lag values store here 

        for start,end in [(1,11),(11,21),(21,31)]:

            for lag_day in range(start,end): # create batches and execute for days
                
                for column_name in columns_to_lag:
                    feature_name=f"{column_name}_lag_{lag_day}" # add new feature with this name

                    df=df.withColumn(
                        feature_name,
                        lag(col(column_name),lag_day).over(window) # lag calculations 
                    )

                    self.feature_columns.append(feature_name) # adding to empty list we created
            
            df=df.cache()
            df.count()

            print(f"Batch {start}-{end-1} completed")
        
        df=df.dropna()

        print(f"Created {len(self.feature_columns)} lagged features")
        return df

    def train(self, spark_df):
        """
        Train the GBT model

        Args:
            spark_df: Spark DataFrame with features

        Returns:
            dict: Training metrics

        TODO: Students - Implement training (10 points)

        STEPS:
        1. Create lagged features
        2. Rename 'target' to 'label'
        3. Split data: 80% train, 10% val, 10% test
        4. Create VectorAssembler
        5. Create GBTRegressor
        6. Create Pipeline
        7. Train model
        8. Evaluate on train/val/test sets

        HINTS:
        - Use VectorAssembler to combine features into single vector
        - Use GBTRegressor with hyperparameters from config
        - Use RegressionEvaluator for metrics (RMSE, R², MAE)
        """
        print("Training Gradient Boosted Trees model...")

        df=self.create_lagged_features(spark_df)
        window=Window.partitionBy("Ticker").orderBy("Date")

        df=df.withColumn(
            "target",
            lead("Close",7).over(window)
        )

        df=df.dropna()

        df=df.withColumnRenamed(
            "target",
            "label"
        )

        print(f"Training rows : {df.count()}")

        train_df,val_df,test_df=df.randomSplit(
            [0.8,0.1,0.1],
            seed=42
        )
        print(f"Train Rows: {train_df.count()}") 
        print(f"Validation Rows: {val_df.count()}") 
        print(f"Test Rows: {test_df.count()}")

        assembler=VectorAssembler(
            inputCols=self.feature_columns,
            outputCol="features"
        )

        gbt = GBTRegressor( featuresCol="features", 
                           labelCol="label",
                             maxIter=GBT_MAX_ITER, 
                             maxDepth=GBT_MAX_DEPTH, 
                             stepSize=GBT_LEARNING_RATE
                        )
        pipeline=Pipeline(
            stages=[
                assembler,
                gbt
            ]
        )

        print("Training Model...")

        self.pipeline_model=pipeline.fit(train_df)

        train_pred = self.pipeline_model.transform(train_df) 
        val_pred = self.pipeline_model.transform(val_df) 
        test_pred = self.pipeline_model.transform(test_df)

        rmse_eval = RegressionEvaluator( labelCol="label", 
                                        predictionCol="prediction", 
                                        metricName="rmse" 
                                        ) 
        r2_eval = RegressionEvaluator( labelCol="label", 
                                      predictionCol="prediction", 
                                      metricName="r2" 
                                      )

        mae_eval = RegressionEvaluator( labelCol="label", 
                                       predictionCol="prediction", 
                                       metricName="mae" ) 
        metrics = { "train_rmse": rmse_eval.evaluate(train_pred), 
                   "val_rmse": rmse_eval.evaluate(val_pred), 
                   "test_rmse": rmse_eval.evaluate(test_pred), 
                   "test_r2": r2_eval.evaluate(test_pred), 
                   "test_mae": mae_eval.evaluate(test_pred) 
                   }
        
        print("\n Model Performance")

        for metric,value in metrics.items():
            print(f"{metric}:{value:.4f}")
        
        return metrics
    

    def predict_future(self, df, ticker, num_days=7):
        """
        Predict future stock prices

        Args:
            df: Spark DataFrame with historical data
            ticker: Stock ticker
            num_days: Number of days to predict

        Returns:
            Pandas DataFrame with predictions

        TODO: Students - Implement prediction (10 points)

        STEPS:
        1. Filter data for specific ticker
        2. Create lagged features
        3. Get most recent features
        4. Make prediction
        5. Add realistic variation between days

        IMPORTANT: Add 1% random variation to avoid same predictions
        """
        ticker_df = df.filter(
            col("Ticker") == ticker
        )

        ticker_df = self.create_lagged_features(
            ticker_df
        )

        latest_row = ticker_df.orderBy(
            col("Date").desc()
        ).limit(1)

        prediction_df = self.pipeline_model.transform(
            latest_row
        )

        base_prediction = prediction_df.select(
            "prediction"
        ).collect()[0]["prediction"]

        last_date = latest_row.select(
            "Date"
        ).collect()[0]["Date"]

        future_predictions = []


        for i in range(num_days):

            variation = random.uniform(
                -0.01,
                0.01
        )

            predicted_price = base_prediction * (
                1 + variation
        )     

            future_predictions.append({
                "Date": last_date + timedelta(days=i + 1),
                "Predicted_Close": round(
                    predicted_price,
                    2
            )
        })

        return pd.DataFrame(
            future_predictions
        )

    def save_model(self, filepath):
        """Save trained model"""
        
        if os.path.exists(filepath):
            shutil.rmtree(filepath)
        
        self.pipeline_model.write().overwrite().save(filepath)
        print(f"Model saved: {filepath}")

    def load_model(self, filepath):
        """Load trained model"""
        from pyspark.ml import PipelineModel
        self.pipeline_model = PipelineModel.load(filepath)
        print(f"Model loaded: {filepath}")
    
    
if __name__ == "__main__":
    """
    Test your forecaster

    Usage: python ml_models/spark_gbt_forecaster.py
    """
spark = SparkSession.builder \
      .appName("SparkGBTForecaster") \
      .master("local[*]") \
      .getOrCreate() 

parquet_path = os.path.join( os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data",
                             "processed", 
                             "processed_stocks.parquet"
                            )

print(f"Loading data from: {parquet_path}") 

df = spark.read.parquet(parquet_path) 

forecaster = SparkGBTForecaster( 
    spark=spark, 
    lookback_days=LOOKBACK_DAYS, 
    forecast_days=FORECAST_DAYS 
    ) 

metrics = forecaster.train(df) 


# Future prediction
# Get all tickers
tickers = [
    row["Ticker"]
    for row in df.select("Ticker").distinct().collect()
]

print(f"\nFound {len(tickers)} tickers")

# Generate predictions for each ticker
for ticker in tickers:

    future_predictions = forecaster.predict_future(
        df,
        ticker,
        7
    )

    output_file = (
        f"data/models/{ticker.lower()}_predictions.csv"
    )

    future_predictions.to_csv(
        output_file,
        index=False
    )

    print(f"\n{ticker} Predictions:")
    print(future_predictions)

    print(f"Saved: {output_file}")
spark.stop()