import os
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

def load_data_from_db():
    base_dir = r"C:\Users\Phulkit\OneDrive\Desktop\Pulkit\project_template"
    
    # Dono possible locations ko check karte hain jahan financial_data.db ho sakti hai
    path_options = [
        os.path.join(base_dir, "data", "financial_data.db"),
        os.path.join(base_dir, "financial_data.db")
    ]
    
    db_path = None
    for path in path_options:
        if os.path.exists(path):
            db_path = path
            break
            
    if not db_path:
        raise FileNotFoundError("Bhai, pure project me 'financial_data.db' file nahi mili! Ek baar check karo ki file project folder me kahan save hui hai.")
        
    print(f"🚀 Connecting to Database at: {db_path}")
    conn = sqlite3.connect(db_path)
    
    try:
        # Tables detect karne ke liye runtime script
        tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
        table_list = tables['name'].tolist()
        print(f"📦 Found Tables in DB: {table_list}")
        
        # Base target table select logic
        target_table = 'stock_data' if 'stock_data' in table_list else (table_list[0] if table_list else None)
        if not target_table:
            raise RuntimeError("Database ke andar koi bhi table nahi mili!")
            
        print(f"📖 Reading data from table: '{target_table}'")
        df = pd.read_sql_query(f"SELECT * FROM {target_table}", conn)
        
    except Exception as e:
        conn.close()
        raise RuntimeError(f"Database query processing failed: {e}")
        
    conn.close()
    return df

def build_features_and_labels(df):

    df.columns = [col.lower() for col in df.columns]

    if 'ticker' not in df.columns and 'symbol' in df.columns:
        df.rename(columns={'symbol': 'ticker'}, inplace=True)

    df['date'] = pd.to_datetime(df['date'])

    grouped = df.groupby('ticker').agg(
        total_return=('daily_return',
                      lambda x: (x + 1).prod() - 1 if len(x.dropna()) > 0 else 0),
        avg_rsi=('rsi', 'mean'),
        current_rsi=('rsi', 'last'),
        volatility=('volatility', 'mean'),
        sharpe_ratio=('sharpe_ratio', 'mean'),
        current_volatility=('volatility', 'last'),
        current_sharpe=('sharpe_ratio', 'last')
    ).reset_index()

    

    latest = (
        df.sort_values('date')
          .groupby('ticker')
          .last()
          .reset_index()
    )

    grouped = grouped.merge(
        latest[['ticker', 'ma_7', 'ma_30', 'ma_90', 'close']],
        on='ticker'
    )

    recent_returns = []

    for ticker in df['ticker'].unique():

        stock = (
            df[df['ticker'] == ticker]
            .sort_values('date')
        )

        return_7d = 0
        return_30d = 0

        if len(stock) >= 7:
            return_7d = (
                stock['close'].iloc[-1] /
                stock['close'].iloc[-7]
            ) - 1

        if len(stock) >= 30:
            return_30d = (
                stock['close'].iloc[-1] /
                stock['close'].iloc[-30]
            ) - 1

        recent_returns.append({
            'ticker': ticker,
            'return_7d': return_7d,
            'return_30d': return_30d
        })

    returns_df = pd.DataFrame(recent_returns)

    grouped = grouped.merge(
        returns_df,
        on='ticker'
    )

    grouped['trend_score'] = np.where(
        (grouped['ma_7'] > grouped['ma_30']) &
        (grouped['ma_30'] > grouped['ma_90']),
        10,
        np.where(
            grouped['ma_7'] > grouped['ma_30'],
            7,
            4
        )
    )

    grouped['scaled_return'] = (
        (grouped['total_return'] - grouped['total_return'].min()) /
        (grouped['total_return'].max() -
         grouped['total_return'].min() + 1e-5)
    ) * 10

    grouped['scaled_rsi'] = (
        grouped['current_rsi'] / 100.0
    ) * 10

    grouped['composite_score'] = (
        (grouped['scaled_return'] * 0.30) +
        (grouped['trend_score'] * 0.20) +
        (grouped['scaled_rsi'] * 0.15) +
        (grouped['volatility'] * 0.15) +
        (grouped['sharpe_ratio'] * 0.20)
    )

    def assign_label(score):

        if score >= 7:
            return "High"

        elif score >= 4.5:
            return "Medium"

        return "Low"

    grouped['label'] = grouped['composite_score'].apply(assign_label)

    return grouped

def train_classifier():
    print("="*60)
    print("TRAINING INVESTMENT CLASSIFIER")
    print("="*60)
    
    raw_df = load_data_from_db()
    features_df = build_features_and_labels(raw_df)
    
    print("\n📊 Generated Investment Scores & Classifications Matrix:")
    print(features_df[['ticker', 'composite_score', 'label']])
    
    feature_cols = [
        'scaled_return',
        'trend_score',
        'scaled_rsi',
        'volatility',
        'sharpe_ratio',
        'return_7d',
        'return_30d',
        'current_volatility',
        'current_sharpe'
    ]
    X = features_df[feature_cols]
    y = features_df['label']
    
    # Synthetic multiplication for dataset expansion balancing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print(f"Total stocks analyzed: {len(features_df)}")
    print("Evaluation is limited because only 5 stocks are available.")
    
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    
    preds = clf.predict(X_test)
    print(f"\n🎯 Model Classification Training Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%")

    print("\nClassification Results:")

    for _, row in features_df.iterrows():
        print(
            f"{row['ticker']}: "
            f"{row['label']} "
            f"(Score: {row['composite_score']:.2f})"
    )

    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    
    output_dir = os.path.join("data", "models")
    os.makedirs(output_dir, exist_ok=True)
    
    importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": clf.feature_importances_
})

    importance_df.sort_values(
        "importance",
        ascending=False
).to_csv(
    os.path.join(output_dir, "feature_importance.csv"),
    index=False
)
    

    features_df.to_csv(os.path.join(output_dir, "classification_results.csv"), index=False)

    features_df[
        ['ticker', 'composite_score', 'label']
    ].to_csv(
        os.path.join(
            output_dir,
            "investment_summary.csv"
        ),
        index=False
)
    joblib.dump(clf, os.path.join(output_dir, "random_forest_classifier.pkl"))
    print(f"\n✅ Task 5 Successfully Complete! Classifications exported to {output_dir}")

if __name__ == "__main__":
    train_classifier()