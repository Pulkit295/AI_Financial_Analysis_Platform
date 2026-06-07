# AI-Powered Financial Analysis Platform

An end-to-end Data Engineering, Machine Learning, and Large Language Model (LLM) system designed to orchestrate scalable financial pipelines, model stock price trajectories, and provide interactive AI-driven investment analysis.

---

## 🏗️ Technical Architecture & System Overview

This platform is structured as a modular data product divided into four core execution layers:

### 1. Data Ingestion & ETL Layer
* **Automated Ingestion:** Implements an asynchronous ingestion engine utilizing `yfinance` to capture 5 years of historical financial data for primary market tickers (`AAPL`, `MSFT`, `GOOGL`, `AMZN`, `TSLA`).
* **Distributed Processing (PySpark):** Handles batch configurations using optimized **Spark SQL Window functions** to construct technical indicators with zero data leakage.
* **Feature Engineering Matrix:** Computes rolling Moving Averages (7, 30, 90 days), Relative Strength Index (RSI-14), Volatility metrics, Daily Returns, and Sharpe Ratios.

### 2. Analytical Storage Layer
* **Relational Storage:** Persists cleaned structural entities into an indexed **SQLite3** database instance (`financial_data.db`) enforcing relational integrity constraints via composite primary keys `(ticker, date)`.

### 3. Machine Learning & Predictive Engines
* **Time-Series Forecasting:** Utilizes **Spark MLlib's Gradient Boosted Trees (GBT) Regressor** over a high-dimensional lagged feature matrix (150 input variables) optimized using iterative data caching (`.cache()`) to predict stock paths 7 days into the future.
* **Investment Classification:** Implements an ensemble **Random Forest Classifier** to map cross-sectional financial indicators into categorical buy/hold signals (`High`, `Medium`, `Low`) based on a custom risk-adjusted composite score.

### 4. Interactive Application & LLM Interface
* **Local LLM Integration (Ollama):** Integrates containerized **Llama 3.2** running isolated via **Docker** for locally deployed, context-aware Natural Language Processing (NLP) and financial intent extraction.
* **Streamlit Web Dashboard:** Orchestrates a full-stack reactive interface complete with Matplotlib financial visualization, interactive forecast simulations, model explainability modules, and an integrated real-time analytical chatbot.

---

## 📦 Tech Stack

* **Core Language:** Python
* **Distributed Computing:** PySpark (Spark SQL & MLlib)
* **Machine Learning:** Scikit-learn, Spark MLlib
* **Database & Cache:** SQLite3, Parquet Architecture
* **Web UI & App Framework:** Streamlit
* **Data Visualization:** Matplotlib, Pandas, NumPy
* **Containerization & LLM Ecosystem:** Docker, Ollama (Llama 3.2 Engine)

---

## ⚙️ Getting Started & Setup Instructions

### 1. Clone the Repository
```bash
git clone [https://github.com/Pulkit295/AI-Financial-Analysis-Platform.git](https://github.com/Pulkit295/AI-Financial-Analysis-Platform.git)
cd AI-Financial-Analysis-Platform

# Create environment
python -m venv venv

# Activate Environment (Windows)
venv\Scripts\activate

# Activate Environment (Mac/Linux)
source venv/bin/activate

pip install -r requirements.txt

# Pull and run Ollama instance
docker run -d --name ollama -p 11434:11434 -v ollama_data:/root/.ollama ollama/ollama

# Download Llama 3.2 locally inside the container
docker exec -it ollama ollama pull llama3.2

python main.py

# Launch Web Dashboard App Directly
streamlit run dashboard/dashboard_app.py

# Launch Prediction Chatbot Engine Directly
python chatbot/ai_prediction_chatbot.py


SAMPLE OUTPUT:
[Forecasting Signal - AAPL]
• Day 1 -> $190.2   • Day 3 -> $192.1   • Day 5 -> $194.0   • Day 7 -> $196.8

[Investment Classification Outputs]
• AAPL  → High Risk-Adjusted Return (Score: 7.8)
• MSFT  → High Risk-Adjusted Return (Score: 7.5)
• GOOGL → Medium Growth Potential   (Score: 6.2)
