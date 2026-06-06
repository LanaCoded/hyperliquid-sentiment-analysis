# Hyperliquid Trading Performance & Market Sentiment Analytics

An institutional-grade quantitative data science pipeline analyzing over 211,000 algorithmic trade executions from Hyperliquid derivatives logs mapped against continuous macro Bitcoin Fear & Greed indices. This project explores the mathematical intersection of behavioral finance, market regime shifts, and predictive machine learning architectures.

## 🚀 Architectural Blueprint & Core Features
* **Mixed-Date Harmonization:** Implements a production-ready fallback parsing layer to standardize day-first and multi-format timestamps across high-throughput datasets seamlessly.
* **Behavioral Feature Engineering:** Moves past raw fiat values to engineer token-level unit accumulation mechanics (*Position Intensity*) and directional exposure flags (*Is Long*).
* **Fat-Tailed Risk Distribution Retention:** Validates and retains 48,942 true statistical outliers (representing ~23% of the execution pool). Rather than pruning valid volatility, the pipeline explicitly preserves these points to model cryptocurrency tail risk.
* **Dual-Stage ML Predictive Engine:** Integrates a pre-execution risk gate (Random Forest Classifier) with a continuous expected yield estimator (Random Forest Regressor).

---

## 📊 Exploratory Visual Insights

### 1. Capital Deployment Intensity Profile
Instead of tracking nominal USD allocations, the pipeline calculates **Position Intensity**:
$$\text{Position Intensity} = \frac{\text{Size USD}}{\text{Execution Price}}$$
The data demonstrates a clear counter-intuitive behavioral footprint: traders aggressively scale up unit accumulation during market panic. The average position size during **Fear ($7,800+)** is more than **double** the capital scaled into periods of retail euphoria and **Extreme Greed (~$3,100)**.

### 2. Right-Skewed Return Asymmetry
A comparative analysis of profit and loss magnitudes isolates an asymmetric drift boundary. Across all categorical sentiment regimes, the inner quartile trading population sits tightly near break-even bounds, confirming that systemic platform alpha is heavily dependent on capturing right-skewed, outsized positive tail outcomes.

### 3. Systemic Directional Groupthink
An ordinary least squares (OLS) continuous regression tracking daily long ratios against the 0-100 sentiment score mathematical checks herd exposure. It measures whether shifting sentiment profiles skew directional velocity or if market participants successfully maintain delta-neutral executions during volatility expansions.

---

## 🤖 Predictive Machine Learning Layer

### 1. Discrete Trade Profitability Classification
* **Objective:** Predict if an incoming trade execution parameters will result in a profitable or flat/losing outcome (`is_profitable`).
* **Model:** Random Forest Classifier (`max_depth=10`, `n_estimators=100`)
* **Accuracy:** 78%
* **ROC-AUC Score:** 0.8518 (Strong discriminative robustness)
* **Confusion Highlights:** High defensive capability with an **86% Recall** on tracking losing/break-even setups, allowing the model to serve as a systematic execution circuit breaker.

**Feature Importance Rankings (Classification):**
1. `is_long` (27.25%)
2. `position_intensity` (17.15%)
3. `sentiment_velocity` (14.83%)
4. `value` (14.53%)
5. `prev_day_sentiment` (14.33%)
6. `Size USD` (11.91%)

### 2. Continuous Return Expectancy Regression
* **Objective:** Model the precise continuous dollar yield expectancy (`Closed PnL`) for dynamic position sizing.
* **Model:** Random Forest Regressor (`max_depth=12`, `n_estimators=100`)
* **R-squared ($R^2$):** 0.3299 (Explains ~33% of noisy cryptocurrency variance)
* **Metrics:** MAE: \$79.31 | RMSE: \$790.78
* **Strategic Interpretation:** The massive divergence between the absolute error (\$79.31) and squared error (\$790.78) mathematically confirms a heavily leptokurtic (fat-tailed) return profile dominated by outsized alpha spikes and liquidation risk.

**Feature Importance Rankings (Regression):**
1. `Size USD` (35.50%)
2. `position_intensity` (19.84%)
3. `prev_day_sentiment` (15.92%)
4. `sentiment_velocity` (12.64%)
5. `value` (12.49%)
6. `is_long` (3.62%)

---

## 🛠️ Production Environment & Requirements
* **Language:** Python 3.10+
* **Environment:** Jupyter Notebook / Linux CLI
* **Core Libraries:**
  ```text
  pandas>=2.0.0
  numpy>=1.22.0
  scipy>=1.8.0
  scikit-learn>=1.0.2
  seaborn>=0.12.0
  matplotlib>=3.5.1
  
