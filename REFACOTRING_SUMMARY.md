# Hyperliquid Sentiment Analysis - Refactored Codebase

## Overview

This repository has been refactored from a monolithic Jupyter notebook (`my_task.ipynb`) into a well-structured, maintainable Python package. The refactoring separates concerns into distinct modules following software engineering best practices.

## Directory Structure

```
hyperliquid-sentiment-analysis/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ingestion.py          # Data loading and Google Drive integration
│   │   └── preprocessing.py      # Date parsing, merging, cleaning
│   ├── features/
│   │   ├── __init__.py
│   │   ├── behavioral_features.py # Position intensity, directional features
│   │   └── sentiment_features.py   # Sentiment lags, velocity, momentum
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classification_model.py # Random Forest for profitability prediction
│   │   └── regression_model.py     # Random Forest for P&L prediction
│   ├── utils/
│   │   └── __init__.py
│   └── visualization/
│       ├── __init__.py
│       └── plotting.py           # Reusable visualization functions
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_features.py
│   └── test_models.py
├── notebooks/
│   └── exploratory_analysis.ipynb # Extracted from original notebook
├── data/
│   ├── raw/                      # Raw data files
│   └── processed/                # Processed data files
├── models/                       # Saved model files
├── requirements.txt              # Python dependencies
├── README.md                    # Original README
├── CLAUDE.md                    # This file - Claude Code guidance
└── demo.py                      # Demonstration of module usage
```

## Module Descriptions

### Data Layer (`src/data/`)

**`ingestion.py`**:
- Loads data from local CSV files
- Downloads Fear & Greed Index data from Google Drive
- Provides fallback mechanisms for missing data
- Handles basic data loading operations

**`preprocessing.py`**:
- Parses dates with flexible format handling (day-first vs month-first)
- Merges Hyperliquid trade data with Fear & Greed Index data
- Converts data types to numeric with error handling
- Provides data validation and quality checking
- Implements complete preprocessing pipeline

### Feature Engineering (`src/features/`)

**`behavioral_features.py`**:
- **Position Intensity**: `Size USD / Execution Price` - measures token-level accumulation
- **Directional Feature**: `is_long` (1 for BUY/Long, 0 for SELL/Short)
- **P&L Decomposition**: Separates wins and losses for asymmetric analysis
- Combines all behavioral features into a single interface

**`sentiment_features.py`**:
- **Sentiment Lags**: Historical sentiment values (t-1, t-2, etc.)
- **Sentiment Velocity**: Rate of change in sentiment over time
- **Sentiment Momentum**: Combined lag and velocity features
- Handles data aggregation from intraday to daily frequency
- Provides validation for sentiment feature integrity

### Modeling (`src/models/`)

**`classification_model.py`**:
- `ProfitabilityClassifier`: Random Forest Classifier (`n_estimators=100, max_depth=10`)
- Predicts binary outcome: `is_profitable` (1 if P&L > 0, else 0)
- Features: sentiment value, lags, velocity, size, position intensity, direction
- Provides feature importance, probability estimates, and evaluation metrics
- Includes cross-validation and model persistence capabilities

**`regression_model.py`**:
- `PnLRegressor`: Random Forest Regressor (`n_estimators=100, max_depth=12`)
- Predicts continuous outcome: `Closed PnL` (dollar profit/loss)
- Uses same feature set as classifier
- Provides error metrics (MAE, RMSE, R²) and feature importance
- Includes cross-validation and model persistence capabilities

### Visualization (`src/visualization/`)

**`plotting.py`**:
- Reusable plotting functions matching the original notebook charts:
  - Position intensity distribution by market regime
  - Risk-reward matrix showing win/loss breakdowns
  - Systemic groupthink regression (sentiment vs long ratio)
  - Feature importance visualization
  - Prediction vs actual plots for regression models
  - Learning curves and correlation heatmaps
- Consistent styling and formatting
- Easy-to-use interface for standard plots

## Key Improvements Over Original Notebook

1. **Modularity**: Each concern is separated into focused modules
2. **Reusability**: Functions can be imported and used independently
3. **Testability**: Each module can be unit tested in isolation
4. **Maintainability**: Changes to one component don't affect others
5. **Extensibility**: New features or models can be added easily
6. **Production Ready**: Proper error handling, logging, and type hints
7. **Documentation**: Comprehensive docstrings for all functions

## Usage Examples

### Basic Data Pipeline
```python
from src.data.ingestion import load_data_with_fallback
from src.data.preprocessing import preprocess_merge_and_clean
from src.features.behavioral_features import add_all_behavioral_features
from src.features.sentiment_features import add_all_sentiment_features
from src.models.classification_model import ProfitabilityClassifier

# Load and preprocess data
df = preprocess_merge_and_clean(
    "data/raw/historical_data.csv",
    "data/raw/fear_greed_index.csv"
)

# Add features
df = add_all_behavioral_features(df)
df = add_all_sentiment_features(df)

# Train model
X, y = classifier.prepare_features(df)
metrics = classifier.fit(X, y, validation_split=0.2)

# Make predictions
predictions = classifier.predict(X)
probabilities = classifier.predict_proba(X)
```

### Individual Component Usage
```python
# Just get behavioral features
from src.features.behavioral_features import add_position_intensity, add_directional_feature

df = add_position_intensity(raw_df)
df = add_directional_feature(df)

# Just get sentiment features  
from src.features.sentiment_features import add_sentiment_lag_features

df = add_sentiment_lag_features(df, lags=[1, 2, 3])

# Just visualize results
from src.visualization.plotting import create_notebook_chart_1, create_notebook_chart_2

fig1 = create_notebook_chart_1(processed_df)
fig2 = create_notebook_chart_2(processed_df)
```

## Dependencies

See `requirements.txt` for the complete list of Python packages required:
- pandas>=2.0.0
- numpy>=1.22.0
- scipy>=1.8.0
- scikit-learn>=1.0.2
- seaborn>=0.12.0
- matplotlib>=3.5.1
- gdown>=4.5.0

## Development Guidelines

### Adding New Features
1. Determine if feature is behavioral or sentiment-related
2. Add function to appropriate file in `src/features/`
3. Update `__init__.py` to expose new function
4. Add unit tests in `tests/features/`
5. Update documentation

### Adding New Models
1. Create new class in `src/models/`
2. Follow existing patterns for interface consistency
3. Add unit tests in `tests/models/`
4. Update documentation

### Running Tests
```bash
# Run all tests
python -m pytest tests/

# Run specific test suite
python -m pytest tests/features/
```

## Design Decisions

### Feature Engineering Choices
- **Position Intensity**: Calculated as `Size USD / Execution Price` to measure token accumulation rather than raw USD value
- **Directional Encoding**: Binary encoding (BUY=1, SELL=0) for simplicity and interpretability
- **Sentiment Features**: Lagged values and velocity capture momentum effects important in behavioral finance
- **P&L Decomposition**: Separating wins/losses enables analysis of asymmetric risk preferences

### Model Selection
- **Random Forest Chosen** for both tasks because:
  - Handles non-linear relationships well
  - Provides feature interpretability
  - Robust to outliers and noisy financial data
  - Requires minimal hyperparameter tuning
  - Handles mixed data types naturally
- **Consistent Parameters**: Similar hyperparameters used for both models to maintain comparability

### Data Handling Philosophy
- **Preserve Fat Tails**: Following the original notebook’s philosophy, we do NOT filter out extreme outliers as they represent meaningful market events
- **Flexible Date Parsing**: Using `format='mixed', dayfirst=True` to handle various date formats robustly
- **Safe Division**: Protecting against division by zero in position intensity calculation
- **Missing Data Strategy**: Simple fill-with-zero approach for most features, with alternatives available

## Migration Path from Original Notebook

The original `my_task.ipynb` contained these sequential sections:
1. Data Acquisition → `src/data/ingestion.py`
2. Basic Exploration → Moved to `notebooks/exploratory_analysis.ipynb`
3. Date Merging & Preprocessing → `src/data/preprocessing.py`
4. Feature Engineering → Split into `src/features/` modules
5. Visualization → `src/visualization/plotting.py`
6. Modeling → Split into `src/models/` modules

All original functionality has been preserved while improving code quality and maintainability.

## Future Enhancements

1. **Configuration Management**: Add YAML/JSON config files for hyperparameters
2. **Experiment Tracking**: Integrate with MLflow or Weights & Biases
3. **Pipeline Orchestration**: Add Apache Airflow or Prefect support
4. **API Wrapper**: Create REST API for model serving
5. **Docker Support**: Containerize for easy deployment
6. **Advanced Models**: Add XGBoost, LightGBM, or neural network alternatives
7. **Feature Store**: Implement feature versioning and storage

## Conclusion

This refactored codebase transforms the original research notebook into a production-ready Python package that maintains all original analytical insights while improving code quality, reusability, and maintainability. The modular structure allows data scientists and engineers to work on different components independently, making collaborative development and long-term maintenance significantly easier.