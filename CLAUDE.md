# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Hyperliquid Trading Performance & Market Sentiment Analytics - An institutional-grade quantitative data science pipeline analyzing over 211,000 algorithmic trade executions from Hyperliquid derivatives logs mapped against continuous macro Bitcoin Fear & Greed indices.

## Project Structure (Target)

This repository currently contains a single Jupyter notebook (`my_task.ipynb`) that needs to be refactored into a professional Python package structure. The target structure should be:

```
hyperliquid-sentiment-analysis/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── ingestion.py
│   │   └── preprocessing.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── behavioral_features.py
│   │   └── sentiment_features.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classification_model.py
│   │   └── regression_model.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── date_utils.py
│   │   └── validation.py
│   └── visualization/
│       ├── __init__.py
│       └── plotting.py
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_features.py
│   └── test_models.py
├── notebooks/
│   └── exploratory_analysis.ipynb
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── config/
├── requirements.txt
├── setup.py
├── README.md
└── CLAUDE.md
```

## Development Commands

### Environment Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Analysis
Currently, the analysis runs in the Jupyter notebook:
```bash
jupyter notebook my_task.ipynb
```

### Testing (to be implemented)
```bash
# Run all tests
pytest tests/

# Run specific test module
pytest tests/test_features.py
```

### Code Quality (to be implemented)
```bash
# Run linting
flake8 src/

# Run type checking
mypy src/

# Format code
black src/
```

## Key Architectural Components

### 1. Data Ingestion Layer
- Handles downloading and initial loading of Hyperliquid trade data and sentiment data
- Implements fallback parsing for mixed date formats (day-first vs month-first)
- Uses Google Drive API or direct download for data acquisition

### 2. Feature Engineering Module
- **Position Intensity**: `Size USD / Execution Price` - measures unit accumulation behavior
- **Directional Flags**: `is_long` binary indicator for trade direction
- **Sentiment Features**: 
  - Raw sentiment value (Fear & Greed Index 0-100)
  - Sentiment velocity (rate of change)
  - Previous day sentiment for momentum features

### 3. Model Architecture
Dual-stage predictive engine:
- **Classification Gate**: Random Forest Classifier (`max_depth=10`, `n_estimators=100`)
  - Predicts profitable vs unprofitable trades
  - 78% accuracy, 86% recall on losing/break-even cases
  - Top features: `is_long`, `position_intensity`, `sentiment_velocity`
  
- **Regression Estimator**: Random Forest Regressor (`max_depth=12`, `n_estimators=100`)
  - Predicts continuous P&L expectancy
  - R² = 0.3299, MAE = $79.31
  - Top features: `Size USD`, `position_intensity`, `prev_day_sentiment`

### 4. Key Behavioral Insights
- Traders increase position sizing during Fear (avg $7,800+) vs Extreme Greed (avg $3,100)
- Returns show right-skewed distribution with outsized gains driving profitability
- OLS regression shows herd behavior in directional positioning vs sentiment

## Important Files

### Current State
- `my_task.ipynb`: Main analysis notebook containing all code
- `requirements.txt`: Python dependencies
- `README.md`: Comprehensive project documentation

### To Be Created During Refactoring
- `src/data/ingestion.py`: Data loading and Google Drive integration
- `src/features/behavioral_features.py`: Position intensity and directional features
- `src/features/sentiment_features.py`: Sentiment-based feature engineering
- `src/models/classification_model.py`: Random Forest classifier for profitability
- `src/models/regression_model.py`: Random Forest regressor for P&L prediction
- `notebooks/exploratory_analysis.ipynb`: Extracted EDA from original notebook

## Data Pipeline Flow

1. **Data Ingestion**: Load Hyperliquid trades + Fear & Greed Index
2. **Preprocessing**: Date harmonization, outlier preservation (fat-tailed retention)
3. **Feature Engineering**: 
   - Position Intensity = Size USD / Execution Price
   - Is Long flag creation
   - Sentiment velocity and lag features
4. **Model Training**:
   - Classification: Predict is_profitable (binary)
   - Regression: Predict Closed PnL (continuous)
5. **Evaluation**: Model metrics, feature importance, behavioral insights

## Development Guidelines

### Code Style
- Follow PEP 8 standards
- Use descriptive variable names (algorithmic terms like "position_intensity" are encouraged)
- Include docstrings for all public functions
- Type hints recommended for function signatures

### Data Handling
- Preserve fat-tailed distributions (do not remove outliers)
- Handle mixed date formats robustly
- Validate data integrity at each pipeline stage

### Model Development
- Maintain reproducible random states
- Document hyperparameter choices
- Preserve feature interpretability for behavioral insights

### Testing Principles
- Test data transformations with known inputs/outputs
- Validate feature engineering calculations
- Test model interfaces (fit/predict signatures)
- Avoid testing exact model weights (focus on interface contracts)

## Current Limitations & Future Work

### Known Limitations (from README)
- Single notebook format makes collaboration and testing difficult
- No formal testing or validation framework
- No clear separation of concerns between data, features, and models

### Target Improvements
1. Modularize code into reusable components
2. Add unit and integration tests
3. Implement configuration management
4. Add experiment tracking
5. Create production-ready prediction API
6. Add Docker containerization for reproducibility

## Getting Started

To begin working with this codebase:

1. Examine `my_task.ipynb` to understand the current implementation
2. Begin refactoring by extracting logical sections into modules in `src/`
3. Start with data ingestion and preprocessing modules
4. Progress to feature engineering, then model components
5. Extract visualization code into reusable plotting functions
6. Migrate exploratory analysis to `notebooks/` directory
7. Implement tests as you refactor each component

The goal is to transform this research notebook into a maintainable, testable, and extensible quantitative finance package while preserving all analytical insights and behavioral findings.