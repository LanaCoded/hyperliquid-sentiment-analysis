#!/usr/bin/env python3
"""
Demo script showing how the refactored Hyperliquid sentiment analysis modules work together.
This demonstrates the pipeline from data ingestion to feature engineering to modeling.
"""

import pandas as pd
import numpy as np
import logging
import sys
import os

# Add src to path
sys.path.insert(0, 'src')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def demo_data_ingestion():
    """Demonstrate data ingestion capabilities."""
    print("=" * 60)
    print("DEMO: DATA INGESTION")
    print("=" * 60)

    try:
        from data.ingestion import load_hyperliquid_data, load_fear_greed_data

        # Show what functions are available
        print("Available ingestion functions:")
        print("- load_hyperliquid_data(file_path)")
        print("- load_fear_greed_data(file_path)")
        print("- download_and_load_fear_greed_from_gdrive(file_id, output_path)")
        print("- load_data_from_files(hyperliquid_path, fear_greed_path)")
        print("- load_data_with_fallback(...)")
        print()

        # Note: We won't actually load files since they don't exist in this demo
        print("Note: Actual file loading would happen here if data files existed")
        print("The ingestion module handles:")
        print("  - Loading CSV files from local disk")
        print("  - Downloading from Google Drive using gdown")
        print("  - Fallback mechanisms for missing data")
        print()

    except ImportError as e:
        print(f"Import error: {e}")

def demo_preprocessing():
    """Demonstrate data preprocessing capabilities."""
    print("=" * 60)
    print("DEMO: DATA PREPROCESSING")
    print("=" * 60)

    try:
        from data.preprocessing import (
            parse_date_column,
            merge_datasets,
            convert_to_numeric,
            preprocess_hyperliquid_data,
            preprocess_fear_greed_data,
            preprocess_merge_and_clean,
            validate_data_quality
        )

        print("Available preprocessing functions:")
        print("- parse_date_column(df, date_column, ...) -> df")
        print("- merge_datasets(hyperliquid_df, fear_greed_df, ...) -> df")
        print("- convert_to_numeric(df, columns, ...) -> df")
        print("- preprocess_hyperliquid_data(df) -> df")
        print("- preprocess_fear_greed_data(df) -> df")
        print("- preprocess_merge_and_clean(hyperliquid_path, fear_greed_path) -> df")
        print("- validate_data_quality(df) -> dict")
        print()

        # Create sample data to demonstrate
        print("Creating sample data to demonstrate preprocessing...")

        # Sample Hyperliquid data
        hyperliquid_sample = pd.DataFrame({
            'Timestamp IST': ['2023-01-01 10:30:00', '2023-01-01 14:45:00', '2023-01-02 09:15:00'],
            'Size USD': [1000, 2500, 1800],
            'Execution Price': [50.0, 75.25, 60.0],
            'Side': ['BUY', 'SELL', 'BUY'],
            'Closed PnL': [100, -50, 75]
        })

        # Sample Fear & Greed data
        fear_greed_sample = pd.DataFrame({
            'date': ['2023-01-01', '2023-01-01', '2023-01-02'],
            'value': [25, 30, 45]  # Fear to Neutral range
        })

        print("Sample Hyperliquid data:")
        print(hyperliquid_sample)
        print("\nSample Fear & Greed data:")
        print(fear_greed_sample)
        print()

        # Demonstrate preprocessing steps
        print("Applying preprocessing steps:")

        # 1. Parse dates
        hl_processed = parse_date_column(hyperliquid_sample, 'Timestamp IST', 'merge_date')
        fg_processed = parse_date_column(fear_greed_sample, 'date', 'merge_date')
        print("✓ Date parsing completed")

        # 2. Merge datasets
        merged = merge_datasets(hl_processed, fg_processed)
        print("✓ Datasets merged")

        # 3. Convert numeric columns
        numeric_cols = ['Closed PnL', 'Size USD', 'value']
        processed = convert_to_numeric(merged, numeric_cols)
        print("✓ Numeric conversion completed")

        print(f"\nFinal processed data shape: {processed.shape}")
        print("Processed columns:", list(processed.columns))
        print()

    except ImportError as e:
        print(f"Import error: {e}")

def demo_feature_engineering():
    """Demonstrate feature engineering capabilities."""
    print("=" * 60)
    print("DEMO: FEATURE ENGINEERING")
    print("=" * 60)

    try:
        from features.behavioral_features import (
            add_position_intensity,
            add_directional_feature,
            add_win_loss_decomposition,
            add_all_behavioral_features,
            validate_behavioral_features
        )

        from features.sentiment_features import (
            add_sentiment_lag_features,
            add_sentiment_velocity,
            add_sentiment_momentum_features,
            add_all_sentiment_features,
            validate_sentiment_features
        )

        print("Available behavioral feature functions:")
        print("- add_position_intensity(df, size_col, price_col, output_col)")
        print("- add_directional_feature(df, side_col, output_col)")
        print("- add_win_loss_decomposition(df, pnl_col, win_col, loss_col, profit_col)")
        print("- add_all_behavioral_features(df, size_col, price_col, side_col, pnl_col)")
        print("- validate_behavioral_features(df) -> dict")
        print()

        print("Available sentiment feature functions:")
        print("- add_sentiment_lag_features(df, sentiment_col, date_col, lags)")
        print("- add_sentiment_velocity(df, sentiment_col, date_col, periods)")
        print("- add_sentiment_momentum_features(df, sentiment_col, date_col)")
        print("- add_all_sentiment_features(df, sentiment_col, date_col)")
        print("- validate_sentiment_features(df) -> dict")
        print()

        # Create sample data to demonstrate
        print("Creating sample data to demonstrate feature engineering...")

        sample_data = pd.DataFrame({
            'Size USD': [1000, 2000, 1500, 3000, 2500],
            'Execution Price': [50, 100, 75, 25, 50],
            'Side': ['BUY', 'SELL', 'BUY', 'BUY', 'SELL'],
            'Closed PnL': [100, -50, 75, 200, -100],
            'value': [20, 40, 60, 80, 30],  # Fear -> Greed -> Fear
            'clean_date': pd.date_range('2023-01-01', periods=5, freq='D')
        })

        print("Original sample data:")
        print(sample_data)
        print()

        # Apply behavioral features
        print("Adding behavioral features...")
        behavioral_features = add_all_behavioral_features(sample_data)
        print("✓ Behavioral features added")
        print("New columns:", [col for col in behavioral_features.columns if col not in sample_data.columns])
        print()

        # Apply sentiment features
        print("Adding sentiment features...")
        sentiment_features = add_all_sentiment_features(behavioral_features)
        print("✓ Sentiment features added")
        print("New columns:", [col for col in sentiment_features.columns if col not in behavioral_features.columns])
        print()

        print("Final enriched dataset:")
        print(sentiment_features[['Size USD', 'Execution Price', 'Side', 'Closed PnL', 'value',
                                 'position_intensity', 'is_long', 'win_amount', 'loss_amount', 'is_profitable',
                                 'prev_day_sentiment', 'sentiment_velocity']].head())
        print()

        # Validate features
        print("Validating features...")
        behavioral_validation = validate_behavioral_features(sentiment_features)
        sentiment_validation = validate_sentiment_features(sentiment_features)

        print("Behavioral validation:")
        for key, value in behavioral_validation.items():
            print(f"  {key}: {value}")

        print("Sentiment validation:")
        for key, value in sentiment_validation.items():
            print(f"  {key}: {value}")
        print()

    except ImportError as e:
        print(f"Import error: {e}")

def dummy_modelling():
    """Demonstrate modeling capabilities (without actually training due to missing dependencies)."""
    print("=" * 60)
    print("DEMO: MODELING CAPABILITIES")
    print("=" * 60)

    try:
        from models.classification_model import ProfitabilityClassifier
        from models.regression_model import PnLRegressor

        print("Available model classes:")
        print("- ProfitabilityClassifier (Random Forest Classifier)")
        print("- PnLRegressor (Random Forest Regressor)")
        print()

        print("Classifier features:")
        print("- Predicts is_profitable (binary outcome)")
        print("- Uses Random Forest with max_depth=10, n_estimators=100")
        print("- Features: sentiment value, lags, velocity, size, position intensity, direction")
        print("- Provides feature importance, probabilities, and evaluation metrics")
        print()

        print("Regressor features:")
        print("- Predicts Closed PnL (continuous outcome)")
        print("- Uses Random Forest with max_depth=12, n_estimators=100")
        print("- Same feature set as classifier")
        print("- Provides error metrics (MAE, RMSE, R²) and feature importance")
        print()

        # Show what the model initialization looks like
        print("Model initialization examples:")
        print("  clf = ProfitabilityClassifier(n_estimators=100, max_depth=10)")
        print("  reg = PnLRegressor(n_estimators=100, max_depth=12)")
        print()

    except ImportError as e:
        print(f"Import error: {e}")

def main():
    """Run all demonstrations."""
    print("HYPERLIQUID SENTIMENT ANALYSIS - REFACTORED MODULES DEMO")
    print("=" * 70)
    print("This demo shows the structure and capabilities of the refactored")
    print("modules without requiring actual data files or heavy dependencies.")
    print()

    demo_data_ingestion()
    demo_preprocessing()
    demo_feature_engineering()
    dummy_modelling()

    print("=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    print("Summary of what was created:")
    print("✓ Data ingestion module (src/data/ingestion.py)")
    print("✓ Data preprocessing module (src/data/preprocessing.py)")
    print("✓ Behavioral feature engineering (src/features/behavioral_features.py)")
    print("✓ Sentiment feature engineering (src/features/sentiment_features.py)")
    print("✓ Classification model (src/models/classification_model.py)")
    print("✓ Regression model (src/models/regression_model.py)")
    print("✓ Visualization module (src/visualization/plotting.py)")
    print()
    print("The refactored structure provides:")
    print("  - Clear separation of concerns")
    print("  - Reusable, testable components")
    print("  - Proper error handling and logging")
    print("  - Type hints and comprehensive docstrings")
    print("  - Easy extensibility for new features")
    print()

if __name__ == "__main__":
    main()