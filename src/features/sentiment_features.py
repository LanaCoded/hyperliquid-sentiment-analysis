"""
Sentiment feature engineering module for Hyperliquid sentiment analysis.
Creates features related to market sentiment and momentum.
"""

import pandas as pd
import numpy as np
import logging
from typing import Union

# Set up logging
logger = logging.getLogger(__name__)


def add_sentiment_lag_features(df: pd.DataFrame,
                              sentiment_col: str = 'value',
                              date_col: str = 'clean_date',
                              lags: list = [1],
                              output_prefix: str = 'prev_day_sentiment') -> pd.DataFrame:
    """
    Create lagged sentiment features to capture momentum and persistence.

    Args:
        df: Input DataFrame with sentiment data
        sentiment_col: Column name containing sentiment values
        date_col: Column name for dating the sentiment observations
        lags: List of lag periods to create (e.g., [1, 2, 3] for 1-day, 2-day, 3-day lags)
        output_prefix: Prefix for output column names

    Returns:
        DataFrame with lagged sentiment columns added
    """
    df_copy = df.copy()

    # Validate required columns exist
    missing_cols = []
    if sentiment_col not in df_copy.columns:
        missing_cols.append(sentiment_col)
    if date_col not in df_copy.columns:
        missing_cols.append(date_col)

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Ensure data is sorted chronologically for proper lagging
    df_sorted = df_copy.sort_values(by=date_col).reset_index(drop=True)

    # Create lagged features
    for lag in lags:
        lag_col_name = f"{output_prefix}_{lag}d" if lag > 1 else output_prefix
        df_sorted[lag_col_name] = df_sorted[sentiment_col].shift(lag)
        logger.info(f"Added {lag}-day lagged sentiment feature: {lag_col_name}")

    return df_sorted


def add_sentiment_velocity(df: pd.DataFrame,
                          sentiment_col: str = 'value',
                          date_col: str = 'clean_date',
                          periods: int = 1,
                          output_col: str = 'sentiment_velocity') -> pd.DataFrame:
    """
    Calculate sentiment velocity (rate of change) to capture momentum shifts.

    Velocity = current_sentiment - previous_sentiment
    Measures how quickly sentiment is changing.

    Args:
        df: Input DataFrame with sentiment data
        sentiment_col: Column name containing sentiment values
        date_col: Column name for dating the sentiment observations
        periods: Number of periods to look back for velocity calculation
        output_col: Name for output velocity column

    Returns:
        DataFrame with sentiment_velocity column added
    """
    df_copy = df.copy()

    # Validate required columns exist
    missing_cols = []
    if sentiment_col not in df_copy.columns:
        missing_cols.append(sentiment_col)
    if date_col not in df_copy.columns:
        missing_cols.append(date_col)

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    # Ensure data is sorted chronologically
    df_sorted = df_copy.sort_values(by=date_col).reset_index(drop=True)

    # Calculate velocity (change over specified periods)
    df_sorted[output_col] = df_sorted[sentiment_col].diff(periods)
    logger.info(f"Added sentiment velocity ({periods}-period): {output_col}")

    return df_sorted


def add_all_sentiment_features(df: pd.DataFrame,
                              sentiment_col: str = 'value',
                              date_col: str = 'clean_date',
                              lags: list = [1],
                              velocity_periods: int = 1) -> pd.DataFrame:
    """
    Add all sentiment features to the dataset.

    Args:
        df: Input DataFrame with sentiment data
        sentiment_col: Column name containing sentiment values
        date_col: Column name for dating the sentiment observations
        lags: List of lag periods to create
        velocity_periods: Number of periods to use for velocity calculation

    Returns:
        DataFrame with all sentiment features added
    """
    df_result = df.copy()

    # Add lagged sentiment features
    df_result = add_sentiment_lag_features(df_result, sentiment_col, date_col, lags)

    # Add sentiment velocity
    df_result = add_sentiment_velocity(df_result, sentiment_col, date_col, velocity_periods)

    logger.info("Added all sentiment features: lagged sentiment and sentiment velocity")

    return df_result


def aggregate_to_daily_sentiment(df: pd.DataFrame,
                                sentiment_col: str = 'value',
                                date_col: str = 'timestamp',
                                agg_method: str = 'first') -> pd.DataFrame:
    """
    Aggregate intraday sentiment data to daily frequency.

    Args:
        df: Input DataFrame with timestamped sentiment data
        sentiment_col: Column name containing sentiment values
        date_col: Column name containing timestamp information
        agg_method: Aggregation method ('first', 'last', 'mean', 'median')

    Returns:
        DataFrame with daily aggregated sentiment data
    """
    df_copy = df.copy()

    # Validate required columns exist
    missing_cols = []
    if sentiment_col not in df_copy.columns:
        missing_cols.append(sentiment_col)
    if date_col not in df_copy.columns:
        missing_cols.append(date_col)

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Convert date column to datetime if it isn't already
    if not pd.api.types.is_datetime64_any_dtype(df_copy[date_col]):
        df_copy[date_col] = pd.to_datetime(df_copy[date_col])

    # Extract date for grouping
    df_copy['date_only'] = df_copy[date_col].dt.date

    # Aggregate sentiment data by date
    if agg_method == 'first':
        daily_agg = df_copy.groupby('date_only')[sentiment_col].first().reset_index()
    elif agg_method == 'last':
        daily_agg = df_copy.groupby('date_only')[sentiment_col].last().reset_index()
    elif agg_method == 'mean':
        daily_agg = df_copy.groupby('date_only')[sentiment_col].mean().reset_index()
    elif agg_method == 'median':
        daily_agg = df_copy.groupby('date_only')[sentiment_col].median().reset_index()
    else:
        raise ValueError(f"Unsupported aggregation method: {agg_method}")

    # Rename columns for clarity
    daily_agg = daily_agg.rename(columns={'date_only': 'clean_date', sentiment_col: 'value'})

    logger.info(f"Aggregated sentiment data to daily frequency using {agg_method} method")

    return daily_agg


# Validation functions
def validate_sentiment_features(df: pd.DataFrame) -> dict:
    """
    Validate that sentiment features were computed correctly.

    Args:
        df: DataFrame with sentiment features

    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'lagged_sentiment_valid': False,
        'velocity_calculated': False,
        'sentiment_values_valid': False
    }

    # Check for lagged sentiment columns (at least one lag feature)
    lag_cols = [col for col in df.columns if 'prev_day_sentiment' in col]
    if lag_cols:
        # Check that lagged values are reasonable (0-100 for Fear & Greed index)
        lag_valid = True
        for col in lag_cols:
            col_data = df[col].dropna()  # NaN values are expected for early periods
            if len(col_data) > 0:
                # For Fear & Greed index, valid range is 0-100
                if not ((col_data >= 0) & (col_data <= 100)).all():
                    # Allow some flexibility for other sentiment indices
                    if not ((col_data >= -50) & (col_data <= 150)).all():
                        lag_valid = False
                        break
        validation_results['lagged_sentiment_valid'] = lag_valid

    # Check sentiment velocity
    if 'sentiment_velocity' in df.columns:
        velocity = df['sentiment_velocity'].dropna()  # NaN values expected for first row
        if len(velocity) > 0:
            # Velocity should be reasonable (typically -100 to +100 for daily changes in 0-100 index)
            vel_reasonable = ((velocity >= -100) & (velocity <= 100)).all()
            validation_results['velocity_calculated'] = (
                (pd.notnull(velocity)).all() and
                vel_reasonable
            )

    # Check sentiment values are in reasonable range
    if 'value' in df.columns:
        sentiment_vals = df['value'].dropna()
        if len(sentiment_vals) > 0:
            # For Fear & Greed index: 0-100
            sent_reasonable = ((sentiment_vals >= 0) & (sentiment_vals <= 100)).all()
            validation_results['sentiment_values_valid'] = sent_reasonable

    return validation_results


# Example usage
if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)

    # Example with synthetic sentiment data
    sample_data = pd.DataFrame({
        'value': [20, 35, 50, 65, 80, 75, 60, 45, 30, 25],
        'Timestamp IST': [
            '2023-01-01 10:00:00', '2023-01-01 14:00:00',
            '2023-01-02 09:00:00', '2023-01-02 16:00:00',
            '2023-01-03 11:00:00', '2023-01-03 15:00:00',
            '2023-01-04 08:00:00', '2023-01-04 13:00:00',
            '2023-01-05 12:00:00', '2023-01-05 17:00:00'
        ]
    })

    print("Original sentiment data:")
    print(sample_data.head())
    print()

    # Add sentiment features
    enriched_data = add_all_sentiment_features(sample_data)

    print("Enhanced data with sentiment features:")
    print(enriched_data[['value', 'prev_day_sentiment', 'sentiment_velocity']].head(10))
    print()

    # Aggregate to daily if needed
    daily_data = aggregate_to_daily_sentiment(sample_data)
    print("Daily aggregated sentiment:")
    print(daily_data)

    # Validate
    validation = validate_sentiment_features(enriched_data)
    print("\nValidation results:")
    for key, value in validation.items():
        print(f"  {key}: {value}")