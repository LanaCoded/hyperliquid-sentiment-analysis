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

    # Calculate velocity (difference from previous period)
    df_sorted[output_col] = df_sorted[sentiment_col].diff(periods)
    logger.info(f"Added sentiment velocity ({periods}-period): {output_col}")

    return df_sorted


def add_sentiment_momentum_features(df: pd.DataFrame,
                                   sentiment_col: str = 'value',
                                   date_col: str = 'clean_date') -> pd.DataFrame:
    """
    Add comprehensive sentiment momentum features (lag + velocity).

    This is a convenience function that combines lag and velocity features
    commonly used together in sentiment analysis.

    Args:
        df: Input DataFrame with sentiment data
        sentiment_col: Column name containing sentiment values
        date_col: Column name for dating the sentiment observations

    Returns:
        DataFrame with sentiment lag and velocity features added
    """
    df_result = df.copy()

    # Add 1-day lag (previous day sentiment)
    df_result = add_sentiment_lag_features(
        df_result,
        sentiment_col=sentiment_col,
        date_col=date_col,
        lags=[1],
        output_prefix='prev_day_sentiment'
    )

    # Add velocity (change from previous day)
    df_result = add_sentiment_velocity(
        df_result,
        sentiment_col=sentiment_col,
        date_col=date_col,
        periods=1,
        output_col='sentiment_velocity'
    )

    logger.info("Added sentiment momentum features: prev_day_sentiment, sentiment_velocity")

    return df_result


def add_all_sentiment_features(df: pd.DataFrame,
                              sentiment_col: str = 'value',
                              date_col: str = 'clean_date') -> pd.DataFrame:
    """
    Add all sentiment-related features to the dataset.

    Args:
        df: Input DataFrame with sentiment data
        sentiment_col: Column name containing sentiment values
        date_col: Column name for dating the sentiment observations

    Returns:
        DataFrame with all sentiment features added
    """
    df_result = df.copy()

    # Add sentiment momentum features (lag + velocity)
    df_result = add_sentiment_momentum_features(
        df_result,
        sentiment_col=sentiment_col,
        date_col=date_col
    )

    logger.info("Added all sentiment features")

    return df_result


# Aggregation functions for creating daily sentiment values from intraday data
def aggregate_to_daily_sentiment(df: pd.DataFrame,
                                sentiment_col: str = 'value',
                                timestamp_col: str = 'Timestamp IST',
                                date_col: str = 'clean_date',
                                agg_method: str = 'first') -> pd.DataFrame:
    """
    Aggregate intraday sentiment data to daily values.

    Args:
        df: Input DataFrame with intraday timestamp data
        sentiment_col: Column name containing sentiment values
        timestamp_col: Column name containing timestamps
        date_col: Name for output date column
        agg_method: Aggregation method ('first', 'last', 'mean', 'median')

    Returns:
        DataFrame with daily sentiment values
    """
    df_copy = df.copy()

    # Validate required columns
    missing_cols = []
    if sentiment_col not in df_copy.columns:
        missing_cols.append(sentiment_col)
    if timestamp_col not in df_copy.columns:
        missing_cols.append(timestamp_col)

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Convert timestamp to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(df_copy[timestamp_col]):
        df_copy[timestamp_col] = pd.to_datetime(df_copy[timestamp_col])

    # Extract date
    df_copy[date_col] = df_copy[timestamp_col].dt.date

    # Aggregate sentiment by date
    if agg_method == 'first':
        daily_sentiment = df_copy.groupby(date_col)[sentiment_col].first().reset_index()
    elif agg_method == 'last':
        daily_sentiment = df_copy.groupby(date_col)[sentiment_col].last().reset_index()
    elif agg_method == 'mean':
        daily_sentiment = df_copy.groupby(date_col)[sentiment_col].mean().reset_index()
    elif agg_method == 'median':
        daily_sentiment = df_copy.groupby(date_col)[sentiment_col].median().reset_index()
    else:
        raise ValueError(f"Unsupported aggregation method: {agg_method}")

    daily_sentiment = daily_sentiment.sort_values(by=date_col).reset_index(drop=True)

    logger.info(f"Aggregated sentiment from {len(df_copy)} rows to {len(daily_sentiment)} days using {agg_method}")

    return daily_sentiment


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
        'sentiment_values_reasonable': False,
        'lag_features_present': False,
        'velocity_calculated': False
    }

    # Check if sentiment values are in reasonable range (0-100 for Fear & Greed Index)
    sentiment_cols = [col for col in df.columns if 'sentiment' in col.lower() or 'value' in col.lower()]
    if sentiment_cols:
        # Check primary sentiment column
        primary_sentiment = None
        for col in ['value', 'sentiment']:
            if col in df.columns:
                primary_sentiment = df[col]
                break
        if primary_sentiment is None and sentiment_cols:
            primary_sentiment = df[sentiment_cols[0]]

        if primary_sentiment is not None:
            # Fear & Greed Index should be between 0 and 100
            min_val, max_val = primary_sentiment.min(), primary_sentiment.max()
            validation_results['sentiment_values_reasonable'] = (
                (pd.notnull(primary_sentiment)).all() and
                (min_val >= 0) and (max_val <= 100)
            )

    # Check if lag features exist
    lag_cols = [col for col in df.columns if 'prev_day' in col.lower() and 'sentiment' in col.lower()]
    validation_results['lag_features_present'] = len(lag_cols) > 0

    # Check if velocity feature exists and seems reasonable
    if 'sentiment_velocity' in df.columns:
        velocity = df['sentiment_velocity']
        # Velocity should typically be in a reasonable range (-100 to 100 for daily changes)
        # Allow some extreme values for market shocks
        vel_reasonable = ((velocity >= -200) & (velocity <= 200)).all()
        validation_results['velocity_calculated'] = (
            (pd.notnull(velocity)).all() and
            vel_reasonable
        )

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