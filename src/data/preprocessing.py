"""
Data preprocessing module for Hyperliquid sentiment analysis using Polars.
Handles loading, date parsing, merging, cleaning, and feature engineering.
"""

import polars as pl
import pandas as pd
import numpy as np
import logging
import os
from typing import Optional, Tuple, Union
import gdown
from datetime import datetime

# Set up logging
logger = logging.getLogger(__name__)


def load_hyperliquid_data_polars(file_path: str) -> pl.DataFrame:
    """
    Load Hyperliquid trade data from CSV file using Polars.

    Args:
        file_path: Path to the Hyperliquid CSV file

    Returns:
        Polars DataFrame containing the Hyperliquid trade data

    Raises:
        FileNotFoundError: If the Hyperliquid trade data

    Raises:
        FileNotFoundError: If the file doesn't exist
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Hyperliquid data file not found: {file_path}")

    try:
        df = pl.read_csv(file_path)
        logger.info(f"Loaded Hyperliquid data from {file_path}: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error loading Hyperliquid data from {file_path}: {e}")
        raise


def load_fear_greed_data_polars(file_path: str) -> pl.DataFrame:
    """
    Load Fear & Greed Index data from CSV file using Polars.

    Args:
        file_path: Path to the Fear & Greed Index CSV file

    Returns:
        Polars DataFrame containing the Fear & Greed Index data

    Raises:
        FileNotFoundError: If the file doesn't exist
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Fear & Greed data file not found: {file_path}")

    try:
        df = pl.read_csv(file_path)
        logger.info(f"Loaded Fear & Greed data from {file_path}: {df.shape}")
        return df
    except Exception as e:
        logger.error(f"Error loading Fear & Greed data from {file_path}: {e}")
        raise


def download_and_load_fear_greed_from_gdrive_polars(
    file_id: str,
    output_path: Optional[str] = None,
    use_gdown: bool = True
) -> pl.DataFrame:
    """
    Download Fear & Greed Index data from Google Drive and load it using Polars.

    Args:
        file_id: Google Drive file ID
        output_path: Local path to save the downloaded file (if None, uses default)
        use_gdown: Whether to use gdown library (True) or direct download (False)

    Returns:
        Polars DataFrame containing the Fear & Greed Index data

    Raises:
        Exception: If download or loading fails
    """
    if output_path is None:
        output_path = "fear_greed_index.csv"

    try:
        if use_gdown:
            # Import gdown only when needed to avoid hard dependency
            import gdown
            url = f'https://drive.google.com/uc?id={file_id}'
            gdown.download(url, output_path, quiet=False)
            logger.info(f"Downloaded Fear & Greed data from Google Drive to {output_path}")
        else:
            # Direct download approach
            direct_download_url = f'https://drive.google.com/uc?export=download&id={file_id}'
            df = pl.read_csv(direct_download_url)
            df.write_csv(output_path)
            logger.info(f"Downloaded Fear & Greed data from Google Drive to {output_path}")

        # Load the downloaded data
        df = pl.read_csv(output_path)
        logger.info(f"Loaded Fear & Greed data: {df.shape}")
        return df

    except Exception as e:
        logger.error(f"Error downloading/loading Fear & Greed data: {e}")
        raise


def load_data_with_fallback_polars(
    hyperliquid_path: str = "historical_data.csv",
    fear_greed_file_id: str = "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf",
    fear_greed_local_path: str = "fear_greed_index.csv"
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Load data with fallback mechanism: try local files first, then download if needed.

    Args:
        hyperliquid_path: Path to Hyperliquid CSV file
        fear_greed_file_id: Google Drive file ID for Fear & Greed data
        fear_greed_local_path: Local path for Fear & Greed data

    Returns:
        Tuple of (hyperliquid_df, fear_greed_df) as Polars DataFrames
    """
    # Load Hyperliquid data (assumed to be local)
    hyperliquid_df = load_hyperliquid_data_polars(hyperliquid_path)

    # Try to load Fear & Greed data locally first
    if os.path.exists(fear_greed_local_path):
        fear_greed_df = load_fear_greed_data_polars(fear_greed_local_path)
        logger.info("Using existing Fear & Greed data file")
    else:
        # Download if not available locally
        fear_greed_df = download_and_load_fear_greed_from_gdrive_polars(
            fear_greed_file_id,
            fear_greed_local_path
        )
        logger.info("Downloaded and loaded Fear & Greed data")

    return hyperliquid_df, fear_greed_df


def parse_date_column_polars(
    df: pl.DataFrame,
    date_column: str,
    output_column: Optional[str] = None,
    date_format: str = "%Y-%m-%d"
) -> pl.DataFrame:
    """
    Parse a date column with explicit format handling.

    Args:
        df: Input Polars DataFrame
        date_column: Name of the column containing date strings
        output_column: Name for the output date column (defaults to date_column)
        date_format: Date format string for parsing (default: YYYY-MM-DD)

    Returns:
        DataFrame with parsed date column
    """
    if output_column is None:
        output_column = date_column

    df_copy = df.clone()

    try:
        # Parse the date column using the specified format
        df_copy = df_copy.with_columns(
            pl.col(date_column)
            .str.strptime(pl.Date, format, strict=False)
            .alias(output_column)
        )
        logger.info(f"Successfully parsed date column '{date_column}' -> '{output_column}'")
    except Exception as e:
        logger.error(f"Error parsing date column '{date_column}': {e}")
        raise

    return df_copy


def merge_datasets_polars(
    hyperliquid_df: pl.DataFrame,
    fear_greed_df: pl.DataFrame,
    hyperliquid_date_col: str = "merge_date",
    fear_greed_date_col: str = "merge_date",
    how: str = "inner"
) -> pl.DataFrame:
    """
    Merge Hyperliquid trade data with Fear & Greed Index data.

    Args:
        hyperliquid_df: DataFrame containing Hyperliquid trade data
        fear_greed_df: DataFrame containing Fear & Greed Index data
        hyperliquid_date_col: Date column name in hyperliquid_df for merging
        fear_greed_date_col: Date column name in fear_greed_df for merging
        how: Type of join to perform ('inner', 'left', 'right', 'outer')

    Returns:
        Merged Polars DataFrame
    """
    # Validate that required columns exist
    if hyperliquid_date_col not in hyperliquid_df.columns:
        raise ValueError(f"Hyperliquid dataframe missing column: {hyperliquid_date_col}")
    if fear_greed_date_col not in fear_greed_df.columns:
        raise ValueError(f"Fear & Greed dataframe missing column: {fear_greed_date_col}")

    try:
        if hyperliquid_date_col == fear_greed_date_col:
            merged_df = hyperliquid_df.join(
                fear_greed_df,
                on=hyperliquid_date_col,
                how=how
            )
        else:
            merged_df = hyperliquid_df.join(
                fear_greed_df,
                left_on=hyperliquid_date_col,
                right_on=fear_greed_date_col,
                how=how
            )
        logger.info(f"Successfully merged datasets. Shape: {merged_df.shape}")
        return merged_df
    except Exception as e:
        logger.error(f"Error merging datasets: {e}")
        raise


def add_behavioral_features_polars(df: pl.DataFrame) -> pl.DataFrame:
    """
    Add behavioral features to the dataset using Polars expressions.

    Features added:
    - position_intensity: Size USD / Execution Price
    - is_long: 1 if Side is 'BUY', 0 otherwise
    - win_amount: positive P&L values (negative values become 0)
    - loss_amount: absolute value of negative P&L values (positive values become 0)
    - is_profitable: 1 if P&L > 0, 0 otherwise

    Args:
        df: Input Polars DataFrame with required columns

    Returns:
        DataFrame with behavioral features added
    """
    df_copy = df.clone()

    # Required columns for behavioral features
    required_cols = ["Size USD", "Execution Price", "Side", "Closed PnL"]
    missing_cols = [col for col in required_cols if col not in df_copy.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for behavioral features: {missing_cols}")

    # Add features using Polars expressions
    df_copy = df_copy.with_columns([
        # Position Intensity: Size USD / Execution Price
        # Handle division by zero by setting to 0 when price is 0 or null
        (pl.col("Size USD") / pl.col("Execution Price")
         .replace(0, None)  # Replace 0 with null to avoid division by zero
         .fill_between(None, 0)  # Fill nulls with 0 after division? Actually, we want to set to 0 when price is 0
        ).alias("position_intensity"),

        # Directional feature: 1 for BUY/Long, 0 for SELL/Short
        (pl.col("Side") == "BUY").cast(pl.Int8).alias("is_long"),

        # Win/Loss decomposition
        pl.when(pl.col("Closed PnL") > 0)
        .then(pl.col("Closed PnL"))
        .otherwise(0)
        .alias("win_amount"),

        pl.when(pl.col("Closed PnL") < 0)
        .then(-pl.col("Closed PnL"))  # Absolute value of loss
        .otherwise(0)
        .alias("loss_amount"),

        # Profitability flag
        (pl.col("Closed PnL") > 0).cast(pl.Int8).alias("is_profitable")
    ])

    logger.info("Added behavioral features: position_intensity, is_long, win_amount, loss_amount, is_profitable")
    return df_copy


def add_sentiment_features_polars(df: pl.DataFrame) -> pl.DataFrame:
    """
    Add sentiment features (lagged sentiment and velocity) to the dataset.

    This function assumes the data has been merged and sorted by date.
    It computes daily sentiment values and then derives lagged features.

    Args:
        df: Input Polars DataFrame with merged data, must contain 'date' and 'value' columns

    Returns:
        DataFrame with sentiment features added: prev_day_sentiment, sentiment_velocity
    """
    df_copy = df.clone()

    # Required columns for sentiment features
    required_cols = ["date", "value"]
    missing_cols = [col for col in required_cols if col not in df_copy.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for sentiment features: {missing_cols}")

    # Ensure data is sorted by date for correct lag calculation
    df_copy = df_copy.sort("date")

    # Step 1: Create a daily sentiment DataFrame (one row per unique date)
    daily_sentiment = (
        df_copy
        .group_by("date")
        .agg([
            pl.col("value").first().alias("value_daily")  # Take first value (all are same per day)
        ])
        .sort("date")
    )

    # Step 2: Compute lagged sentiment and velocity on the daily data
    daily_sentiment = daily_sentiment.with_columns([
        pl.col("value_daily").shift(1).alias("prev_day_sentiment"),
        (pl.col("value_daily") - pl.col("value_daily").shift(1)).alias("sentiment_velocity")
    ])

    # Step 3: Join the daily sentiment features back to the original data
    df_copy = df_copy.join(
        daily_sentiment.select(["date", "prev_day_sentiment", "sentiment_velocity"]),
        on="date",
        how="left"
    )

    logger.info("Added sentiment features: prev_day_sentiment, sentiment_velocity")
    return df_copy


def preprocess_merge_and_clean_polars(
    hyperliquid_path: str = "historical_data.csv",
    fear_greed_file_id: str = "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf",
    fear_greed_local_path: str = "fear_greed_index.csv"
) -> pl.DataFrame:
    """
    Complete preprocessing pipeline: load, preprocess, merge, clean, and engineer features.

    Args:
        hyperliquid_path: Path to Hyperliquid CSV file
        fear_greed_file_id: Google Drive file ID for Fear & Greed data
        fear_greed_local_path: Local path for Fear & Greed data

    Returns:
        Fully processed and merged Polars DataFrame with all features engineered
    """
    # Load raw data
    hyperliquid_raw, fear_greed_raw = load_data_with_fallback_polars(
        hyperliquid_path,
        fear_greed_file_id,
        fear_greed_local_path
    )

    logger.info(f"Loaded Hyperliquid data: {hyperliquid_raw.shape}")
    logger.info(f"Loaded Fear & Greed data: {fear_greed_raw.shape}")

    # Preprocess individual datasets: parse dates
    hyperliquid_processed = parse_date_column_polars(
        hyperliquid_raw,
        "Timestamp IST",
        "merge_date",
        date_format="%Y-%m-%d %H:%M:%S"  # Assuming ISO format with time
    )

    fear_greed_processed = parse_date_column_polars(
        fear_greed_raw,
        "date",
        "merge_date",
        date_format="%Y-%m-%d"  # Date only
    )

    # Merge datasets
    merged_df = merge_datasets_polars(
        hyperliquid_processed,
        fear_greed_processed
    )

    # Convert numeric columns to proper types (Polars handles this during read_csv usually, but ensure)
    numeric_columns = ["Closed PnL", "Size USD", "value"]
    for col in numeric_columns:
        if col in merged_df.columns:
            # Cast to Float64, handling non-numeric values by setting to null
            merged_df = merged_df.with_columns(
                pl.col(col)
                .cast(pl.Float64, strict=False)
                .alias(col)
            )

    # Add behavioral features
    featured_df = add_behavioral_features_polars(merged_df)

    # Add sentiment features
    final_df = add_sentiment_features_polars(featured_df)

    logger.info(f"Completed preprocessing pipeline. Final shape: {final_df.shape}")
    return final_df


def validate_data_quality_polars(df: pl.DataFrame) -> dict:
    """
    Perform basic data quality checks on the processed dataset.

    Args:
        df: Processed Polars DataFrame

    Returns:
        Dictionary containing data quality metrics
    """
    # Convert to pandas for easier compatibility with existing validation logic
    # Alternatively, we could compute these metrics directly in Polars
    df_pd = df.to_pandas()

    quality_metrics = {
        'total_rows': len(df_pd),
        'total_columns': len(df_pd.columns),
        'missing_values': df_pd.isnull().sum().to_dict(),
        'column_dtypes': {str(dtype): count for dtype, count in zip(df_pd.dtypes, df_pd.dtypes.value_counts())},
        'memory_usage_mb': df_pd.memory_usage(deep=True).sum() / 1024 / 1024
    }

    # Check for completely empty columns
    empty_cols = [col for col in df_pd.columns if df_pd[col].isnull().all()]
    quality_metrics['empty_columns'] = empty_cols

    # Check for duplicate rows
    duplicate_count = df_pd.duplicated().sum()
    quality_metrics['duplicate_rows'] = int(duplicate_count)

    logger.info(f"Data quality check completed: {quality_metrics['total_rows']} rows, "
                f"{quality_metrics['total_columns']} columns")

    return quality_metrics


# Example usage function
def example_preprocessing_pipeline():
    """
    Example of how to use the preprocessing functions.
    """
    try:
        # Process data using the pipeline
        processed_df = preprocess_merge_and_clean_polars(
            "historical_data.csv",
            "fear_greed_index.csv"
        )

        # Validate data quality
        quality_report = validate_data_quality_polars(processed_df)

        print(f"Processed data shape: {processed_df.shape}")
        print(f"Columns: {processed_df.columns}")
        print(f"Data quality: {quality_report['total_rows']} rows, "
              f"{quality_metrics['total_columns']} columns")

        return processed_df, quality_report

    except Exception as e:
        print(f"Error in preprocessing pipeline: {e}")
        raise


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    example_preprocessing_pipeline()