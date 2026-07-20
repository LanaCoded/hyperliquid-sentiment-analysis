"""
Data preprocessing module for Hyperliquid sentiment analysis.
Handles date parsing, data type conversion, merging, and basic cleaning.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Optional

# Set up logging
logger = logging.getLogger(__name__)


def parse_date_column(
    df: pd.DataFrame,
    date_column: str,
    output_column: str = None,
    format_type: str = 'mixed',
    dayfirst: bool = True
) -> pd.DataFrame:
    """
    Parse a date column with flexible format handling.

    Args:
        df: Input DataFrame
        date_column: Name of the column containing date strings
        output_column: Name for the output date column (defaults to date_column)
        format_type: Date format parsing method ('mixed' for flexible parsing)
        dayfirst: Whether to interpret format as day-first

    Returns:
        DataFrame with parsed date column
    """
    if output_column is None:
        output_column = date_column

    df_copy = df.copy()

    try:
        df_copy[output_column] = pd.to_datetime(
            df_copy[date_column],
            format=format_type,
            dayfirst=dayfirst
        ).dt.date
        logger.info(f"Successfully parsed date column '{date_column}' -> '{output_column}'")
    except Exception as e:
        logger.error(f"Error parsing date column '{date_column}': {e}")
        raise

    return df_copy


def merge_datasets(
    hyperliquid_df: pd.DataFrame,
    fear_greed_df: pd.DataFrame,
    hyperliquid_date_col: str = 'merge_date',
    fear_greed_date_col: str = 'merge_date',
    how: str = 'inner'
) -> pd.DataFrame:
    """
    Merge Hyperliquid trade data with Fear & Greed Index data.

    Args:
        hyperliquid_df: DataFrame containing Hyperliquid trade data
        fear_greed_df: DataFrame containing Fear & Greed Index data
        hyperliquid_date_col: Date column name in hyperliquid_df for merging
        fear_greed_date_col: Date column name in fear_greed_df for merging
        how: Type of merge to perform ('inner', 'left', 'right', 'outer')

    Returns:
        Merged DataFrame
    """
    # Validate that required columns exist
    if hyperliquid_date_col not in hyperliquid_df.columns:
        raise ValueError(f"Hyperliquid dataframe missing column: {hyperliquid_date_col}")
    if fear_greed_date_col not in fear_greed_df.columns:
        raise ValueError(f"Fear & Greed dataframe missing column: {fear_greed_date_col}")

    try:
        if hyperliquid_date_col == fear_greed_date_col:
            merged_df = pd.merge(
                hyperliquid_df,
                fear_greed_df,
                on=hyperliquid_date_col,
                how=how
            )
        else:
            merged_df = pd.merge(
                hyperliquid_df,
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


def convert_to_numeric(
    df: pd.DataFrame,
    columns: list,
    errors: str = 'coerce'
) -> pd.DataFrame:
    """
    Convert specified columns to numeric types.

    Args:
        df: Input DataFrame
        columns: List of column names to convert to numeric
        errors: How to handle errors ('raise', 'coerce', 'ignore')

    Returns:
        DataFrame with specified columns converted to numeric
    """
    df_copy = df.copy()

    for col in columns:
        if col in df_copy.columns:
            original_dtype = df_copy[col].dtype
            df_copy[col] = pd.to_numeric(df_copy[col], errors=errors)
            new_dtype = df_copy[col].dtype
            if original_dtype != new_dtype:
                logger.info(f"Converted column '{col}' from {original_dtype} to {new_dtype}")
        else:
            logger.warning(f"Column '{col}' not found in DataFrame")

    return df_copy


def preprocess_hyperliquid_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess Hyperliquid trade data.

    Expected columns: Timestamp IST, Size USD, Closed PnL, etc.

    Args:
        df: Raw Hyperliquid DataFrame

    Returns:
        Preprocessed Hyperliquid DataFrame
    """
    df_processed = df.copy()

    # Parse the timestamp column
    df_processed = parse_date_column(
        df_processed,
        'Timestamp IST',
        'merge_date'
    )

    logger.info("Preprocessed Hyperliquid data")
    return df_processed


def preprocess_fear_greed_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess Fear & Greed Index data.

    Expected columns: date, value, etc.

    Args:
        df: Raw Fear & Greed DataFrame

    Returns:
        Preprocessed Fear & Greed DataFrame
    """
    df_processed = df.copy()

    # Parse the date column
    df_processed = parse_date_column(
        df_processed,
        'date',
        'merge_date'
    )

    logger.info("Preprocessed Fear & Greed data")
    return df_processed


def preprocess_merge_and_clean(
    hyperliquid_path: str,
    fear_greed_path: str
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline: load, preprocess, merge, and clean data.

    Args:
        hyperliquid_path: Path to Hyperliquid CSV file
        fear_greed_path: Path to Fear & Greed CSV file

    Returns:
        Fully processed and merged DataFrame
    """
    # Load raw data
    hyperliquid_raw = pd.read_csv(hyperliquid_path)
    fear_greed_raw = pd.read_csv(fear_greed_path)

    logger.info(f"Loaded Hyperliquid data: {hyperliquid_raw.shape}")
    logger.info(f"Loaded Fear & Greed data: {fear_greed_raw.shape}")

    # Preprocess individual datasets
    hyperliquid_processed = preprocess_hyperliquid_data(hyperliquid_raw)
    fear_greed_processed = preprocess_fear_greed_data(fear_greed_raw)

    # Merge datasets
    merged_df = merge_datasets(
        hyperliquid_processed,
        fear_greed_processed
    )

    # Convert numeric columns
    numeric_columns = ['Closed PnL', 'Size USD', 'value']
    merged_df = convert_to_numeric(merged_df, numeric_columns)

    logger.info(f"Completed preprocessing pipeline. Final shape: {merged_df.shape}")
    return merged_df


def validate_data_quality(df: pd.DataFrame) -> dict:
    """
    Perform basic data quality checks on the processed dataset.

    Args:
        df: Processed DataFrame

    Returns:
        Dictionary containing data quality metrics
    """
    quality_metrics = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'column_dtypes': df.dtypes.to_dict(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
    }

    # Check for completely empty columns
    empty_cols = [col for col in df.columns if df[col].isnull().all()]
    quality_metrics['empty_columns'] = empty_cols

    # Check for duplicate rows
    duplicate_count = df.duplicated().sum()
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
        processed_df = preprocess_merge_and_clean(
            "historical_data.csv",
            "fear_greed_index.csv"
        )

        # Validate data quality
        quality_report = validate_data_quality(processed_df)

        print(f"Processed data shape: {processed_df.shape}")
        print(f"Columns: {list(processed_df.columns)}")
        print(f"Data quality: {quality_report['total_rows']} rows, "
              f"{quality_report['total_columns']} columns")

        return processed_df, quality_report

    except Exception as e:
        print(f"Error in preprocessing pipeline: {e}")
        raise


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    example_preprocessing_pipeline()