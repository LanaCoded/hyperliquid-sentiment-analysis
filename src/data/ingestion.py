"""
Data ingestion module for Hyperliquid sentiment analysis project.
Handles loading of Hyperliquid trade data and Fear & Greed Index data.
"""

import pandas as pd
import os
from typing import Optional, Tuple, Union
import logging

# Set up logging
logger = logging.getLogger(__name__)


def load_hyperliquid_data(file_path: str) -> pd.DataFrame:
    """
    Load Hyperliquid trade data from CSV file.

    Args:
        file_path: Path to the Hyperliquid CSV file

    Returns:
        DataFrame containing the Hyperliquid trade data

    Raises:
        FileNotFoundError: If the file doesn't exist
        pd.errors.EmptyDataError: If the file is empty
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Hyperliquid data file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
        logger.info(f"Loaded Hyperliquid data from {file_path}: {df.shape}")
        return df
    except pd.errors.EmptyDataError:
        logger.error(f"File is empty: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading Hyperliquid data from {file_path}: {e}")
        raise


def load_fear_greed_data(file_path: str) -> pd.DataFrame:
    """
    Load Fear & Greed Index data from CSV file.

    Args:
        file_path: Path to the Fear & Greed Index CSV file

    Returns:
        DataFrame containing the Fear & Greed Index data

    Raises:
        FileNotFoundError: If the file doesn't exist
        pd.errors.EmptyDataError: If the file is empty
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Fear & Greed data file not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
        logger.info(f"Loaded Fear & Greed data from {file_path}: {df.shape}")
        return df
    except pd.errors.EmptyDataError:
        logger.error(f"File is empty: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading Fear & Greed data from {file_path}: {e}")
        raise


def download_and_load_fear_greed_from_gdrive(
    file_id: str,
    output_path: Optional[str] = None,
    use_gdown: bool = True
) -> pd.DataFrame:
    """
    Download Fear & Greed Index data from Google Drive and load it.

    Args:
        file_id: Google Drive file ID
        output_path: Local path to save the downloaded file (if None, uses default)
        use_gdown: Whether to use gdown library (True) or direct download (False)

    Returns:
        DataFrame containing the Fear & Greed Index data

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
            df = pd.read_csv(direct_download_url)
            df.to_csv(output_path, index=False)
            logger.info(f"Downloaded Fear & Greed data from Google Drive to {output_path}")

        # Load the downloaded data
        df = pd.read_csv(output_path)
        logger.info(f"Loaded Fear & Greed data: {df.shape}")
        return df

    except Exception as e:
        logger.error(f"Error downloading/loading Fear & Greed data: {e}")
        raise


def load_data_from_files(
    hyperliquid_path: str,
    fear_greed_path: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load both Hyperliquid and Fear & Greed data from local files.

    Args:
        hyperliquid_path: Path to Hyperliquid CSV file
        fear_greed_path: Path to Fear & Greed Index CSV file

    Returns:
        Tuple of (hyperliquid_df, fear_greed_df)
    """
    hyperliquid_df = load_hyperliquid_data(hyperliquid_path)
    fear_greed_df = load_fear_greed_data(fear_greed_path)

    return hyperliquid_df, fear_greed_df


def load_data_with_fallback(
    hyperliquid_path: str = "historical_data.csv",
    fear_greed_file_id: str = "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf",
    fear_greed_local_path: str = "fear_greed_index.csv"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load data with fallback mechanism: try local files first, then download if needed.

    Args:
        hyperliquid_path: Path to Hyperliquid CSV file
        fear_greed_file_id: Google Drive file ID for Fear & Greed data
        fear_greed_local_path: Local path for Fear & Greed data

    Returns:
        Tuple of (hyperliquid_df, fear_greed_df)
    """
    # Load Hyperliquid data (assumed to be local)
    hyperliquid_df = load_hyperliquid_data(hyperliquid_path)

    # Try to load Fear & Greed data locally first
    if os.path.exists(fear_greed_local_path):
        fear_greed_df = load_fear_greed_data(fear_greed_local_path)
        logger.info("Using existing Fear & Greed data file")
    else:
        # Download if not available locally
        fear_greed_df = download_and_load_fear_greed_from_gdrive(
            fear_greed_file_id,
            fear_greed_local_path
        )
        logger.info("Downloaded and loaded Fear & Greed data")

    return hyperliquid_df, fear_greed_df


# Example usage function
def example_usage():
    """
    Example of how to use the data ingestion functions.
    """
    try:
        # Method 1: Load from existing local files
        hyperliquid_df, fear_greed_df = load_data_from_files(
            "historical_data.csv",
            "fear_greed_index.csv"
        )

        # Method 2: Download Fear & Greed data if needed
        # hyperliquid_df, fear_greed_df = load_data_with_fallback()

        print(f"Hyperliquid data shape: {hyperliquid_df.shape}")
        print(f"Fear & Greed data shape: {fear_greed_df.shape}")
        return hyperliquid_df, fear_greed_df

    except Exception as e:
        print(f"Error in data loading: {e}")
        raise


if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)
    example_usage()