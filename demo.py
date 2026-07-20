"""
Verification script for Hyperliquid sentiment analysis Polars pipeline.
Compares the new Polars implementation with the original Pandas implementation.
"""

import time
import os
import warnings
import numpy as np
import pandas as pd
import polars as pl

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Try to import the new Polars preprocessing module
try:
    from src.data.preprocessing import (
        preprocess_merge_and_clean_polars,
        load_data_with_fallback_polars
    )
    POLARS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import Polars preprocessing module: {e}")
    POLARS_AVAILABLE = False

def download_if_missing(file_id, output_path):
    """Download file from Google Drive if it doesn't exist locally."""
    if not os.path.exists(output_path):
        print(f"Downloading {output_path} from Google Drive...")
        try:
            import gdown
            url = f'https://drive.google.com/uc?id={file_id}'
            gdown.download(url, output_path, quiet=False)
        except ImportError:
            print("Error: gdown package required for download. Install with: pip install gdown")
            raise
        except Exception as e:
            print(f"Error downloading file: {e}")
            raise

def run_pandas_pipeline(
    hyperliquid_path="historical_data.csv",
    fear_greed_file_id="1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf",
    fear_greed_local_path="fear_greed_index.csv"
):
    """
    Run the original Pandas-based pipeline as shown in the notebook.
    Returns the processed DataFrame with engineered features.
    """
    start_time = time.time()

    # Step 1: Load data (similar to notebook cells 1-3)
    print("Loading data with Pandas...")

    # Download Fear & Greed data if needed
    download_if_missing(fear_greed_file_id, fear_greed_local_path)

    # Load CSV files
    d1 = pd.read_csv(hyperliquid_path)
    d2 = pd.read_csv(fear_greed_local_path)

    # Step 2: Date parsing and merging (notebook cell 12)
    d1['merge_date'] = pd.to_datetime(d1['Timestamp IST'], format='mixed', dayfirst=True).dt.date
    d2['merge_date'] = pd.to_datetime(d2['date'], format='mixed', dayfirst=True).dt.date
    df_merged = pd.merge(d1, d2, on='merge_date', how='inner')

    # Step 3: Convert numeric columns (notebook cell 14)
    df_merged['Closed PnL'] = pd.to_numeric(df_merged['Closed PnL'], errors='coerce')
    df_merged['Size USD'] = pd.to_numeric(df_merged['Size USD'], errors='coerce')
    df_merged['value'] = pd.to_numeric(df_merged['value'], errors='coerce')

    # Step 4: Engineer features (notebook cell 18)
    df_merged['position_intensity'] = df_merged['Size USD'] / df_merged['Execution Price']
    df_merged['win_amount'] = np.where(df_merged['Closed PnL'] > 0, df_merged['Closed PnL'], 0)
    df_merged['loss_amount'] = np.where(df_merged['Closed PnL'] < 0, abs(df_merged['Closed PnL']), 0)
    df_merged['is_profitable'] = (df_merged['Closed PnL'] > 0).astype(int)
    df_merged['is_long'] = (df_merged['Side'].str.upper() == 'BUY').astype(int)

    # Note: Sentiment features (lag and velocity) are not required for the three columns we're verifying
    # but we could compute them if needed for full comparison. For this verification, we skip.

    pandas_time = time.time() - start_time
    print(f"Pandas pipeline completed in {pandas_time:.4f} seconds")
    print(f"Pandas DataFrame shape: {df_merged.shape}")

    return df_merged, pandas_time

def run_polars_pipeline(
    hyperliquid_path="historical_data.csv",
    fear_greed_file_id="1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf",
    fear_greed_local_path="fear_greed_index.csv"
):
    """
    Run the new Polars-based pipeline.
    Returns the processed DataFrame with engineered features.
    """
    if not POLARS_AVAILABLE:
        raise ImportError("Polars preprocessing module not available")

    start_time = time.time()

    print("Loading data with Polars...")

    # Download Fear & Greed data if needed (same function as Pandas)
    download_if_missing(fear_greed_file_id, fear_greed_local_path)

    # Use the Polars preprocessing pipeline
    df_polars = preprocess_merge_and_clean_polars(
        hyperliquid_path=hyperliquid_path,
        fear_greed_file_id=fear_greed_file_id,
        fear_greed_local_path=fear_greed_local_path
    )

    polars_time = time.time() - start_time
    print(f"Polars pipeline completed in {polars_time:.4f} seconds")
    print(f"Polars DataFrame shape: {df_polars.shape}")

    return df_polars, polars_time

def verify_engineered_columns(df_pandas, df_polars):
    """
    Verify that the engineered columns match between Pandas and Polars implementations.
    """
    print("\nVerifying engineered columns...")

    # Select only the columns we want to compare
    compare_cols = ['position_intensity', 'is_profitable', 'is_long']

    # Convert Polars to Pandas for comparison
    df_polars_pd = df_polars.to_pandas()

    # Ensure we have the same rows (order might differ due to sorting in Polars)
    # We'll sort by a common column if available, otherwise compare as-is
    # For simplicity, we'll compare the first 5 rows and check statistics

    print(f"Pandas columns: {list(df_pandas.columns)}")
    print(f"Polars columns: {list(df_polars_pd.columns)}")

    all_match = True
    for col in compare_cols:
        if col not in df_pandas.columns or col not in df_polars_pd.columns:
            print(f"ERROR: Column '{col}' missing in one of the DataFrames")
            all_match = False
            continue

        # Extract the columns
        panda_col = df_pandas[col].fillna(-999)  # Fill NaNs with a sentinel for comparison
        polar_col = df_polars_pd[col].fillna(-999)

        # Check if they are equal (within tolerance for floating point)
        if np.issubdtype(panda_col.dtype, np.floating):
            # For floating point columns, use allclose with tolerance
            match = np.allclose(panda_col, polar_col, rtol=1e-10, atol=1e-10, equal_nan=True)
        else:
            # For integer/boolean columns, exact match
            match = (panda_col == polar_col).all()

        if match:
            print(f"✓ Column '{col}' matches")
        else:
            print(f"✗ Column '{col}' does NOT match")
            print(f"  Pandas  {col}: {panda_col.head().tolist()}")
            print(f"  Polars  {col}: {polar_col.head().tolist()}")
            all_match = False

    return all_match

def main():
    """
    Main verification function.
    """
    print("=" * 60)
    print("Hyperliquid Sentiment Analysis Pipeline Verification")
    print("=" * 60)

    # Check if data files exist, otherwise download
    hyperliquid_path = "historical_data.csv"
    fear_greed_local_path = "fear_greed_index.csv"
    fear_greed_file_id = "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf"

    if not os.path.exists(hyperliquid_path):
        print(f"Error: {hyperliquid_path} not found. Please ensure the data file exists.")
        return

    if not os.path.exists(fear_greed_local_path):
        print(f"{fear_greed_local_path} not found. Attempting to download...")
        download_if_missing(fear_greed_file_id, fear_greed_local_path)

    try:
        # Run Pandas pipeline
        df_pandas, pandas_time = run_pandas_pipeline(
            hyperliquid_path=hyperliquid_path,
            fear_greed_file_id=fear_greed_file_id,
            fear_greed_local_path=fear_greed_local_path
        )

        print()  # Blank line for readability

        # Run Polars pipeline
        if POLARS_AVAILABLE:
            df_polars, polars_time = run_polars_pipeline(
                hyperliquid_path=hyperliquid_path,
                fear_greed_file_id=fear_greed_file_id,
                fear_greed_local_path=fear_greed_local_path
            )

            print()  # Blank line for readability

            # Print Polars schema
            print("Polars DataFrame Schema:")
            print(df_polars.schema)
            print()

            # Verify the engineered columns
            if verify_engineered_columns(df_pandas, df_polars):
                print("✓ All engineered columns match!")
            else:
                print("✗ Some engineered columns do not match!")

            # Performance comparison
            print("\nPerformance Comparison:")
            print(f"  Pandas time: {pandas_time:.4f} seconds")
            print(f"  Polars time:  {polars_time:.4f} seconds")
            if pandas_time > 0:
                speedup = pandas_time / polars_time if polars_time > 0 else float('inf')
                print(f"  Speedup: {speedup:.2f}x faster" if speedup > 1 else f"  Slowdown: {1/speedup:.2f}x")
            else:
                print("  Cannot calculate speedup (Pandas time is zero)")
        else:
            print("Skipping Polars pipeline verification (module not available)")

    except Exception as e:
        print(f"Error during verification: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()