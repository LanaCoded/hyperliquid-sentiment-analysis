"""
Unit tests for data preprocessing module.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import tempfile
import pandas as pd
import polars as pl
from src.data.preprocessing import (
    load_hyperliquid_data_polars,
    load_fear_greed_data_polars,
    parse_date_column_polars,
    merge_datasets_polars,
    add_behavioral_features_polars,
    add_sentiment_features_polars,
    preprocess_merge_and_clean_polars,
    validate_data_quality_polars
)


def test_parse_date_column_polars():
    """Test date parsing function."""
    df = pl.DataFrame({
        'date_str': ['2023-01-01', '2023-01-02', '2023-01-03']
    })
    result = parse_date_column_polars(df, 'date_str')
    assert 'date_str' in result.columns
    assert result['date_str'].dtype == pl.Date
    assert result['date_str'].to_list() == [pl.Date(2023, 1, 1), pl.Date(2023, 1, 2), pl.Date(2023, 1, 3)]


def test_merge_datasets_polars():
    """Test merging datasets."""
    df1 = pl.DataFrame({
        'date': [pl.Date(2023, 1, 1), pl.Date(2023, 1, 2)],
        'value1': [1, 2]
    })
    df2 = pl.DataFrame({
        'date': [pl.Date(2023, 1, 1), pl.Date(2023, 1, 2)],
        'value2': [10, 20]
    })
    result = merge_datasets_polars(df1, df2)
    assert result.shape == (2, 3)
    assert set(result.columns) == {'date', 'value1', 'value2'}


def test_add_behavioral_features_polars():
    """Test behavioral feature engineering."""
    df = pl.DataFrame({
        'Size USD': [1000, 2000],
        'Execution Price': [50, 100],
        'Side': ['BUY', 'SELL'],
        'Closed PnL': [100, -50]
    })
    result = add_behavioral_features_polars(df)
    assert 'position_intensity' in result.columns
    assert 'is_long' in result.columns
    assert 'win_amount' in result.columns
    assert 'loss_amount' in result.columns
    assert 'is_profitable' in result.columns

    # Check values
    assert result['position_intensity'].to_list() == [20.0, 20.0]  # 1000/50=20, 2000/100=20
    assert result['is_long'].to_list() == [1, 0]
    assert result['win_amount'].to_list() == [100, 0]
    assert result['loss_amount'].to_list() == [0, 50]
    assert result['is_profitable'].to_list() == [1, 0]


def test_add_sentiment_features_polars():
    """Test sentiment feature engineering."""
    df = pl.DataFrame({
        'date': [pl.Date(2023, 1, 1), pl.Date(2023, 1, 1), pl.Date(2023, 1, 2), pl.Date(2023, 1, 2)],
        'value': [10, 10, 20, 20],  # Same value per day
        'other': [1, 2, 3, 4]
    })
    result = add_sentiment_features_polars(df)
    assert 'prev_day_sentiment' in result.columns
    assert 'sentiment_velocity' in result.columns
    # Ensure data is sorted by date (function does this)
    # For first day, prev_day_sentiment should be null
    # For second day, prev_day_sentiment should be 10, velocity = 20-10=10
    # Since we have two rows per day, the values will repeat
    expected_prev = [None, None, 10.0, 10.0]
    expected_vel = [None, None, 10.0, 10.0]
    # Convert to list handling nulls
    prev_list = result['prev_day_sentiment'].to_list()
    vel_list = result['sentiment_velocity'].to_list()
    # Check non-null values
    assert prev_list[2] == 10.0 and prev_list[3] == 10.0
    assert vel_list[2] == 10.0 and vel_list[3] == 10.0
    # First two should be null
    assert prev_list[0] is None and prev_list[1] is None
    assert vel_list[0] is None and vel_list[1] is None


def test_preprocess_merge_and_clean_polars(tmp_path):
    """Test the full pipeline with temporary files."""
    # Create temporary CSV files
    hyperliquid_content = """Timestamp IST,Size USD,Execution Price,Side,Closed PnL
2023-01-01 10:30:00,1000,50,BUY,100
2023-01-01 14:45:00,2000,75.25,SELL,-50
2023-01-02 09:15:00,1800,60.0,BUY,75
"""
    fear_greed_content = """date,value
2023-01-01,25
2023-01-02,45
"""

    import tempfile
    import os
    tmpdir = tempfile.mkdtemp()
    hyperliquid_path = os.path.join(tmpdir, "historical_data.csv")
    fear_greed_path = os.path.join(tmpdir, "fear_greed_index.csv")
    with open(hyperliquid_path, 'w') as f:
        f.write(hyperliquid_content)
    with open(fear_greed_path, 'w') as f:
        f.write(fear_greed_content)

    # Run pipeline
    df = preprocess_merge_and_clean_polars(
        hyperliquid_path=hyperliquid_path,
        fear_greed_file_id="dummy",  # Not used since we have local file
        fear_greed_local_path=fear_greed_path
    )

    # Check that we have data
    assert df.shape[0] == 3  # Three rows after inner join
    assert 'position_intensity' in df.columns
    assert 'is_long' in df.columns
    assert 'win_amount' in df.columns
    assert 'loss_amount' in df.columns
    assert 'is_profitable' in df.columns
    # Check sentiment features exist (may have nulls for first day)
    assert 'prev_day_sentiment' in df.columns
    assert 'sentiment_velocity' in df.columns

    # Validate specific values
    # Row 0: 2023-01-01, Size USD=1000, Price=50 => position_intensity=20
    # Side BUY => is_long=1
    # Closed PnL=100 => win_amount=100, loss_amount=0, is_profitable=1
    # Note: we need to filter by the original timestamp column
    row1 = df.filter(pl.col('Timestamp IST') == '2023-01-01 10:30:00')
    assert row1['position_intensity'].item() == 20.0
    assert row1['is_long'].item() == 1
    assert row1['win_amount'].item() == 100.0
    assert row1['loss_amount'].item() == 0.0
    assert row1['is_profitable'].item() == 1

    # Validate that sentiment features are correct for second day
    # For 2023-01-02, sentiment value=45, previous day=25 => velocity=20
    row2 = df.filter(pl.col('Timestamp IST') == '2023-01-02 09:15:00')
    assert row2['prev_day_sentiment'].item() == 25.0
    assert row2['sentiment_velocity'].item() == 20.0

    # Cleanup
    import shutil
    shutil.rmtree(tmpdir)


def test_validate_data_quality_polars():
    """Test data quality validation."""
    df = pl.DataFrame({
        'a': [1, 2, None],
        'b': [4, 5, 6],
        'c': ['x', 'y', 'z']
    })
    report = validate_data_quality_polars(df)
    assert report['total_rows'] == 3
    assert report['total_columns'] == 3
    assert report['missing_values']['a'] == 1
    assert report['missing_values']['b'] == 0
    assert report['empty_columns'] == []
    assert report['duplicate_rows'] == 0


if __name__ == "__main__":
    # Run tests
    test_parse_date_column_polars()
    print("✓ test_parse_date_column_polars passed")
    test_merge_datasets_polars()
    print("✓ test_merge_datasets_polars passed")
    test_add_behavioral_features_polars()
    print("✓ test_add_behavioral_features_polars passed")
    test_add_sentiment_features_polars()
    print("✓ test_add_sentiment_features_polars passed")
    # For the tmp_path test, we need to call it with a tmpdir
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        test_preprocess_merge_and_clean_polars(tmpdir)
    print("✓ test_preprocess_merge_and_clean_polars passed")
    test_validate_data_quality_polars()
    print("✓ test_validate_data_quality_polars passed")
    print("All tests passed!")