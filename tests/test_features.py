"""
Unit tests for feature engineering modules.
"""
import polars as pl
import pandas as pd
from src.features.behavioral_features import (
    add_position_intensity,
    add_directional_feature,
    add_win_loss_decomposition,
    add_all_behavioral_features,
    validate_behavioral_features
)
from src.features.sentiment_features import (
    add_sentiment_lag_features,
    add_sentiment_velocity,
    add_all_sentiment_features,
    aggregate_to_daily_sentiment,
    validate_sentiment_features
)


def test_add_position_intensity():
    """Test position intensity calculation."""
    df = pl.DataFrame({
        'Size USD': [1000, 2000, 3000],
        'Execution Price': [50, 100, 0]  # Include zero to test division by zero handling
    })
    result = add_position_intensity(df)
    assert 'position_intensity' in result.columns
    # Expected: 1000/50=20, 2000/100=20, 3000/0 -> should be 0 (due to our handling)
    expected = [20.0, 20.0, 0.0]
    actual = result['position_intensity'].to_list()
    assert actual == expected


def test_add_directional_feature():
    """Test directional feature."""
    df = pl.DataFrame({
        'Side': ['BUY', 'SELL', 'buy', 'sell', 'BUY']
    })
    result = add_directional_feature(df)
    assert 'is_long' in result.columns
    expected = [1, 0, 1, 0, 1]  # Case insensitive
    actual = result['is_long'].to_list()
    assert actual == expected


def test_add_win_loss_decomposition():
    """Test P&L decomposition."""
    df = pl.DataFrame({
        'Closed PnL': [100, -50, 0, 200, -10]
    })
    result = add_win_loss_decomposition(df)
    assert 'win_amount' in result.columns
    assert 'loss_amount' in result.columns
    assert 'is_profitable' in result.columns
    # Check values
    assert result['win_amount'].to_list() == [100, 0, 0, 200, 0]
    assert result['loss_amount'].to_list() == [0, 50, 0, 0, 10]
    assert result['is_profitable'].to_list() == [1, 0, 0, 1, 0]


def test_add_all_behavioral_features():
    """Test combined behavioral features."""
    df = pl.DataFrame({
        'Size USD': [1000, 2000],
        'Execution Price': [50, 100],
        'Side': ['BUY', 'SELL'],
        'Closed PnL': [100, -50]
    })
    result = add_all_behavioral_features(df)
    expected_cols = {'Size USD', 'Execution Price', 'Side', 'Closed PnL',
                     'position_intensity', 'is_long', 'win_amount', 'loss_amount', 'is_profitable'}
    assert set(result.columns) == expected_cols
    # Spot check
    assert result['position_intensity'].to_list() == [20.0, 20.0]
    assert result['is_long'].to_list() == [1, 0]
    assert result['is_profitable'].to_list() == [1, 0]


def test_validate_behavioral_features():
    """Test validation of behavioral features."""
    df = pl.DataFrame({
        'position_intensity': [10, 20, 30],
        'is_long': [1, 0, 1],
        'win_amount': [100, 0, 50],
        'loss_amount': [0, 30, 0],
        'is_profitable': [1, 0, 1]
    })
    validation = validate_behavioral_features(df)
    assert validation['position_intensity_valid'] == True
    assert validation['directional_feature_valid'] == True
    assert validation['pnl_decomposition_valid'] == True

    # Test invalid data
    df_bad = pl.DataFrame({
        'position_intensity': [-1, 20],  # Negative value
        'is_long': [1, 2],  # Invalid value
        'win_amount': [100, 0],
        'loss_amount': [0, 30],
        'is_profitable': [1, 0]
    })
    validation_bad = validate_behavioral_features(df_bad)
    assert validation_bad['position_intensity_valid'] == False
    assert validation_bad['directional_feature_valid'] == False
    assert validation_bad['pnl_decomposition_valid'] == True  # Still valid


def test_add_sentiment_lag_features():
    """Test lagged sentiment features."""
    df = pl.DataFrame({
        'date': [pl.Date(2023, 1, 1), pl.Date(2023, 1, 2), pl.Date(2023, 1, 3)],
        'value': [10, 20, 30]
    })
    result = add_sentiment_lag_features(df, lags=[1, 2])
    assert 'prev_day_sentiment' in result.columns
    assert 'prev_day_sentiment_2d' in result.columns
    # First row should have null for both lags
    assert result['prev_day_sentiment'][0] is None
    assert result['prev_day_sentiment_2d'][0] is None
    # Second row: 1-day lag = 10, 2-day lag = None
    assert result['prev_day_sentiment'][1] == 10
    assert result['prev_day_sentiment_2d'][1] is None
    # Third row: 1-day lag = 20, 2-day lag = 10
    assert result['prev_day_sentiment'][2] == 20
    assert result['prev_day_sentiment_2d'][2] == 10


def test_add_sentiment_velocity():
    """Test sentiment velocity."""
    df = pl.DataFrame({
        'date': [pl.Date(2023, 1, 1), pl.Date(2023, 1, 2), pl.Date(2023, 1, 3)],
        'value': [10, 20, 15]
    })
    result = add_sentiment_velocity(df, periods=1)
    assert 'sentiment_velocity' in result.columns
    # First row: no previous -> null
    # Second row: 20-10 = 10
    # Third row: 15-20 = -5
    expected = [None, 10.0, -5.0]
    actual = result['sentiment_velocity'].to_list()
    assert actual[0] is None
    assert abs(actual[1] - 10.0) < 0.001
    assert abs(actual[2] - (-5.0)) < 0.001


def test_add_all_sentiment_features():
    """Test combined sentiment features."""
    df = pl.DataFrame({
        'date': [pl.Date(2023, 1, 1), pl.Date(2023, 1, 2)],
        'value': [10, 20]
    })
    result = add_all_sentiment_features(df, lags=[1], velocity_periods=1)
    assert 'prev_day_sentiment' in result.columns
    assert 'sentiment_velocity' in result.columns
    assert len(result.columns) == 3  # date, value, plus two new
    # Check values
    assert result['prev_day_sentiment'][0] is None
    assert result['prev_day_sentiment'][1] == 10.0
    assert result['sentiment_velocity'][0] is None
    assert result['sentiment_velocity'][1] == 10.0


def test_aggregate_to_daily_sentiment():
    """Test aggregation of intraday to daily."""
    df = pl.DataFrame({
        'timestamp': [
            '2023-01-01 10:00:00', '2023-01-01 14:00:00',
            '2023-01-02 09:00:00', '2023-01-02 16:00:00'
        ],
        'value': [10, 10, 20, 20],  # Same value per day
        'other': [1, 2, 3, 4]
    })
    # Test with 'first' aggregation
    result = aggregate_to_daily_sentiment(df, timestamp_col='timestamp', agg_method='first')
    assert result.shape == (2, 3)  # date, value, other (first)
    assert result['date'].to_list() == [pl.Date(2023, 1, 1), pl.Date(2023, 1, 2)]
    assert result['value'].to_list() == [10, 20]
    # Check that other column took first value of each day
    assert result['other'].to_list() == [1, 3]

    # Test with 'mean' aggregation
    result_mean = aggregate_to_daily_sentiment(df, timestamp_col='timestamp', agg_method='mean')
    assert result_mean['value'].to_list() == [10, 20]  # Same since values are same per day
    # Change values to test mean
    df2 = pl.DataFrame({
        'timestamp': ['2023-01-01 10:00:00', '2023-01-01 14:00:00'],
        'value': [10, 20],
        'other': [1, 2]
    })
    result_mean2 = aggregate_to_daily_sentiment(df2, timestamp_col='timestamp', agg_method='mean')
    assert result_mean2['value'].item() == 15.0


def test_validate_sentiment_features():
    """Test validation of sentiment features."""
    df = pl.DataFrame({
        'value': [10, 20, 30],
        'prev_day_sentiment': [None, 10, 20],
        'sentiment_velocity': [None, 10, 10]
    })
    validation = validate_sentiment_features(df)
    assert validation['lagged_sentiment_present'] == True
    assert validation['velocity_calculated'] == True
    assert validation['sentiment_values_reasonable'] == True

    # Test with out-of-range sentiment
    df_bad = pl.DataFrame({
        'value': [150, 20],  # 150 > 100
        'prev_day_sentiment': [None, 150],
        'sentiment_velocity': [None, -130]
    })
    validation_bad = validate_sentiment_features(df_bad)
    assert validation_bad['sentiment_values_reasonable'] == False


if __name__ == "__main__":
    # Run tests
    test_add_position_intensity()
    print("✓ test_add_position_intensity passed")
    test_add_directional_feature()
    print("✓ test_add_directional_feature passed")
    test_add_win_loss_decomposition()
    print("✓ test_add_win_loss_decomposition passed")
    test_add_all_behavioral_features()
    print("✓ test_add_all_behavioral_features passed")
    test_validate_behavioral_features()
    print("✓ test_validate_behavioral_features passed")
    test_add_sentiment_lag_features()
    print("✓ test_add_sentiment_lag_features passed")
    test_add_sentiment_velocity()
    print("✓ test_add_sentiment_velocity passed")
    test_add_all_sentiment_features()
    print("✓ test_add_all_sentiment_features passed")
    test_aggregate_to_daily_sentiment()
    print("✓ test_aggregate_to_daily_sentiment passed")
    test_validate_sentiment_features()
    print("✓ test_validate_sentiment_features passed")
    print("All feature tests passed!")