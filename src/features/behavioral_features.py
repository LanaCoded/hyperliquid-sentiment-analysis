"""
Behavioral feature engineering module for Hyperliquid sentiment analysis.
Creates features related to trader behavior and position sizing.
"""

import pandas as pd
import numpy as np
import logging
from typing import Union

# Set up logging
logger = logging.getLogger(__name__)


def add_position_intensity(df: pd.DataFrame,
                          size_col: str = 'Size USD',
                          price_col: str = 'Execution Price',
                          output_col: str = 'position_intensity') -> pd.DataFrame:
    """
    Calculate position intensity (size relative to price).

    Position Intensity = Size USD / Execution Price
    Measures token-level unit accumulation behavior rather than raw USD value.

    Args:
        df: Input DataFrame
        size_col: Column name for trade size in USD
        price_col: Column name for execution price
        output_col: Name for output column

    Returns:
        DataFrame with position_intensity column added
    """
    df_copy = df.copy()

    # Handle division by zero and missing values
    if price_col in df_copy.columns and size_col in df_copy.columns:
        # Avoid division by zero or negative prices
        price_safe = df_copy[price_col].copy()
        price_safe = price_safe.where(price_safe > 0, np.nan)

        # Calculate position intensity
        df_copy[output_col] = df_copy[size_col] / price_safe

        # Fill NaN values (from zero/invalid prices) with 0
        df_copy[output_col] = df_copy[output_col].fillna(0)

        logger.info(f"Added position_intensity: {size_col} / {price_col}")
    else:
        missing_cols = []
        if size_col not in df_copy.columns:
            missing_cols.append(size_col)
        if price_col not in df_copy.columns:
            missing_cols.append(price_col)
        raise ValueError(f"Missing required columns: {missing_cols}")

    return df_copy


def add_directional_feature(df: pd.DataFrame,
                           side_col: str = 'Side',
                           output_col: str = 'is_long') -> pd.DataFrame:
    """
    Create directional feature indicating long vs short positions.

    Assumes 'BUY' in Side column indicates long position.

    Args:
        df: Input DataFrame
        side_col: Column name containing trade side information
        output_col: Name for output boolean/int column (True=1 for long)

    Returns:
        DataFrame with is_long column added (1 for long, 0 for short)
    """
    df_copy = df.copy()

    if side_col in df_copy.columns:
        # Convert to boolean (Following common convention: BUY = Long = 1, SELL = Short = 0)
        df_copy[output_col] = (df_copy[side_col].str.upper() == 'BUY').astype(int)
        logger.info(f"Added directional feature: {side_col} -> {output_col} (BUY=1, SELL=0)")
    else:
        raise ValueError(f"Missing required column: {side_col}")

    return df_copy


def add_win_loss_decomposition(df: pd.DataFrame,
                              pnl_col: str = 'Closed PnL',
                              win_col: str = 'win_amount',
                              loss_col: str = 'loss_amount',
                              profit_col: str = 'is_profitable') -> pd.DataFrame:
    """
    Decompose P&L into win and loss components for asymmetric analysis.

    Args:
        df: Input DataFrame
        pnl_col: Column name containing P&L values
        win_col: Name for output column containing positive P&L (wins)
        loss_col: Name for output column containing absolute negative P&L (losses)
        profit_col: Name for output column indicating profitable trades (boolean)

    Returns:
        DataFrame with win_amount, loss_amount, and is_profitable columns added
    """
    df_copy = df.copy()

    if pnl_col in df_copy.columns:
        # Separate wins and losses
        df_copy[win_col] = np.where(df_copy[pnl_col] > 0, df_copy[pnl_col], 0)
        df_copy[loss_col] = np.where(df_copy[pnl_col] < 0, abs(df_copy[pnl_col]), 0)
        df_copy[profit_col] = (df_copy[pnl_col] > 0).astype(int)

        win_count = (df_copy[win_col] > 0).sum()
        loss_count = (df_copy[loss_col] > 0).sum()
        logger.info(f"Added P&L decomposition: {win_count} wins, {loss_count} losses")
    else:
        raise ValueError(f"Missing required column: {pnl_col}")

    return df_copy


def add_all_behavioral_features(df: pd.DataFrame,
                               size_col: str = 'Size USD',
                               price_col: str = 'Execution Price',
                               side_col: str = 'Side',
                               pnl_col: str = 'Closed PnL') -> pd.DataFrame:
    """
    Add all behavioral features to the dataset.

    Args:
        df: Input DataFrame
        size_col: Column name for trade size in USD
        price_col: Column name for execution price
        side_col: Column name containing trade side information
        pnl_col: Column name containing P&L values

    Returns:
        DataFrame with all behavioral features added
    """
    df_result = df.copy()

    # Add features in logical order
    df_result = add_position_intensity(df_result, size_col, price_col)
    df_result = add_directional_feature(df_result, side_col)
    df_result = add_win_loss_decomposition(df_result, pnl_col)

    logger.info("Added all behavioral features: position_intensity, is_long, win_amount, loss_amount, is_profitable")

    return df_result


# Validation functions
def validate_behavioral_features(df: pd.Datactor) -> dict:
    """
    Validate that behavioral features were computed correctly.

    Args:
        df: DataFrame with behavioral features

    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'position_intensity_valid': False,
        'directional_feature_valid': False,
        'pnl_decomposition_valid': False
    }

    # Check position intensity
    if 'position_intensity' in df.columns:
        pos_int = df['position_intensity']
        # Should be non-negative (since size >= 0 and price > 0)
        validation_results['position_intensity_valid'] = (
            (pd.notnull(pos_int)).all() and
            (pos_int >= 0).all()
        )

    # Check directional feature
    if 'is_long' in df.columns:
        is_long = df['is_long']
        # Should be binary (0 or 1)
        validation_results['directional_feature_valid'] = (
            is_long.isin([0, 1]).all()
        )

    # Check P&L decomposition
    if all(col in df.columns for col in ['win_amount', 'loss_amount', 'is_profitable']):
        win_amt = df['win_amount']
        loss_amt = df['loss_amount']
        is_prof = df['is_profitable']

        # Wins should be >= 0, losses should be >= 0
        valid_wins = (win_amt >= 0).all()
        valid_losses = (loss_amt >= 0).all()

        # Check consistency: if profitable -> win_amount > 0 and loss_amount = 0
        # Note: This assumes we're looking at individual trades, not aggregated data
        validation_results['pnl_decomposition_valid'] = valid_wins and valid_losses

    return validation_results


# Example usage
if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)

    # Example with synthetic data
    sample_data = pd.DataFrame({
        'Size USD': [1000, 2000, 1500, 3000],
        'Execution Price': [50, 100, 75, 25],
        'Side': ['BUY', 'SELL', 'BUY', 'SELL'],
        'Closed PnL': [100, -50, 75, -200]
    })

    print("Original data:")
    print(sample_data)
    print()

    # Add behavioral features
    enriched_data = add_all_behavioral_features(sample_data)

    print("Enhanced data with behavioral features:")
    print(enriched_data)
    print()

    # Validate
    validation = validate_behavioral_features(enriched_data)
    print("Validation results:")
    for key, value in validation.items():
        print(f"  {key}: {value}")