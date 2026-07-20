"""
Unit tests for modeling modules.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import polars as pl
import tempfile
import os
from src.models.classification_model import (
    ProfitabilityClassifier,
    train_profitability_model,
    predict_profitability
)
from src.models.regression_model import (
    PnLRegressor,
    train_pnl_model,
    predict_pnl
)


def test_profitability_classifier():
    """Test the profitability classifier."""
    # Create simple test data
    df = pl.DataFrame({
        'value': [10, 20, 30, 40],
        'prev_day_sentiment': [10, 20, 30, 40],
        'sentiment_velocity': [0, 0, 0, 0],
        'Size USD': [1000, 2000, 3000, 4000],
        'position_intensity': [10, 10, 10, 10],
        'is_long': [1, 0, 1, 0],
        'is_profitable': [1, 0, 1, 0]
    })

    # Initialize classifier
    clf = ProfitabilityClassifier(n_estimators=10, max_depth=3, random_state=42)
    assert clf.model is not None
    assert not clf.is_trained

    # Prepare features
    X, y = clf.prepare_features(df)
    assert isinstance(X, pl.DataFrame)
    assert isinstance(y, pl.Series)
    assert X.shape[1] == 6
    assert y.shape[0] == 4

    # Train model
    metrics = clf.fit(X, y, validation_split=0.5)
    assert clf.is_trained
    assert 'train_accuracy' in metrics
    assert 'val_accuracy' in metrics
    assert 0 <= metrics['train_accuracy'] <= 1
    assert 0 <= metrics['val_accuracy'] <= 1

    # Test prediction
    preds = clf.predict(X)
    assert preds.shape[0] == X.shape[0]
    assert set(np.unique(preds)) <= {0, 1}

    # Test probability prediction
    probs = clf.predict_proba(X)
    assert probs.shape == (X.shape[0], 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    # Test feature importance
    importance = clf.get_feature_importance()
    assert len(importance) == 6
    assert all(v >= 0 for v in importance.values())
    assert abs(sum(importance.values()) - 1.0) < 1e-10

    # Test save and load
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
        clf.save_model(tmp.name)
        clf2 = ProfitabilityClassifier.load_model(tmp.name)
        preds2 = clf2.predict(X)
        assert np.array_equal(preds, preds2)
        probs2 = clf2.predict_proba(X)
        assert np.allclose(probs, probs2)
    try:
        os.unlink(tmp.name)
    except:
        pass


def test_train_profitability_model_convenience():
    """Test the convenience training function."""
    df = pl.DataFrame({
        'value': [10, 20, 30, 40, 50, 60],
        'prev_day_sentiment': [10, 20, 30, 40, 50, 60],
        'sentiment_velocity': [0, 0, 0, 0, 0, 0],
        'Size USD': [1000, 2000, 3000, 4000, 5000, 6000],
        'position_intensity': [10, 10, 10, 10, 10, 10],
        'is_long': [1, 0, 1, 0, 1, 0],
        'is_profitable': [1, 0, 1, 0, 1, 0]
    })
    clf, metrics = train_profitability_model(df, test_size=0.5, random_state=42)
    assert isinstance(clf, ProfitabilityClassifier)
    assert clf.is_trained
    assert 'train_accuracy' in metrics
    assert 'val_accuracy' in metrics


def test_pnl_regressor():
    """Test the P&L regressor."""
    df = pl.DataFrame({
        'value': [10, 20, 30, 40],
        'prev_day_sentiment': [10, 20, 30, 40],
        'sentiment_velocity': [0, 0, 0, 0],
        'Size USD': [1000, 2000, 3000, 4000],
        'position_intensity': [10, 10, 10, 10],
        'is_long': [1, 0, 1, 0],
        'Closed PnL': [100, -50, 200, -100]
    })

    # Initialize regressor
    reg = PnLRegressor(n_estimators=10, max_depth=3, random_state=42)
    assert reg.model is not None
    assert not reg.is_trained

    # Prepare features
    X, y = reg.prepare_features(df)
    assert isinstance(X, pl.DataFrame)
    assert isinstance(y, pl.Series)
    assert X.shape[1] == 6
    assert y.shape[0] == 4

    # Train model
    metrics = reg.fit(X, y, validation_split=0.5)
    assert reg.is_trained
    assert 'train_mae' in metrics
    assert 'val_mae' in metrics
    assert metrics['train_mae'] >= 0
    assert metrics['val_mae'] >= 0

    # Test prediction
    preds = reg.predict(X)
    assert preds.shape[0] == X.shape[0]

    # Test feature importance
    importance = reg.get_feature_importance()
    assert len(importance) == 6
    assert all(v >= 0 for v in importance.values())
    assert abs(sum(importance.values()) - 1.0) < 1e-10

    # Test save and load
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
        reg.save_model(tmp.name)
        reg2 = PnLRegressor.load_model(tmp.name)
        preds2 = reg2.predict(X)
        assert np.allclose(preds, preds2)
    try:
        os.unlink(tmp.name)
    except:
        pass


def test_train_pnl_model_convenience():
    """Test the convenience training function for regression."""
    df = pl.DataFrame({
        'value': [10, 20, 30, 40, 50, 60],
        'prev_day_sentiment': [10, 20, 30, 40, 50, 60],
        'sentiment_velocity': [0, 0, 0, 0, 0, 0],
        'Size USD': [1000, 2000, 3000, 4000, 5000, 6000],
        'position_intensity': [10, 10, 10, 10, 10, 10],
        'is_long': [1, 0, 1, 0, 1, 0],
        'Closed PnL': [100, -50, 200, -100, 300, -150]
    })
    reg, metrics = train_pnl_model(df, test_size=0.5, random_state=42)
    assert isinstance(reg, PnLRegressor)
    assert reg.is_trained
    assert 'train_mae' in metrics
    assert 'val_mae' in metrics


def test_prepare_features_handles_polars():
    """Test that prepare_features works with Polars DataFrame."""
    df = pl.DataFrame({
        'value': [10, 20],
        'prev_day_sentiment': [10, 20],
        'sentiment_velocity': [0, 0],
        'Size USD': [1000, 2000],
        'position_intensity': [10, 10],
        'is_long': [1, 0],
        'is_profitable': [1, 0],
        'Closed PnL': [100, -50]
    })
    clf = ProfitabilityClassifier()
    X, y = clf.prepare_features(df)
    assert isinstance(X, pl.DataFrame)
    assert isinstance(y, pl.Series)
    assert X.shape[1] == 6
    assert y.shape[0] == 2

    # Same for regressor
    reg = PnLRegressor()
    Xr, yr = reg.prepare_features(df)
    assert isinstance(Xr, pl.DataFrame)
    assert isinstance(yr, pl.Series)
    assert Xr.shape[1] == 6
    assert yr.shape[0] == 2


if __name__ == "__main__":
    # Run tests
    test_profitability_classifier()
    print("✓ test_profitability_classifier passed")
    test_train_profitability_model_convenience()
    print("✓ test_train_profitability_model_convenience passed")
    test_pnl_regressor()
    print("✓ test_pnl_regressor passed")
    test_train_pnl_model_convenience()
    print("✓ test_train_pnl_model_convenience passed")
    test_prepare_features_handles_polars()
    print("✓ test_prepare_features_handles_polars passed")
    print("All model tests passed!")