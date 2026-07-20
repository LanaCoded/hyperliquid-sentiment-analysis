"""
Regression model module for Hyperliquid sentiment analysis.
Implements Random Forest Regressor for predicting continuous P&L.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    explained_variance_score, max_error
)
import joblib
import os

# Set up logging
logger = logging.getLogger(__name__)


class PnLRegressor:
    """
    Random Forest Regressor for predicting continuous profit and loss.

    Based on the notebook implementation:
    - Random Forest Regressor (max_depth=12, n_estimators=100)
    - Predicts Closed PnL (continuous dollar amount)
    - Features: value, prev_day_sentiment, sentiment_velocity, Size USD, position_intensity, is_long
    """

    def __init__(self,
                 n_estimators: int = 100,
                 max_depth: int = 12,
                 random_state: int = 42,
                 n_jobs: int = -1):
        """
        Initialize the P&L regressor.

        Args:
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of the tree
            random_state: Random seed for reproducibility
            n_jobs: Number of jobs to run in parallel
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = None
        self.feature_names = None
        self.is_trained = False

        # Initialize the model
        self._create_model()

    def _create_model(self) -> None:
        """Create the Random Forest Regressor instance."""
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        logger.info(f"Initialized RandomForestRegressor: {self.model}")

    def prepare_features(self,
                        df: pd.DataFrame,
                        feature_columns: Optional[list] = None) -> tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target variable for training/prediction.

        Args:
            df: Input DataFrame with engineered features
            feature_columns: List of feature column names to use (if None, use defaults)

        Returns:
            Tuple of (X, y) where X is features and y is target
        """
        df_copy = df.copy()

        # Default feature columns from the notebook
        if feature_columns is None:
            feature_columns = [
                'value',                    # Sentiment value
                'prev_day_sentiment',       # Previous day sentiment
                'sentiment_velocity',       # Sentiment change velocity
                'Size USD',                 # Trade size in USD
                'position_intensity',       # Size USD / Execution Price
                'is_long'                   # Directional indicator (1=long, 0=short)
            ]

        # Check that all required columns exist
        missing_cols = [col for col in feature_columns if col not in df_copy.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")

        # Extract features
        X = df_copy[feature_columns].copy()

        # Handle missing values
        X = X.fillna(0)  # Simple fill strategy; can be customized

        # Target variable: Continuous P&L
        if 'Closed PnL' not in df_copy.columns:
            raise ValueError("Required column 'Closed PnL' not found for regression target")
        y = df_copy['Closed PnL'].copy()

        self.feature_names = feature_columns
        logger.info(f"Prepared features: {len(feature_columns)} columns, {len(X)} samples")

        return X, y

    def fit(self,
            X: pd.DataFrame,
            y: pd.Series,
            validation_split: float = 0.2) -> Dict[str, Any]:
        """
        Train the Random Forest Regressor.

        Args:
            X: Feature matrix
            y: Target vector
            validation_split: Fraction of data to use for validation

        Returns:
            Dictionary with training metrics
        """
        # Store feature names if not already set
        if self.feature_names is None:
            self.feature_names = list(X.columns)

        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split,
            random_state=self.random_state
        )

        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Predict on training and validation sets
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        # Calculate metrics
        metrics = {
            'train_mae': mean_absolute_error(y_train, train_post),
            'val_mae': mean_absolute_error(y_val, val_pred),
            'train_mse': mean_squared_error(y_train, train_pred),
            'val_mse': mean_squared_error(y_val, val_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, train_pred)),
            'val_rmse': np.sqrt(mean_squared_error(y_val, val_pred)),
            'train_r2': r2_score(y_train, train_pred),
            'val_r2': r2_score(y_val, val_pred),
            'train_explained_variance': explained_variance_score(y_train, train_pred),
            'val_explained_variance': explained_variance_score(y_val, val_pred),
            'train_max_error': max_error(y_train, train_pred),
            'val_max_error': max_error(y_val, val_pred),
            'train_samples': len(X_train),
            'val_samples': len(X_val)
        }

        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
            metrics['feature_importance'] = feature_importance

        logger.info(f"Model trained. Training MAE: {metrics['train_mae']:.2f}, "
                   f"Validation MAE: {metrics['val_mae']:.2f}")
        logger.info(f"Training R²: {metrics['train_r2']:.3f}, "
                   f"Validation R²: {metrics['val_r2']:.3f}")

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make continuous predictions.

        Args:
            X: Feature matrix

        Returns:
            Array of predictions (continuous P&L values)
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")

        return self.model.predict(X)

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores.

        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained to get feature importance")

        if not hasattr(self.model, 'feature_importances_'):
            raise AttributeError("Model does not have feature importance attribute")

        return dict(zip(self.feature_names, self.model.feature_importances_))

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.

        Args:
            filepath: Path where to save the model
        """
        if not self.is_trained:
            raise RuntimeError("Cannot save untrained model")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)

        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs
        }

        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    @classmethod
    def load_model(cls, filepath: str) -> 'PnLRegressor':
        """
        Load a trained model from disk.

        Args:
            filepath: Path to the saved model

        Returns:
            Loaded PnLRegressor instance
        """
        model_data = joblib.load(filepath)

        # Create instance
        instance = cls(
            n_estimators=model_data['n_estimators'],
            max_depth=model_data['max_depth'],
            random_state=model_data['random_state'],
            n_jobs=model_data['n_jobs']
        )

        # Restore state
        instance.model = model_data['model']
        instance.feature_names = model_data['feature_names']
        instance.is_trained = True

        logger.info(f"Model loaded from {filepath}")
        return instance

    def cross_validate(self,
                      X: pd.DataFrame,
                      y: pd.Series,
                      cv: int = 5,
                      scoring: str = 'neg_mean_absolute_error') -> Dict[str, float]:
        """
        Perform cross-validation.

        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds
            scoring: Scoring metric for cross-validation

        Returns:
            Dictionary with cross-validation scores
        """
        if not self.is_trained:
            # Create a temporary model for CV
            temp_model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
                n_jobs=self.n_jobs
            )
        else:
            temp_model = self.model

        # Perform cross-validation
        cv_scores = cross_val_score(
            temp_model, X, y,
            cv=cv,
            scoring=scoring,
            n_jobs=self.n_jobs
        )

        # Convert negative MAE back to positive for interpretability
        if 'neg_mae' in scoring or 'neg_mean_absolute_error' in scoring:
            cv_scores = -cv_scores  # Convert to positive MAE

        cv_results = {
            f'cv_{scoring}_mean': cv_scores.mean(),
            f'cv_{scoring}_std': cv_scores.std(),
            'cv_scores': cv_scores.tolist()
        }

        # Add interpretable metric names
        if 'neg_mean_absolute_error' in scoring:
            cv_results['cv_mae_mean'] = cv_scores.mean()
            cv_results['cv_mae_std'] = cv_scores.std()

        logger.info(f"Cross-validation MAE: {-cv_scores.mean() if 'neg' in scoring else cv_scores.mean():.2f} "
                   f"(+/- {cv_scores.std() * 2:.2f})")

        return cv_results


def train_pnl_model(df: pd.DataFrame,
                   test_size: float = 0.2,
                   random_state: int = 42) -> tuple[PnLRegressor, Dict[str, Any]]:
    """
    Convenience function to train a P&L regressor.

    Args:
        df: DataFrame with features and target
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (trained_model, training_metrics)
    """
    # Initialize regressor
    regressor = PnLRegressor(random_state=random_state)

    # Prepare features
    X, y = regressor.prepare_features(df)

    # Train model
    metrics = regressor.fit(X, y, validation_split=test_size)

    return regressor, metrics


def predict_pnl(model: PnLRegressor,
               df: pd.DataFrame) -> np.ndarray:
    """
    Convenience function to make P&L predictions.

    Args:
        model: Trained PnLRegressor
        df: DataFrame with features

    Returns:
        Array of P&L predictions
    """
    X, _ = model.prepare_features(df)
    return model.predict(X)


# Example usage
if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)

    # Example with synthetic data
    print("Creating synthetic dataset for demonstration...")

    # Create sample data similar to what would be expected
    n_samples = 1000
    np.random.seed(42)  # For reproducibility

    # Generate realistic features
    sentiment_base = np.random.beta(2, 2, n_samples) * 100  # 0-100 range
    sentiment_lag = np.roll(sentiment_base, 1)  # Previous day
    sentiment_lag[0] = sentiment_base[0]  # First value
    sentiment_vel = np.diff(np.concatenate([[sentiment_base[0]], sentiment_base]))  # Daily change

    sample_data = pd.DataFrame({
        'value': sentiment_base,
        'prev_day_sentiment': sentiment_lag,
        'sentiment_velocity': sentiment_vel,
        'Size USD': np.random.lognormal(8, 1.5, n_samples),  # Log-normal for trade sizes
        'Execution Price': np.random.uniform(10, 1000, n_samples),
        'is_long': np.random.binomial(1, 0.5, n_samples)
    })

    # Calculate position intensity
    sample_data['position_intensity'] = np.where(
        sample_data['Execution Price'] > 0,
        sample_data['Size USD'] / sample_data['Execution Price'],
        0
    )

    # Create realistic P&L target based on features
    # Profitable trades tend to have:
    # - Positive sentiment momentum
    # - Reasonable position sizing
    # - Alignment with market direction (simplified)
    pnl_signal = (
        0.3 * (sample_data['sentiment_velocity'] / 10) +  # Momentum matters
        0.2 * np.where(sample_data['is_long'] == 1,
                      sample_data['sentiment_velocity'] / 10,
                     -sample_data['sentiment_velocity'] / 10) +  # Alignment bonus
        0.1 * (sample_data['value'] - 50) / 50 +  # Sentiment level (neutral at 50)
        0.1 * np.log1p(sample_data['Size USD']) / 10  # Size effect (diminishing returns)
    )

    # Add noise and scale to realistic P&L values (-$1000 to +$1000 range)
    sample_data['Closed PnL'] = pnl_signal * 500 + np.random.normal(0, 300, n_samples)

    print(f"Dataset shape: {sample_data.shape}")
    print(f"P&L statistics: mean=${sample_data['Closed PnL'].mean():.2f}, "
          f"std=${sample_data['Closed PnL'].std():.2f}")
    print(f"P&L range: [{sample_data['Closed PnL'].min():.2f}, {sample_data['Closed PnL'].max():.2f}]")
    print()

    # Train model
    print("Training P&L regressor...")
    regressor, metrics = train_pnl_model(sample_data, test_size=0.2)

    print("Training completed!")
    print(f"Training MAE: ${metrics['train_mae']:.2f}")
    print(f"Validation MAE: ${metrics['val_mae']:.2f}")
    print(f"Training R²: {metrics['train_r2']:.3f}")
    print(f"Validation R²: {metrics['val_r2']:.3f}")
    print()

    # Feature importance
    print("Feature importance:")
    importance = regressor.get_feature_importance()
    for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {imp:.3f}")
    print()

    # Make predictions
    predictions = predict_pnl(regressor, sample_data)
    print(f"Sample actual P&L:  {sample_data['Closed PnL'][:10].values}")
    print(f"Sample predicted P&L: {predictions[:10]}")
    print(f"Sample errors:      {sample_data['Closed PnL'][:10].values - predictions[:10]}")