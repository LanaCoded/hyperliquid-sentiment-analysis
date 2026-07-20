"""
Classification model module for Hyperliquid sentiment analysis.
Implements Random Forest Classifier for predicting trade profitability.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any, Optional
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_fscore_support, accuracy_score
)
import joblib
import os

# Set up logging
logger = logging.getLogger(__name__)


class ProfitabilityClassifier:
    """
    Random Forest Classifier for predicting trade profitability.

    Based on the notebook implementation:
    - Random Forest Classifier (max_depth=10, n_estimators=100)
    - Predicts is_profitable (binary: 1=profitable, 0=not profitable)
    - Features: value, prev_day_sentiment, sentiment_velocity, Size USD, position_intensity, is_long
    """

    def __init__(self,
                 n_estimators: int = 100,
                 max_depth: int = 10,
                 random_state: int = 42,
                 n_jobs: int = -1):
        """
        Initialize the profitability classifier.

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
        """Create the Random Forest Classifier instance."""
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            class_weight='balanced'  # Handle class imbalance
        )
        logger.info(f"Initialized RandomForestClassifier: {self.model}")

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

        # Target variable: is_profitable
        if 'is_profitable' not in df_copy.columns:
            if 'Closed PnL' in df_copy.columns:
                y = (df_copy['Closed PnL'] > 0).astype(int)
                logger.info("Created target variable 'is_profitable' from 'Closed PnL' > 0")
            else:
                raise ValueError("Neither 'is_profitable' nor 'Closed PnL' column found")
        else:
            y = df_copy['is_profitable'].copy()

        self.feature_names = feature_columns
        logger.info(f"Prepared features: {len(feature_columns)} columns, {len(X)} samples")

        return X, y

    def fit(self,
            X: pd.DataFrame,
            y: pd.Series,
            validation_split: float = 0.2,
            stratify: bool = True) -> Dict[str, Any]:
        """
        Train the Random Forest Classifier.

        Args:
            X: Feature matrix
            y: Target vector
            validation_split: Fraction of data to use for validation
            stratify: Whether to use stratified sampling for train/test split

        Returns:
            Dictionary with training metrics
        """
        # Store feature names if not already set
        if self.feature_names is None:
            self.feature_names = list(X.columns)

        # Split data
        if stratify:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split,
                random_state=self.random_state, stratify=y
            )
        else:
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=validation_split,
                random_state=self.random_state
            )

        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Evaluate on training and validation sets
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)

        train_prob = self.model.predict_proba(X_train)[:, 1]
        val_prob = self.model.predict_proba(X_val)[:, 1]

        # Calculate metrics
        metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'val_accuracy': accuracy_score(y_val, val_pred),
            'train_precision': precision_recall_fscore_support(y_train, train_pred, average='weighted')[0],
            'val_precision': precision_recall_fscore_support(y_val, val_pred, average='weighted')[0],
            'train_recall': precision_recall_fscore_support(y_train, train_pred, average='weighted')[1],
            'val_recall': precision_recall_fscore_support(y_val, val_pred, average='weighted')[1],
            'train_f1': precision_recall_fscore_support(y_train, train_pred, average='weighted')[2],
            'val_f1': precision_recall_fscore_support(y_val, val_pred, average='weighted')[2],
            'train_roc_auc': roc_auc_score(y_train, train_prob) if len(set(y_train)) > 1 else 0.5,
            'val_roc_auc': roc_auc_score(y_val, val_prob) if len(set(y_val)) > 1 else 0.5,
            'train_samples': len(X_train),
            'val_samples': len(X_val)
        }

        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = dict(zip(self.feature_names, self.model.feature_importances_))
            metrics['feature_importance'] = feature_importance

        logger.info(f"Model trained. Train accuracy: {metrics['train_accuracy']:.3f}, "
                   f"Validation accuracy: {metrics['val_accuracy']:.3f}")

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make binary predictions.

        Args:
            X: Feature matrix

        Returns:
            Array of predictions (0 or 1)
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")

        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix

        Returns:
            Array of shape (n_samples, 2) with probabilities for [class 0, class 1]
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions")

        return self.model.predict_proba(X)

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
    def load_model(cls, filepath: str) -> 'ProfitabilityClassifier':
        """
        Load a trained model from disk.

        Args:
            filepath: Path to the saved model

        Returns:
            Loaded ProfitabilityClassifier instance
        """
        model_data = joblib.load(filepath)

        # Create instance
        instance = cls(
            n_epis=model_data['n_estimators'],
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
                      cv: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation.

        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds

        Returns:
            Dictionary with cross-validation scores
        """
        if not self.is_trained:
            # Create a temporary model for CV
            temp_model = RandomForestClassifier(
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
            scoring='accuracy',
            n_jobs=self.n_jobs
        )

        cv_results = {
            'cv_accuracy_mean': cv_scores.mean(),
            'cv_accuracy_std': cv_scores.std(),
            'cv_scores': cv_scores.tolist()
        }

        logger.info(f"Cross-validation accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

        return cv_results


def train_profitability_model(df: pd.DataFrame,
                             test_size: float = 0.2,
                             random_state: int = 42) -> tuple[ProfitabilityClassifier, Dict[str, Any]]:
    """
    Convenience function to train a profitability classifier.

    Args:
        df: DataFrame with features and target
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (trained_model, training_metrics)
    """
    # Initialize classifier
    classifier = ProfitabilityClassifier(random_state=random_state)

    # Prepare features
    X, y = classifier.prepare_features(df)

    # Train model
    metrics = classifier.fit(X, y, validation_split=test_size)

    return classifier, metrics


def predict_profitability(model: ProfitabilityClassifier,
                         df: pd.DataFrame) -> np.ndarray:
    """
    Convenience function to make profitability predictions.

    Args:
        model: Trained ProfitabilityClassifier
        df: DataFrame with features

    Returns:
        Array of predictions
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
    sample_data = pd.DataFrame({
        'value': np.random.uniform(0, 100, n_samples),
        'prev_day_sentiment': np.random.uniform(0, 100, n_samples),
        'sentiment_velocity': np.random.normal(0, 5, n_samples),
        'Size USD': np.random.lognormal(8, 1.5, n_samples),  # Log-normal for trade sizes
        'Execution Price': np.random.uniform(10, 1000, n_samples),
        'is_long': np.random.binomial(1, 0.5, n_samples)
    })

    # Create target variable (somewhat realistic relationship)
    # Higher position size + positive sentiment + long bias -> more likely profitable
    profit_score = (
        0.3 * (sample_data['position_intensity'] / sample_data['position_inensity'].max()) +
        0.2 * (sample_data['value'] / 100) +
        0.2 * (sample_data['sentiment_velocity'] / 10 + 0.5) +
        0.1 * sample_data['is_long'] -
        0.1 * (sample_data['Size USD'] / sample_data['Size USD'].max())
    )
    # Add noise and convert to binary
    sample_data['is_profitable'] = (profit_score + np.random.normal(0, 0.3, n_samples) > 0.5).astype(int)

    print(f"Dataset shape: {sample_data.shape}")
    print(f"Profitability rate: {sample_data['is_profitable'].mean():.1%}")
    print()

    # Train model
    print("Training profitability classifier...")
    classifier, metrics = train_profitability_model(sample_data, test_size=0.2)

    print("Training completed!")
    print(f"Train accuracy: {metrics['train_accuracy']:.3f}")
    print(f"Validation accuracy: {metrics['val_accuracy']:.3f}")
    print(f"Validation ROC-AUC: {metrics['val_roc_auc']:.3f}")
    print()

    # Feature importance
    print("Feature importance:")
    importance = classifier.get_feature_importance()
    for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feat}: {imp:.3f}")
    print()

    # Make predictions
    predictions = predict_profitability(classifier, sample_data)
    probabilities = classifier.predict_proba(
        classifier.prepare_features(sample_data)[0]
    )[:, 1]

    print(f"Sample predictions: {predictions[:10]}")
    print(f"Sample probabilities: {probabilities[:10]}")