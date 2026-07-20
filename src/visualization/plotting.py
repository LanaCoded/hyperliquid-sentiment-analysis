"""
Visualization module for Hyperliquid sentiment analysis.
Contains reusable plotting functions for the analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Optional, List, Tuple, Union

# Set up logging
logger = logging.getLogger(__name__)

# Set default style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def setup_plot_style(style: str = "whitegrid",
                    figsize: Tuple[int, int] = (10, 6),
                    font_size: int = 10) -> None:
    """
    Set up plotting style parameters.

    Args:
        style: Seaborn style to use
        figsize: Default figure size (width, height)
        font_size: Base font size
    """
    sns.set_style(style)
    plt.rcParams['figure.figsize'] = figsize
    plt.rcParams['font.size'] = font_size
    logger.info(f"Plot style set: {style}, figsize: {figsize}, font_size: {font_size}")


def plot_position_intensity_distribution(df: pd.DataFrame,
                                        intensity_col: str = 'position_intensity',
                                        classification_col: str = 'classification',
                                        title: str = "Position Intensity Distribution",
                                        palette: str = "Blues_r",
                                        figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot position intensity distribution by market sentiment classification.

    Creates Chart 1 from the notebook: "Mean Position Intensity (Tokens Per Trade)
    vs. Market Sentiment Regimes"

    Args:
        df: DataFrame containing the data
        intensity_col: Column name for position intensity
        classification_col: Column name for market sentiment classification
        title: Plot title
        palette: Color palette to use
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    if intensity_col not in df.columns:
        raise ValueError(f"Column '{intensity_col}' not found in DataFrame")
    if classification_col not in df.columns:
        raise ValueError(f"Column '{classification_col}' not found in DataFrame")

    fig, ax = plt.subplots(figsize=figsize)

    sns.barplot(data=df, x=classification_col, y=intensity_col,
                estimator='mean', errorbar=None, palette=palette, ax=ax)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Position Intensity (Tokens Deployed)')
    ax.set_xlabel('Market Sentiment Classification')
    ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    return fig


def plot_risk_reward_matrix(df: pd.DataFrame,
                           pnl_col: str = 'Closed PnL',
                           classification_col: str = 'classification',
                           profit_col: str = 'is_profitable',
                           title: str = "Win vs. Loss Magnitude Breakdown",
                           figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot risk-reward matrix showing win/loss distributions.

    Creates Chart 2 from the notebook: "Win vs. Loss Magnitude Breakdown Across
    Sentiment Environments"

    Args:
        df: DataFrame containing the data
        pnl_col: Column name for profit and loss values
        classification_col: Column name for market sentiment classification
        profit_col: Column name indicating profitable trades
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    required_cols = [pnl_col, classification_col, profit_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    fig, ax = plt.subplots(figsize=figsize)

    # Filter out extreme outliers for better visualization (as in notebook)
    pnl_95 = df[(df[pnl_col] > df[pnl_col].quantile(0.02)) &
                (df[pnl_col] < df[pnl_col].quantile(0.98))].copy()

    sns.boxplot(data=pnl_95, x=classification_col, y=pnl_col,
                hue=profit_col, palette={True: 'g', False: 'r'}, ax=ax)

    ax.axhline(0, color='black', linestyle='--', alpha=0.6)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Closed PnL (USD Range)')
    ax.set_xlabel('Market Sentiment Classification')
    ax.legend(title='Trade Outcome', labels=['Loss', 'Win'])

    plt.tight_layout()
    return fig


def plot_groupthink_regression(df: pd.DataFrame,
                              sentiment_col: str = 'value',
                              long_ratio_col: str = 'is_long',
                              title: str = "Daily Long Ratio Expansion vs. Fear & Greed Score",
                              figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot systemic groupthink regression showing long ratio vs sentiment.

    Creates Chart 3 from the notebook: "Daily Long Ratio Expansion vs. Exact
    Fear & Greed Score"

    Args:
        df: DataFrame containing the data
        sentiment_col: Column name for sentiment values (0-100)
        long_ratio_col: Column name for long ratio (or binary is_long that will be averaged)
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    required_cols = [sentiment_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    fig, ax = plt.subplots(figsize=figsize)

    # If we have individual trade data, aggregate to daily long ratio
    if long_ratio_col in df.columns and df[long_ratio_col].dtype in ['int64', 'bool']:
        # Assume we need to compute daily average
        if 'clean_date' in df.columns:
            daily_data = df.groupby('clean_date').agg(
                avg_sentiment=(sentiment_col, 'mean'),
                avg_long_ratio=(long_ratio_col, 'mean')
            ).reset_index()
            x_col = 'avg_sentiment'
            y_col = 'avg_long_ratio'
        else:
            # Use the data as-is (already aggregated)
            x_col = sentiment_col
            y_col = long_ratio_col
    else:
        # Assume already aggregated or using continuous long ratio
        x_col = sentiment_col
        y_col = long_ratio_col if long_ratio_col in df.columns else 'is_long'

    # Check if we have the required columns after potential aggregation
    if x_col not in df.columns or y_col not in df.columns:
        # Fallback: create daily aggregation
        if 'clean_date' in df.columns:
            daily_data = df.groupby('clean_date').agg(
                avg_sentiment=(sentiment_col, 'mean'),
                avg_long_ratio=(long_ratio_col if long_ratio_col in df.columns else 'is_long', 'mean')
            ).reset_index()
            plot_data = daily_data
            x_col = 'avg_sentiment'
            y_col = 'avg_long_ratio'
        else:
            raise ValueError("Cannot create plot: missing required columns and no date column for aggregation")
    else:
        plot_data = df

    sns.regplot(data=plot_data, x=x_col, y=y_col,
                scatter_kws={'alpha': 0.5, 'color': '#4C72B0'},
                line_kws={'color': 'darkorange', 'linewidth': 2}, ax=ax)

    # Add reference line at 0.5 (balanced long/short)
    ax.axhline(0.5, color='grey', linestyle=':', alpha=0.7)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Daily Long Ratio % (0.5 = Balanced)')
    ax.set_xlabel('Fear & Greed Index Score (0 = Extreme Fear, 100 = Extreme Greed)')

    plt.tight_layout()
    return fig


def plot_feature_importance(feature_importance: dict,
                           title: str = "Feature Importance",
                           figsize: Tuple[int, int] = (10, 6),
                           palette: str = "viridis") -> plt.Figure:
    """
    Plot feature importance from tree-based models.

    Args:
        feature_importance: Dictionary mapping feature names to importance scores
        title: Plot title
        figsize: Figure size
        palette: Color palette for bars

    Returns:
        Matplotlib figure object
    """
    if not feature_importance:
        raise ValueError("Feature importance dictionary is empty")

    # Sort features by importance
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    features, importance = zip(*sorted_features)

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(range(len(features)), importance, color=plt.cm.get_cmap(palette)(np.linspace(0, 1, len(features))))

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Relative Importance')
    ax.set_xlabel('Features')
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels(features, rotation=45, ha='right')

    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, importance)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(importance)*0.01,
                f'{value:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    return fig


def plot_predictions_vs_actual(y_true: np.ndarray,
                              y_pred: np.ndarray,
                              title: str = "Predicted vs Actual Values",
                              figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    Plot predicted vs actual values for regression models.

    Args:
        y_true: Array of true values
        y_pred: Array of predicted values
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Scatter plot: Predicted vs Actual
    ax1 = axes[0, 0]
    ax1.scatter(y_true, y_pred, alpha=0.6, s=20)
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    ax1.set_xlabel('Actual Values')
    ax1.set_ylabel('Predicted Values')
    ax1.set_title('Predicted vs Actual')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Residuals plot
    ax2 = axes[0, 1]
    residuals = y_true - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.6, s=20)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel('Predicted Values')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residuals vs Predicted')
    ax2.grid(True, alpha=0.3)

    # Residual distribution
    ax3 = axes[1, 0]
    ax3.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Residuals')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Residual Distribution')
    ax3.axvline(x=0, color='r', linestyle='--', lw=2, label='Zero Error')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # QQ plot (approximate)
    ax4 = axes[1, 1]
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=ax4)
    ax4.set_title('Q-Q Plot (Normality)')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_learning_curve(train_sizes: np.ndarray,
                       train_scores: np.ndarray,
                       val_scores: np.ndarray,
                       title: str = "Learning Curve",
                       figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
    """
    Plot learning curve showing training and validation scores.

    Args:
        train_sizes: Array of training set sizes
        train_scores: Array of training scores
        val_scores: Array of validation scores
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Calculate mean and std for plotting
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    # Plot learning curves
    ax.plot(train_sizes, train_mean, 'o-', color='r', label='Training score')
    ax.plot(train_sizes, val_mean, 'o-', color='g', label='Validation score')

    # Plot confidence intervals
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.1, color='r')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.1, color='g')

    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('Score')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame,
                            columns: Optional[List[str]] = None,
                            title: str = "Feature Correlation Heatmap",
                            figsize: Tuple[int, int] = (12, 10),
                            cmap: str = "RdBu_r",
                            annot: bool = True) -> plt.Figure:
    """
    Plot correlation heatmap for features.

    Args:
        df: DataFrame containing the data
        columns: List of column names to include (if None, use all numeric columns)
        title: Plot title
        figsize: Figure size
        cmap: Colormap for the heatmap
        annot: Whether to annotate cells with correlation values

    Returns:
        Matplotlib figure object
    """
    # Select numeric columns
    if columns is None:
        numeric_df = df.select_dtypes(include=[np.number])
    else:
        # Check that all specified columns exist
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        numeric_df = df[columns].select_dtypes(include=[np.number])

    if numeric_df.empty:
        raise ValueError("No numeric columns found for correlation analysis")

    # Calculate correlation matrix
    corr_matrix = numeric_df.corr()

    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    sns.heatmap(corr_matrix,
                annot=annot,
                fmt='.2f',
                cmap=cmap,
                center=0,
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8},
                ax=ax)

    ax.set_title(title, fontsize=12, fontweight='bold')

    plt.tight_layout()
    return fig


# Convenience functions for the standard notebook charts
def create_notebook_chart_1(df: pd.DataFrame) -> plt.Figure:
    """
    Create Chart 1 from the notebook: Position Intensity Distribution.

    Equivalent to:
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df_merged, x='classification', y='Size USD', estimator='mean', errorbar=None)
    """
    return plot_position_intensity_distribution(
        df,
        intensity_col='position_intensity',
        classification_col='classification',
        title="Mean Position Intensity (Tokens Per Trade) vs. Market Sentiment Regimes",
        figsize=(8, 5)
    )


def create_notebook_chart_2(df: pd.DataFrame) -> plt.Figure:
    """
    Create Chart 2 from the notebook: Risk-Reward Matrix.

    Equivalent to:
    plt.figure(figsize=(10, 5))
    active_trades = df_merged[df_merged['Closed PnL'] != 0].copy()
    pnl_trimmed = active_trades[(active_trades['Closed PnL'] > active_trades['Closed PnL'].quantile(0.02)) &
                               (active_trades['Closed PnL'] < active_trades['Closed PnL'].quantile(0.98))]
    sns.boxplot(data=pnl_trimmed, x='classification', y='Closed PnL', hue='is_profitable', palette={True: 'g', False: 'r'})
    """
    return plot_risk_reward_matrix(
        df,
        pnl_col='Closed PnL',
        classification_col='classification',
        profit_col='is_profitable',
        title="Win vs. Loss Magnitude Breakdown Across Sentiment Environments",
        figsize=(10, 5)
    )


def create_notebook_chart_3(df: pd.DataFrame) -> plt.Figure:
    """
    Create Chart 3 from the notebook: Groupthink Regression.

    Equivalent to:
    plt.figure(figsize=(10, 5))
    daily_dynamics = df_merged.groupby(['clean_date', 'value'])['is_long'].mean().reset_index()
    sns.regplot(data=daily_dynamics, x='value', y='is_long', scatter_kws={'alpha':0.5, 'color':'#4C72B0'}, line_kws={'color':'darkorange', 'linewidth':2})
    """
    return plot_groupthink_regression(
        df,
        sentiment_col='value',
        long_ratio_col='is_long',
        title="Daily Long Ratio Expansion vs. Exact Fear & Greed Score",
        figsize=(10, 5)
    )


# Example usage
if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(level=logging.INFO)

    # Example with synthetic data
    print("Creating sample data for visualization demo...")

    np.random.seed(42)
    n_samples = 500

    # Create sample dataset similar to the notebook
    sample_data = pd.DataFrame({
        'classification': np.choice(['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'], n_samples),
        'position_intensity': np.random.lognormal(3, 1, n_samples),
        'Closed PnL': np.random.normal(50, 200, n_samples),
        'is_profitable': np.random.binomial(1, 0.4, n_samples),
        'value': np.random.uniform(0, 100, n_samples),
        'is_long': np.random.binomial(1, 0.5, n_samples),
        'clean_date': pd.date_range('2023-01-01', periods=n_samples, freq='4H')[:n_samples]
    })

    print(f"Created dataset with {len(sample_data)} rows")
    print(f"Columns: {list(sample_data.columns)}")
    print()

    # Create the three main charts
    try:
        print("Creating Chart 1: Position Intensity Distribution...")
        fig1 = create_notebook_chart_1(sample_data)
        print("Chart 1 created successfully!")

        print("Creating Chart 2: Risk-Reward Matrix...")
        fig2 = create_notebook_chart_2(sample_data)
        print("Chart 2 created successfully!")

        print("Creating Chart 3: Groupthink Regression...")
        fig3 = create_notebook_chart_3(sample_data)
        print("Chart 3 created successfully!")

        print("\nAll visualizations created successfully!")

    except Exception as e:
        print(f"Error creating visualizations: {e}")
        raise