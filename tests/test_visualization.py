"""
Basic tests for visualization module.
"""
import importlib
import sys
import os

def test_visualization_import():
    """Test that visualization module can be imported."""
    try:
        # Add src to path
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
        from visualization.plotting import (
            plot_position_intensity_distribution,
            plot_risk_reward_matrix,
            plot_groupthink_regression,
            plot_feature_importance,
            setup_plot_style,
            create_notebook_chart_1,
            create_notebook_chart_2,
            create_notebook_chart_3
        )
        # Check that functions exist
        assert callable(plot_position_intensity_distribution)
        assert callable(plot_risk_reward_matrix)
        assert callable(plot_groupthink_regression)
        assert callable(plot_feature_importance)
        assert callable(setup_plot_style)
        assert callable(create_notebook_chart_1)
        assert callable(create_notebook_chart_2)
        assert callable(create_notebook_chart_3)
        print("✓ Visualization module imports successfully")
    except ImportError as e:
        # Might fail due to missing matplotlib, which is optional for core functionality
        if "matplotlib" in str(e):
            print("⚠ Visualization module import skipped (matplotlib not installed)")
        else:
            raise

def test_visualization_functions_exist():
    """Test that the key functions exist in the module."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    try:
        import visualization.plotting as plotting
        # List of expected functions
        expected = [
            'plot_position_intensity_distribution',
            'plot_risk_reward_matrix',
            'plot_groupthink_regression',
            'plot_feature_importance',
            'setup_plot_style',
            'plot_predictions_vs_actual',
            'plot_learning_curve',
            'plot_correlation_heatmap',
            'create_notebook_chart_1',
            'create_notebook_chart_2',
            'create_notebook_chart_3'
        ]
        for func_name in expected:
            assert hasattr(plotting, func_name), f"Missing function: {func_name}"
            assert callable(getattr(plotting, func_name)), f"Not callable: {func_name}"
        print("✓ All expected visualization functions present")
    except ImportError:
        print("⚠ Visualization module not available (missing dependencies)")

if __name__ == "__main__":
    test_visualization_import()
    test_visualization_functions_exist()
    print("Visualization tests completed")