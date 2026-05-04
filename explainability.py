"""
Model explainability module: SHAP plots, partial dependence, LIME.
"""

import numpy as np
import pandas as pd
import shap
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')


def get_explainer(model, X_background):
    """Create appropriate SHAP explainer based on model type."""
    try:
        if hasattr(model, 'feature_names_in_'):
            feature_names = list(model.feature_names_in_)
        else:
            feature_names = None

        model_name = type(model).__name__.lower()
        if any(x in model_name for x in ['xgb', 'lgbm', 'lgb', 'lightgbm', 'randomforest', 'gradientboosting', 'extratrees']):
            explainer = shap.TreeExplainer(model)
        elif any(x in model_name for x in ['ridge', 'lasso', 'linear']):
            explainer = shap.LinearExplainer(model, X_background)
        else:
            explainer = shap.KernelExplainer(model.predict, shap.sample(X_background, min(100, len(X_background))))
        return explainer
    except Exception:
        return shap.KernelExplainer(model.predict, shap.sample(X_background, min(100, len(X_background))))


def compute_shap_values(model, X_background, X_instance=None):
    """
    Compute SHAP values for background data and optionally a single instance.

    Returns:
        shap_values: array of SHAP values for background
        shap_values_single: SHAP values for single instance (if provided)
        explainer: the SHAP explainer object
    """
    explainer = get_explainer(model, X_background)
    shap_values = explainer.shap_values(X_background)

    shap_values_single = None
    if X_instance is not None:
        if isinstance(X_instance, pd.DataFrame):
            shap_values_single = explainer.shap_values(X_instance.iloc[0:1])
        else:
            shap_values_single = explainer.shap_values(X_instance.reshape(1, -1))

    return shap_values, shap_values_single, explainer


def shap_waterplot(shap_values, feature_names, instance_values=None, title="Feature Contribution"):
    """Create a matplotlib waterfall plot for a single prediction."""
    if instance_values is None:
        instance_values = {}

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=shap_values.base_values if hasattr(shap_values, 'base_values') else 0,
        data=instance_values if isinstance(instance_values, dict) else None,
        feature_names=feature_names
    )

    fig, ax = plt.subplots(figsize=(12, max(6, len(feature_names) * 0.4)))
    shap.plots.waterfall(explanation, show=False, max_display=min(20, len(feature_names)))
    plt.title(title, fontsize=14)
    plt.tight_layout()
    return fig


def shap_force_plot_matplotlib(shap_values, feature_names, instance_values=None, title="SHAP Force Plot"):
    """Create a matplotlib force plot for a single prediction."""
    if instance_values is None:
        instance_values = {}

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=shap_values.base_values if hasattr(shap_values, 'base_values') else 0,
        data=instance_values if isinstance(instance_values, dict) else None,
        feature_names=feature_names
    )

    fig, ax = plt.subplots(figsize=(20, 4))
    shap.plots.force(
        explanation.base_values,
        explanation.values,
        explanation.data,
        feature_names=feature_names,
        matplotlib=True,
        show=False,
        ax=ax
    )
    plt.title(title, fontsize=14)
    plt.tight_layout()
    return fig


def shap_summary_plot(shap_values, X_background, feature_names, title="SHAP Summary Plot"):
    """Create a SHAP summary beeswarm plot."""
    explanation = shap.Explanation(
        values=shap_values,
        data=X_background,
        feature_names=feature_names
    )

    fig, ax = plt.subplots(figsize=(12, max(6, len(feature_names) * 0.4)))
    shap.plots.beeswarm(explanation, show=False, max_display=min(20, len(feature_names)))
    plt.title(title, fontsize=14)
    plt.tight_layout()
    return fig


def shap_bar_plot(shap_values, feature_names, title="SHAP Feature Importance"):
    """Create a SHAP bar plot of mean absolute SHAP values."""
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    indices = np.argsort(mean_abs_shap)[::-1]

    sorted_names = [feature_names[i] for i in indices[:20]]
    sorted_values = [mean_abs_shap[i] for i in indices[:20]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sorted_values[::-1],
        y=sorted_names[::-1],
        orientation='h',
        marker_color='rgba(55, 128, 191, 0.7)',
        hovertemplate='Feature: %{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>'
    ))
    fig.update_layout(
        title=title,
        xaxis_title='Mean |SHAP value|',
        yaxis_title='Feature',
        height=max(400, len(sorted_names) * 30),
        margin=dict(l=150, r=20, t=50, b=50)
    )
    return fig


def plot_partial_dependence(model, X, feature_names, top_n=3, n_points=50):
    """Create interactive Plotly partial dependence plots for top features."""
    from sklearn.inspection import PartialDependenceDisplay

    shap_vals = None
    try:
        explainer = get_explainer(model, X)
        shap_vals = explainer.shap_values(X)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        top_indices = np.argsort(mean_abs)[::-1][:top_n]
    except Exception:
        top_indices = list(range(min(top_n, X.shape[1])))

    features = [[i] for i in top_indices if i < X.shape[1]]
    if len(features) == 0:
        return None

    fig = make_subplots(
        rows=len(features), cols=1,
        subplot_titles=[f'PDP: {feature_names[idx[0]]}' for idx in features],
        vertical_spacing=0.15
    )

    for row, feat_idx in enumerate(features, 1):
        idx = feat_idx[0]
        if idx >= len(feature_names):
            continue

        feature_name = feature_names[idx]
        feature_vals = X[:, idx]
        grid = np.linspace(feature_vals.min(), feature_vals.max(), n_points)

        pd_values = []
        for gv in grid:
            X_sample = X[:min(200, len(X))].copy()
            X_sample[:, idx] = gv
            pd_values.append(model.predict(X_sample).mean())

        fig.add_trace(
            go.Scatter(
                x=grid, y=pd_values,
                mode='lines',
                name=feature_name,
                line=dict(width=3, color=f'rgba({55 + row*40}, {128 + row*20}, {191}, 0.8)')
            ),
            row=row, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=feature_vals[:500],
                y=model.predict(X[:min(500, len(X))]),
                mode='markers',
                marker=dict(size=3, opacity=0.3, color='rgba(200, 50, 50, 0.4)'),
                name='Individual predictions',
                showlegend=(row == 1)
            ),
            row=row, col=1
        )

    fig.update_layout(
        height=max(300, len(features) * 250),
        showlegend=True,
        title_text='Partial Dependence Plots'
    )
    fig.update_xaxes(title_text='Feature Value')
    fig.update_yaxes(title_text='Partial Dependence')

    return fig
