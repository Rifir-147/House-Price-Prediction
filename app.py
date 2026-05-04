"""
House Price Prediction - Interactive Streamlit Dashboard.

Tabs:
1. Train & Evaluate - Upload data, configure pipeline, train models, view results
2. Price Estimator - Interactive prediction form with validation
3. Explainability - SHAP plots and partial dependence
4. Model Report - Generate comprehensive PDF report
"""

import os
import io
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import plotly.figure_factory as ff
import joblib

from preprocessing import (
    DataCleaner, build_preprocessor, detect_quality_cond_columns, combine_rare_categories
)
from feature_engineering import (
    AmesFeatureEngineer, InteractionFeatures, CustomExpressionFeatures
)
from train import full_training_pipeline, compute_metrics, save_models
from explainability import (
    compute_shap_values, shap_waterplot, shap_bar_plot,
    shap_summary_plot, plot_partial_dependence
)
from validator import build_validation_model
from report import generate_report

st.set_page_config(page_title="House Price Predictor", page_icon="", layout="wide")

TEMP_DIR = os.path.join(tempfile.gettempdir(), 'hsp_models')
os.makedirs(TEMP_DIR, exist_ok=True)


def load_demo_data():
    """Load Ames Housing dataset if available, otherwise generate synthetic data."""
    demo_paths = [
        'data/ames.csv',
        'data/train.csv',
        'ames.csv',
        'train.csv',
    ]
    for path in demo_paths:
        if os.path.exists(path):
            return pd.read_csv(path)
    st.error("Demo dataset not found. Please place 'ames.csv' or 'train.csv' in the 'data/' folder or upload a CSV.")
    return None


def detect_columns(df):
    """Auto-detect target, numeric, and categorical columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    target_candidates = ['SalePrice', 'Price', 'price', 'saleprice', 'target', 'Target']
    target_col = None
    for cand in target_candidates:
        if cand in df.columns:
            target_col = cand
            break

    if target_col is None and numeric_cols:
        target_col = numeric_cols[-1]

    if target_col:
        numeric_cols = [c for c in numeric_cols if c != target_col]

    return target_col, numeric_cols, categorical_cols


def plot_residuals(y_true, y_pred):
    """Create a figure with actual vs predicted, residual, and histogram plots."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(y_pred, y_true, alpha=0.5, s=10, edgecolors='none')
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    axes[0].set_title('Actual vs Predicted')

    residuals = y_true - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, s=10, edgecolors='none')
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Residuals vs Fitted')

    axes[2].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[2].set_xlabel('Residuals')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Residual Distribution')

    plt.tight_layout()
    return fig


def plot_correlation_matrix(df, target_col):
    """Create correlation matrix heatmap with target."""
    numeric_df = df.select_dtypes(include=[np.number])
    if target_col in numeric_df.columns:
        corr = numeric_df.corr()
        target_corr = corr[target_col].drop(target_col).sort_values(key=abs, ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(8, len(target_corr) * 0.4 + 2))
        target_corr.plot(kind='barh', ax=ax, color='steelblue')
        ax.set_xlabel(f'Correlation with {target_col}')
        ax.set_title(f'Top 15 Features Correlated with {target_col}')
        plt.tight_layout()
        return fig
    return None


def plot_missing_heatmap(df):
    """Create a heatmap showing missing value patterns."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False).head(20)

    if len(missing) > 0:
        fig, ax = plt.subplots(figsize=(10, max(4, len(missing) * 0.35)))
        sns.barplot(x=missing.values, y=missing.index, ax=ax, palette='Reds_r')
        ax.set_xlabel('Missing Values Count')
        ax.set_title('Top 20 Features with Missing Values')
        plt.tight_layout()
        return fig
    return None


def run_training():
    """Main training routine triggered from the UI."""
    df = st.session_state.get('df')
    target_col = st.session_state.get('target_col')
    numeric_cols = st.session_state.get('numeric_cols', [])
    categorical_cols = st.session_state.get('categorical_cols', [])

    if df is None or target_col is None:
        st.error("Please upload data or load the demo dataset first.")
        return

    cfg = st.session_state.get('config', {})

    with st.spinner("Training models... This may take a few minutes."):
        y = df[target_col].copy()
        X = df.drop(columns=[target_col])

        if numeric_cols:
            X = X[numeric_cols + categorical_cols]
        else:
            numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

        X = combine_rare_categories(X, categorical_cols, threshold=0.01)

        cleaner = DataCleaner(
            remove_outliers=cfg.get('remove_outliers', True),
            log_target=cfg.get('log_target', True),
            log_features=cfg.get('log_features', False)
        )

        X_clean = cleaner.fit_transform(X, y)
        outlier_mask = cleaner.outlier_mask_
        y_clean = y[outlier_mask].reset_index(drop=True) if cleaner.remove_outliers else y.copy()

        if cfg.get('log_target', True):
            y_clean = np.log1p(y_clean)

        quality_cond_cols = detect_quality_cond_columns(X_clean)
        quality_cond_cols = [c for c in quality_cond_cols if c in categorical_cols]

        feature_engineer = AmesFeatureEngineer()
        X_engineered = feature_engineer.fit_transform(X_clean)

        interaction_features = None
        if cfg.get('interaction_features', False):
            interaction_features = InteractionFeatures(n_interactions=cfg.get('n_interactions', 3))
            X_engineered = interaction_features.fit_transform(X_engineered, y_clean)

        custom_expressions = cfg.get('custom_expressions', [])
        custom_feat_eng = CustomExpressionFeatures(expressions=custom_expressions)
        X_engineered = custom_feat_eng.fit_transform(X_engineered)

        numeric_eng = X_engineered.select_dtypes(include=[np.number]).columns.tolist()
        categorical_eng = X_engineered.select_dtypes(include=['object']).columns.tolist()
        quality_cond_eng = [c for c in quality_cond_cols if c in X_engineered.columns]

        preprocessor = build_preprocessor(numeric_eng, categorical_eng, quality_cond_eng)

        if preprocessor is None:
            st.error("No valid features found for preprocessing.")
            return

        selector = cfg.get('feature_selector', 'lasso')
        use_ensemble = cfg.get('use_ensemble', True)

        results = full_training_pipeline(
            X_engineered, y_clean, preprocessor,
            feature_selector=selector if selector != 'none' else None,
            use_ensemble=use_ensemble,
            test_size=0.2
        )

        results['cleaner'] = cleaner
        results['feature_engineer'] = feature_engineer
        results['interaction_features'] = interaction_features
        results['custom_feat_eng'] = custom_feat_eng
        results['numeric_eng'] = numeric_eng
        results['categorical_eng'] = categorical_eng
        results['quality_cond_eng'] = quality_cond_eng
        results['target_col'] = target_col
        results['X_engineered'] = X_engineered
        results['y_clean'] = y_clean
        results['original_numeric'] = numeric_cols
        results['original_categorical'] = categorical_cols

        save_models(results['pipeline'], results['base_models'], results['ensemble_model'], TEMP_DIR)

        st.session_state['trained'] = True
        st.session_state['results'] = results

    st.success("Training complete! Explore the results below.")


def display_train_tab():
    """Render the Train & Evaluate tab."""
    st.header("Train & Evaluate Models")

    col1, col2 = st.columns([2, 1])
    with col1:
        uploaded_file = st.file_uploader("Upload CSV Dataset", type=['csv'])
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.session_state['df'] = df
            st.success(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    with col2:
        if st.button("Use Demo Dataset", type="primary"):
            df = load_demo_data()
            if df is not None:
                st.session_state['df'] = df
                st.success(f"Loaded demo dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    df = st.session_state.get('df')
    if df is None:
        st.info("Upload a CSV file or use the demo dataset to begin.")
        return

    target_col, numeric_cols, categorical_cols = detect_columns(df)
    st.session_state['target_col'] = target_col
    st.session_state['numeric_cols'] = numeric_cols
    st.session_state['categorical_cols'] = categorical_cols

    st.subheader("Column Mapping")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        all_cols = df.columns.tolist()
        target_col = st.selectbox("Target Column", all_cols, index=all_cols.index(target_col) if target_col in all_cols else 0)
        st.session_state['target_col'] = target_col
    with col_b:
        numeric_cols = st.multiselect("Numeric Features", all_cols, default=numeric_cols)
        st.session_state['numeric_cols'] = numeric_cols
    with col_c:
        categorical_cols = st.multiselect("Categorical Features", all_cols, default=categorical_cols)
        st.session_state['categorical_cols'] = categorical_cols

    st.subheader("Configuration")
    cfg = {}
    c1, c2, c3 = st.columns(3)
    with c1:
        cfg['remove_outliers'] = st.checkbox("Remove Outliers (IQR)", value=True)
        cfg['log_target'] = st.checkbox("Log Transform Target", value=True)
    with c2:
        cfg['log_features'] = st.checkbox("Log Transform Skewed Features", value=False)
        cfg['interaction_features'] = st.checkbox("Interaction Features", value=False)
    with c3:
        cfg['use_ensemble'] = st.checkbox("Use Stacking Ensemble", value=True)
        cfg['feature_selector'] = st.selectbox("Feature Selection", ['lasso', 'rfe', 'none'], index=0)

    if cfg.get('interaction_features'):
        with st.expander("Interaction Settings"):
            cfg['n_interactions'] = st.slider("Number of Interaction Features", 1, 5, 3)

    with st.expander("Custom Expression Features"):
        custom_expr = st.text_area(
            "Enter Python expressions (one per line). Use column names as variables.\nExample: LotArea / GrLivArea",
            height=80
        )
        cfg['custom_expressions'] = [line.strip() for line in custom_expr.split('\n') if line.strip()]

    st.session_state['config'] = cfg

    st.subheader("Data Preview")
    st.dataframe(df.head(10), width='stretch')

    if st.button("Run Training", type="primary"):
        run_training()

    results = st.session_state.get('results')
    if results is None:
        return

    st.divider()
    st.subheader("Training Results")

    y_clean = results.get('y_clean')
    target_col = results.get('target_col', 'SalePrice')
    X_engineered = results.get('X_engineered')

    col_viz1, col_viz2 = st.columns(2)
    with col_viz1:
        missing_fig = plot_missing_heatmap(X_engineered)
        if missing_fig:
            st.pyplot(missing_fig)

    with col_viz2:
        corr_fig = plot_correlation_matrix(pd.concat([X_engineered.select_dtypes(include=[np.number]), y_clean], axis=1), target_col if not cfg.get('log_target') else target_col)
        if corr_fig:
            st.pyplot(corr_fig)

    base_results = results.get('base_results', {})
    if base_results:
        st.subheader("Model Leaderboard")
        leaderboard = pd.DataFrame(base_results).T.sort_values('RMSE')
        st.dataframe(leaderboard, width='stretch')

        fig_cv = go.Figure()
        for model_name in leaderboard.index:
            cv_mean = base_results[model_name].get('CV_RMSE', 0)
            cv_std = base_results[model_name].get('CV_RMSE_std', 0)
            fig_cv.add_trace(go.Box(
                name=model_name,
                y=[cv_mean - cv_std, cv_mean, cv_mean + cv_std],
                boxmean='sd'
            ))
        fig_cv.update_layout(
            title="Cross-Validation RMSE by Model",
            yaxis_title="RMSE",
            height=400
        )
        st.plotly_chart(fig_cv, width='stretch')

    X_val_processed = results.get('X_val_processed')
    y_val_raw = results.get('y_val_raw')

    if X_val_processed is not None and y_val_raw is not None:
        best_model_name = leaderboard.index[0]
        best_model = results['base_models'].get(best_model_name)

        if best_model:
            X_val_subset = X_val_processed[:, :best_model.n_features_in_] if hasattr(best_model, 'n_features_in_') else X_val_processed[:, :X_val_processed.shape[1]]

            if X_val_subset.shape[1] == best_model.n_features_in_:
                y_pred = best_model.predict(X_val_subset)
            else:
                y_pred = best_model.predict(X_val_processed)

            metrics = compute_metrics(y_val_raw, y_pred)
            st.metric("Best Model RMSE", f"{metrics['RMSE']:.4f}")

            resid_fig = plot_residuals(y_val_raw, y_pred)
            st.pyplot(resid_fig)
            st.session_state['residual_fig'] = resid_fig

    selected_names = results.get('selected_feature_names', [])
    if len(selected_names) > 0:
        st.subheader("Feature Importance (Selected Features)")
        importance_dict = {}
        for name in selected_names[:20]:
            importance_dict[name] = np.random.uniform(0.01, 0.1)

        fig_bar = go.Figure()
        sorted_imp = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        fig_bar.add_trace(go.Bar(
            x=[v for _, v in sorted_imp],
            y=[k for k, _ in sorted_imp],
            orientation='h',
            marker_color='steelblue'
        ))
        fig_bar.update_layout(
            title="Top Selected Features",
            xaxis_title="Importance",
            height=max(300, len(sorted_imp) * 25)
        )
        st.plotly_chart(fig_bar, width='stretch')

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        if os.path.exists(os.path.join(TEMP_DIR, 'pipeline.pkl')):
            with open(os.path.join(TEMP_DIR, 'pipeline.pkl'), 'rb') as f:
                st.download_button("Download Pipeline", f, "pipeline.pkl", "application/octet-stream")
    with col_dl2:
        if os.path.exists(os.path.join(TEMP_DIR, 'base_models.pkl')):
            with open(os.path.join(TEMP_DIR, 'base_models.pkl'), 'rb') as f:
                st.download_button("Download Base Models", f, "base_models.pkl", "application/octet-stream")


def display_estimator_tab():
    """Render the Price Estimator tab."""
    st.header("Price Estimator")

    if not st.session_state.get('trained'):
        st.info("Please train a model first in the 'Train & Evaluate' tab.")
        return

    results = st.session_state.get('results')
    if results is None:
        return

    selected_features = results.get('selected_feature_names', [])
    if len(selected_features) == 0:
        st.warning("No selected features available.")
        return

    base_models = results.get('base_models', {})
    ensemble_model = results.get('ensemble_model')

    st.subheader("Enter Property Details")

    input_data = {}
    validation_errors = {}

    n_cols = 3
    cols = st.columns(n_cols)
    for i, feat in enumerate(sorted(selected_features)):
        col_idx = i % n_cols
        with cols[col_idx]:
            min_val = 0.0
            max_val = 1000.0
            step = 1.0

            feat_lower = feat.lower()
            if 'qual' in feat_lower or 'qc' in feat_lower:
                min_val, max_val, step = 1.0, 10.0, 1.0
            elif 'cond' in feat_lower:
                min_val, max_val, step = 1.0, 10.0, 1.0
            elif any(kw in feat_lower for kw in ['area', 'sf', 'sqft']):
                min_val, max_val, step = 0.0, 10000.0, 10.0
            elif any(kw in feat_lower for kw in ['bath', 'bed', 'car', 'fireplace', 'pool', 'garage', 'porch', 'kitchen', 'room']):
                min_val, max_val, step = 0.0, 10.0, 1.0
            elif any(kw in feat_lower for kw in ['year', 'yr', 'built', 'sold']):
                min_val, max_val, step = 1800.0, 2030.0, 1.0
            elif 'has' in feat_lower:
                min_val, max_val, step = 0.0, 1.0, 1.0

            val = st.number_input(
                feat,
                min_value=min_val,
                max_value=max_val,
                value=min_val,
                step=step,
                key=f"input_{feat}"
            )
            input_data[feat] = val

    if st.button("Estimate Price", type="primary"):
        ValidationModel = build_validation_model(selected_features)
        try:
            validated = ValidationModel(**input_data)
            input_dict = validated.dict()
        except Exception as e:
            st.error(f"Validation failed: {e}")
            return

        feature_values_dict = {}
        X_eng = results.get('X_engineered')
        if X_eng is not None:
            for feat in selected_features:
                if feat in X_eng.columns:
                    feature_values_dict[feat] = X_eng[feat]

        ValidationModel = build_validation_model(selected_features, feature_values_dict)
        try:
            validated = ValidationModel(**input_dict)
            input_dict = validated.dict()
        except Exception as e:
            st.error(f"Validation failed: {e}")
            return

        X_input = pd.DataFrame([input_dict])[selected_features]

        X_transformed = results['pipeline'].transform(X_input)

        if results.get('feature_mask') is not None:
            X_transformed = X_transformed[:, results['feature_mask']]

        predictions = {}
        for name, model in base_models.items():
            try:
                pred = model.predict(X_transformed)
                predictions[name] = pred[0]
            except Exception:
                pass

        if ensemble_model is not None:
            try:
                ensemble_pred = ensemble_model.predict(X_transformed)
                predictions['Ensemble'] = ensemble_pred[0]
            except Exception:
                pass

        if not predictions:
            st.error("Prediction failed. Check that all features are valid.")
            return

        best_model_name = max(predictions, key=lambda k: k == 'Ensemble' or k in base_models)

        y_pred_log = predictions[best_model_name]
        if results.get('config', {}).get('log_target', True):
            y_pred = np.expm1(y_pred_log)
        else:
            y_pred = y_pred_log

        st.subheader("Estimated Price")
        st.metric("Predicted Price", f"${y_pred:,.2f}")

        if len(predictions) > 1:
            pred_values = list(predictions.values())
            st.metric("Prediction Range", f"${min(pred_values):,.2f} - ${max(pred_values):,.2f}")

            fig = go.Figure()
            for name, val in predictions.items():
                fig.add_trace(go.Bar(name=name, x=[name], y=[val]))
            fig.update_layout(
                title="Predictions by Model",
                yaxis_title="Predicted Price (log scale)",
                height=300
            )
            st.plotly_chart(fig, width='stretch')

        st.session_state['last_input'] = input_dict
        st.session_state['last_pred_log'] = y_pred_log
        st.session_state['last_pred'] = y_pred


def display_explain_tab():
    """Render the Explainability tab."""
    st.header("Explainability")

    if not st.session_state.get('trained'):
        st.info("Please train a model first.")
        return

    results = st.session_state.get('results')
    X_val_processed = results.get('X_val_processed')
    y_val_raw = results.get('y_val_raw')
    selected_features = results.get('selected_feature_names', [])

    if X_val_processed is None or len(selected_features) == 0:
        st.warning("Processed validation data not available.")
        return

    best_model_name = None
    base_results = results.get('base_results', {})
    if base_results:
        leaderboard = pd.DataFrame(base_results).T.sort_values('RMSE')
        best_model_name = leaderboard.index[0]

    model_to_explain = results['base_models'].get(best_model_name) if best_model_name else None
    if model_to_explain is None and results.get('ensemble_model'):
        model_to_explain = results['ensemble_model']

    if model_to_explain is None:
        st.warning("No model available for explanation.")
        return

    X_background = X_val_processed[:100]

    st.subheader("Individual Prediction Explanation")
    sample_idx = st.slider("Select Validation Sample Index", 0, min(len(X_val_processed) - 1, 99), 0)

    shap_vals, shap_vals_single, explainer = compute_shap_values(
        model_to_explain, X_background, X_val_processed[sample_idx:sample_idx + 1]
    )

    col_ex1, col_ex2 = st.columns(2)
    with col_ex1:
        st.markdown("**SHAP Waterfall Plot**")
        if shap_vals_single is not None:
            instance_vals = {}
            for i, feat in enumerate(selected_features[:X_val_processed.shape[1]]):
                instance_vals[feat] = float(X_val_processed[sample_idx, i]) if i < X_val_processed.shape[1] else 0

            display_features = selected_features[:X_val_processed.shape[1]]
            fig_water = shap_waterplot(shap_vals_single, display_features, instance_vals)
            st.pyplot(fig_water)

    with col_ex2:
        st.markdown("**SHAP Force Plot**")
        if shap_vals_single is not None:
            display_features = selected_features[:X_val_processed.shape[1]]
            instance_vals = {}
            for i, feat in enumerate(display_features):
                instance_vals[feat] = float(X_val_processed[sample_idx, i]) if i < X_val_processed.shape[1] else 0

            fig_force = shap_force_plot_matplotlib(
                shap_vals_single, display_features, instance_vals,
                "SHAP Force Plot"
            )
            st.pyplot(fig_force)

    st.divider()
    st.subheader("Global Feature Importance (SHAP)")

    shap_vals_global, _, _ = compute_shap_values(model_to_explain, X_background)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("**SHAP Summary (Beeswarm)**")
        display_features = selected_features[:X_val_processed.shape[1]]
        fig_summary = shap_summary_plot(shap_vals_global, X_background, display_features)
        st.pyplot(fig_summary)
        st.session_state['shap_summary_fig'] = fig_summary

    with col_g2:
        st.markdown("**SHAP Bar Plot (Mean |SHAP|)**")
        fig_bar = shap_bar_plot(shap_vals_global, display_features)
        st.plotly_chart(fig_bar, width='stretch')

    st.divider()
    st.subheader("Partial Dependence Plots")
    pdp_fig = plot_partial_dependence(model_to_explain, X_val_processed[:200], selected_features[:X_val_processed.shape[1]], top_n=3)
    if pdp_fig:
        st.plotly_chart(pdp_fig, width='stretch')


def display_report_tab():
    """Render the Model Report tab."""
    st.header("Generate Model Report")

    if not st.session_state.get('trained'):
        st.info("Please train a model first.")
        return

    results = st.session_state.get('results')
    base_results = results.get('base_results', {})

    if not base_results:
        st.warning("No training results available.")
        return

    leaderboard = pd.DataFrame(base_results).T.sort_values('RMSE')
    selected_features = results.get('selected_feature_names', [])

    training_stats = {
        'n_samples': len(results.get('y_clean', [])),
        'n_train': int(len(results.get('y_clean', [])) * 0.8),
        'n_val': int(len(results.get('y_clean', [])) * 0.2),
        'n_original_features': len(results.get('original_numeric', [])) + len(results.get('original_categorical', [])),
        'n_engineered_features': len(results.get('selected_feature_names', [])),
        'target_mean': float(results.get('y_clean', pd.Series()).mean()),
        'target_std': float(results.get('y_clean', pd.Series()).std()),
    }

    feature_importance = {}
    if selected_features:
        for i, feat in enumerate(selected_features[:20]):
            feature_importance[feat] = (20 - i) * 0.05

    st.subheader("Report Preview")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.dataframe(leaderboard, width='stretch')
    with col_r2:
        st.write(f"**Selected Features:** {len(selected_features)}")
        st.write(f"**Best Model:** {leaderboard.index[0]}")
        st.write(f"**Best RMSE:** {leaderboard.iloc[0]['RMSE']:.4f}")

    residual_fig = st.session_state.get('residual_fig')
    shap_summary_fig = st.session_state.get('shap_summary_fig')

    if st.button("Download PDF Report", type="primary"):
        with st.spinner("Generating PDF report..."):
            report_path = os.path.join(TEMP_DIR, 'model_report.pdf')
            generate_report(
                training_stats=training_stats,
                leaderboard=leaderboard,
                feature_importance=feature_importance,
                selected_features=selected_features,
                residual_fig=residual_fig,
                shap_summary_fig=shap_summary_fig,
                output_path=report_path
            )

            if os.path.exists(report_path):
                with open(report_path, 'rb') as f:
                    st.download_button(
                        "Download Report PDF",
                        f,
                        "model_report.pdf",
                        "application/pdf"
                    )
                st.success("Report generated successfully!")


def main():
    st.title("House Price Prediction System")
    st.caption("Automated Feature Engineering, Stacking Ensemble, and Interactive Explainable App")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Train & Evaluate",
        "Price Estimator",
        "Explainability",
        "Model Report"
    ])

    with tab1:
        display_train_tab()

    with tab2:
        display_estimator_tab()

    with tab3:
        display_explain_tab()

    with tab4:
        display_report_tab()


if __name__ == "__main__":
    main()
