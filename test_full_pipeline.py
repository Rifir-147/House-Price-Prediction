"""
End-to-end test that exercises every step of the pipeline:
1. Collect data
2. Preprocess
3. Feature engineering
4. Train models
5. Evaluate
6. Tune
"""

import os
import sys
import numpy as np
import pandas as pd

print("=" * 60)
print("HOUSE PRICE PREDICTION - END-TO-END VERIFICATION")
print("=" * 60)

errors = []

# ============================================================
# STEP 1: COLLECT DATA
# ============================================================
print("\n[STEP 1] Collect Data")
try:
    csv_path = os.path.join(os.path.dirname(__file__), 'data', 'ames.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    df = pd.read_csv(csv_path)
    assert 'SalePrice' in df.columns, "Missing target column 'SalePrice'"
    assert len(df) >= 100, f"Dataset too small: {len(df)} rows"
    print(f"  Loaded: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"  Target: SalePrice (range: ${df['SalePrice'].min():,} - ${df['SalePrice'].max():,})")
    print(f"  Numeric cols: {len(df.select_dtypes(include=['number']).columns)}")
    print(f"  Categorical cols: {len(df.select_dtypes(include=['object']).columns)}")
    print("  [PASS] Data collection OK")
except Exception as e:
    errors.append(f"STEP 1 FAILED: {e}")
    print(f"  [FAIL] {e}")
    sys.exit(1)

# ============================================================
# STEP 2: PREPROCESS
# ============================================================
print("\n[STEP 2] Preprocess")
try:
    from preprocessing import DataCleaner, build_preprocessor, detect_quality_cond_columns, combine_rare_categories

    target_col = 'SalePrice'
    y = df[target_col].copy()
    X = df.drop(columns=[target_col])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()

    X = combine_rare_categories(X, categorical_cols, threshold=0.01)
    print(f"  Rare categories combined")

    cleaner = DataCleaner(remove_outliers=True, log_target=True, log_features=False)
    X_clean = cleaner.fit_transform(X, y)
    outlier_mask = cleaner.outlier_mask_
    y_clean = y[outlier_mask].reset_index(drop=True)
    y_clean = np.log1p(y_clean)
    print(f"  Outliers removed: {(~outlier_mask).sum()} rows dropped")
    print(f"  Remaining: {len(X_clean)} rows")

    quality_cond_cols = detect_quality_cond_columns(X_clean)
    quality_cond_cols = [c for c in quality_cond_cols if c in categorical_cols]
    print(f"  Quality/Condition columns detected: {len(quality_cond_cols)}")

    preprocessor = build_preprocessor(numeric_cols, categorical_cols, quality_cond_cols)
    assert preprocessor is not None, "Preprocessor is None"
    print(f"  ColumnTransformer built: {len(preprocessor.transformers)} transformers")
    print("  [PASS] Preprocessing OK")
except Exception as e:
    errors.append(f"STEP 2 FAILED: {e}")
    print(f"  [FAIL] {e}")

# ============================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================
print("\n[STEP 3] Feature Engineering")
try:
    from feature_engineering import AmesFeatureEngineer, InteractionFeatures, CustomExpressionFeatures, SkewnessTransform

    fe = AmesFeatureEngineer()
    X_eng = fe.fit_transform(X_clean)
    new_features = fe.created_features_
    print(f"  Domain features created: {new_features}")

    itf = InteractionFeatures(n_interactions=3)
    X_eng = itf.fit_transform(X_eng, y_clean)
    print(f"  Interaction pairs: {itf.interaction_pairs_}")

    cef = CustomExpressionFeatures(expressions=['LotArea / 1000'])
    X_eng = cef.fit_transform(X_eng)
    print(f"  Custom expressions created: {cef.created_features_}")

    st_obj = SkewnessTransform(threshold=1.0)
    st_obj.fit(X_eng.select_dtypes(include=[np.number]))
    print(f"  Skewed columns for log transform: {st_obj.skewed_cols_}")

    numeric_eng = X_eng.select_dtypes(include=[np.number]).columns.tolist()
    categorical_eng = X_eng.select_dtypes(include=['object']).columns.tolist()
    quality_cond_eng = [c for c in quality_cond_cols if c in X_eng.columns]

    preprocessor = build_preprocessor(numeric_eng, categorical_eng, quality_cond_eng)
    X_processed = preprocessor.fit_transform(X_eng)
    print(f"  Preprocessed shape: {X_processed.shape}")
    feature_names = preprocessor.get_feature_names_out()
    print(f"  Output feature names: {len(feature_names)}")
    print("  [PASS] Feature engineering OK")
except Exception as e:
    errors.append(f"STEP 3 FAILED: {e}")
    print(f"  [FAIL] {e}")

# ============================================================
# STEP 4 & 6: TRAIN MODELS + TUNE
# ============================================================
print("\n[STEP 4] Train Models + [STEP 6] Tune")
try:
    from train import full_training_pipeline, compute_metrics, select_features

    results = full_training_pipeline(
        X_eng, y_clean, preprocessor,
        feature_selector='lasso',
        use_ensemble=True,
        test_size=0.2
    )

    base_models = results['base_models']
    print(f"  Base models trained: {list(base_models.keys())}")

    ensemble = results['ensemble_model']
    if ensemble is not None:
        print(f"  Stacking ensemble built: {type(ensemble).__name__}")

    selected = results['selected_feature_names']
    print(f"  Features selected by LassoCV: {len(selected)}")

    print("  [PASS] Model training + tuning OK")
except Exception as e:
    errors.append(f"STEP 4/6 FAILED: {e}")
    import traceback
    traceback.print_exc()
    print(f"  [FAIL] {e}")

# ============================================================
# STEP 5: EVALUATE
# ============================================================
print("\n[STEP 5] Evaluate")
try:
    from train import compute_metrics

    base_results = results['base_results']
    leaderboard = pd.DataFrame(base_results).T.sort_values('RMSE')
    print(f"\n  Leaderboard (sorted by RMSE):")
    for model_name, row in leaderboard.iterrows():
        print(f"    {model_name:20s}  RMSE={row['RMSE']:.4f}  MAE={row['MAE']:.4f}  R2={row['R2']:.4f}  RMSLE={row['RMSLE']:.4f}")

    X_val = results['X_val_processed']
    y_val = results['y_val_raw']
    best_model_name = leaderboard.index[0]
    best_model = base_models[best_model_name]

    X_val_pred = X_val[:, :best_model.n_features_in_] if X_val.shape[1] > best_model.n_features_in_ else X_val
    y_pred = best_model.predict(X_val_pred)
    metrics = compute_metrics(y_val, y_pred)
    print(f"\n  Best model ({best_model_name}) on validation set:")
    print(f"    RMSE:  {metrics['RMSE']:.4f}")
    print(f"    MAE:   {metrics['MAE']:.4f}")
    print(f"    R2:    {metrics['R2']:.4f}")
    print(f"    RMSLE: {metrics['RMSLE']:.4f}")

    print("  [PASS] Evaluation OK")
except Exception as e:
    errors.append(f"STEP 5 FAILED: {e}")
    import traceback
    traceback.print_exc()
    print(f"  [FAIL] {e}")

# ============================================================
# VERIFY PREDICTION PIPELINE
# ============================================================
print("\n[EXTRA] Prediction Pipeline (new input -> prediction)")
try:
    pipeline = results['pipeline']
    sample = X_eng.iloc[0:1]
    transformed = pipeline.transform(sample)
    pred = best_model.predict(transformed)
    predicted_price = np.expm1(pred[0])
    print(f"  Single prediction: ${predicted_price:,.2f}")
    print("  [PASS] Prediction pipeline OK")
except Exception as e:
    errors.append(f"PREDICTION PIPELINE FAILED: {e}")
    import traceback
    traceback.print_exc()
    print(f"  [FAIL] {e}")

# ============================================================
# VERIFY EXPLAINABILITY
# ============================================================
print("\n[EXTRA] Explainability (SHAP)")
try:
    from explainability import compute_shap_values, shap_bar_plot, shap_summary_plot

    X_bg = X_val[:50]
    shap_vals, shap_vals_single, explainer = compute_shap_values(best_model, X_bg, X_val[0:1])
    print(f"  SHAP explainer: {type(explainer).__name__}")
    print(f"  SHAP values shape: {shap_vals.shape}")
    print(f"  SHAP single instance: {shap_vals_single is not None}")

    fig_bar = shap_bar_plot(shap_vals, list(feature_names[:X_val.shape[1]]))
    print(f"  SHAP bar plot: generated")
    print("  [PASS] Explainability OK")
except Exception as e:
    errors.append(f"EXPLAINABILITY FAILED: {e}")
    import traceback
    traceback.print_exc()
    print(f"  [FAIL] {e}")

# ============================================================
# VERIFY VALIDATOR
# ============================================================
print("\n[EXTRA] Validator (Pydantic)")
try:
    from validator import build_validation_model
    import random
    random.seed(42)

    selected_clean = [n.split('__', 1)[-1] for n in selected[:10]]

    def get_valid_value(feat_name):
        name_lower = feat_name.lower()
        if 'year' in name_lower or 'yr' in name_lower:
            return float(random.randint(1950, 2020))
        if 'qual' in name_lower or 'cond' in name_lower:
            return float(random.randint(1, 10))
        if any(kw in name_lower for kw in ['area', 'sf', 'sqft']):
            return float(random.randint(500, 3000))
        if any(kw in name_lower for kw in ['bath', 'bed', 'car', 'fireplace', 'pool']):
            return float(random.randint(0, 5))
        if 'has' in name_lower:
            return float(random.randint(0, 1))
        return float(random.uniform(0, 100))

    test_input = {f: get_valid_value(f) for f in selected_clean}
    Model = build_validation_model(selected_clean)
    validated = Model(**test_input)
    print(f"  Dynamic model built for {len(selected_clean)} features")
    print(f"  Validation passed: {validated.dict()}")
    print("  [PASS] Validator OK")
except Exception as e:
    errors.append(f"VALIDATOR FAILED: {e}")
    print(f"  [FAIL] {e}")

# ============================================================
# VERIFY REPORT
# ============================================================
print("\n[EXTRA] PDF Report Generation")
try:
    from report import generate_report
    import tempfile

    training_stats = {
        'n_samples': len(y_clean),
        'n_train': int(len(y_clean) * 0.8),
        'n_val': int(len(y_clean) * 0.2),
        'n_original_features': len(numeric_cols) + len(categorical_cols),
        'n_engineered_features': len(selected),
        'target_mean': float(y_clean.mean()),
        'target_std': float(y_clean.std()),
    }

    feature_importance = {}
    for i, feat in enumerate(selected[:20]):
        feature_importance[feat] = (20 - i) * 0.05

    with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
        output_path = generate_report(
            training_stats=training_stats,
            leaderboard=leaderboard,
            feature_importance=feature_importance,
            selected_features=selected,
            residual_fig=None,
            shap_summary_fig=None,
            output_path=tmp.name
        )
        file_size = os.path.getsize(output_path)
        print(f"  PDF generated: {output_path} ({file_size:,} bytes)")
    print("  [PASS] Report generation OK")
except Exception as e:
    errors.append(f"REPORT FAILED: {e}")
    import traceback
    traceback.print_exc()
    print(f"  [FAIL] {e}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 60)
if errors:
    print(f"VERIFICATION FAILED - {len(errors)} error(s):")
    for e in errors:
        print(f"  - {e}")
else:
    print("ALL CHECKS PASSED")
print("=" * 60)
