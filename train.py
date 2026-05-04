"""
Model training, stacking ensemble, evaluation, and comparison.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.model_selection import cross_val_score, train_test_split, RandomizedSearchCV
from sklearn.feature_selection import SelectFromModel, RFECV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings

warnings.filterwarnings('ignore')


def compute_metrics(y_true, y_pred):
    """Compute RMSE, MAE, R2, and RMSLE for predictions."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    y_pred_clipped = np.clip(y_pred, 0, None)
    y_true_clipped = np.clip(y_true, 0, None)
    rmsle = np.sqrt(mean_squared_error(np.log1p(y_true_clipped), np.log1p(y_pred_clipped)))

    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'RMSLE': rmsle
    }


def select_features(X, y, method='lasso', cv=5):
    """
    Perform feature selection using LassoCV or RFECV.

    Returns:
        selected_feature_mask: boolean array of selected features
        selector: fitted selector object
    """
    if method == 'lasso':
        lasso = LassoCV(cv=cv, random_state=42, max_iter=10000)
        selector = SelectFromModel(lasso)
        selector.fit(X, y)
        return selector.get_support(), selector
    elif method == 'rfe':
        rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        selector = RFECV(rf, cv=cv, scoring='r2', n_jobs=-1)
        selector.fit(X, y)
        return selector.get_support(), selector
    else:
        return np.ones(X.shape[1], dtype=bool), None


def train_base_models(X_train, y_train, X_val, y_val):
    """Train individual base models and return them with their validation metrics."""
    models = {}

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models['LinearRegression'] = lr

    ridge = RidgeCV(alphas=np.logspace(-3, 3, 50), cv=5)
    ridge.fit(X_train, y_train)
    models['Ridge'] = ridge

    lasso = LassoCV(cv=5, random_state=42, max_iter=10000)
    lasso.fit(X_train, y_train)
    models['Lasso'] = lasso

    rf_param_dist = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    rf_search = RandomizedSearchCV(rf, rf_param_dist, n_iter=15, cv=3,
                                   scoring='r2', random_state=42, n_jobs=-1)
    rf_search.fit(X_train, y_train)
    models['RandomForest'] = rf_search.best_estimator_

    xgb_param_dist = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    }
    xgb_reg = xgb.XGBRegressor(random_state=42, n_jobs=-1, verbosity=0)
    xgb_search = RandomizedSearchCV(xgb_reg, xgb_param_dist, n_iter=15, cv=3,
                                    scoring='r2', random_state=42, n_jobs=-1)
    xgb_search.fit(X_train, y_train)
    models['XGBoost'] = xgb_search.best_estimator_

    lgb_param_dist = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'num_leaves': [15, 31, 63],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9]
    }
    lgb_reg = lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=-1)
    lgb_search = RandomizedSearchCV(lgb_reg, lgb_param_dist, n_iter=15, cv=3,
                                    scoring='r2', random_state=42, n_jobs=-1)
    lgb_search.fit(X_train, y_train)
    models['LightGBM'] = lgb_search.best_estimator_

    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_val)
        metrics = compute_metrics(y_val, y_pred)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error')
        metrics['CV_RMSE'] = -cv_scores.mean()
        metrics['CV_RMSE_std'] = cv_scores.std()
        results[name] = metrics

    return models, results


def train_stacking_ensemble(X_train, y_train, X_val, y_val, base_models, n_base=4):
    """
    Build a StackingRegressor using the best n_base models.

    Args:
        base_models: dict of trained base models
        n_base: number of best base models to include (exclude worst)
    """
    sorted_models = sorted(
        base_models.items(),
        key=lambda x: compute_metrics(y_val, x[1].predict(X_val))['R2'],
        reverse=True
    )

    best_models = sorted_models[:n_base]
    estimators = [(name, model) for name, model in best_models]

    stacking = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=-1
    )
    stacking.fit(X_train, y_train)

    y_pred = stacking.predict(X_val)
    metrics = compute_metrics(y_val, y_pred)
    cv_scores = cross_val_score(stacking, X_train, y_train, cv=5, scoring='neg_root_mean_squared_error')
    metrics['CV_RMSE'] = -cv_scores.mean()
    metrics['CV_RMSE_std'] = cv_scores.std()

    return stacking, metrics


def full_training_pipeline(X, y, preprocessor, feature_selector='lasso',
                           use_ensemble=True, test_size=0.2, random_state=42):
    """
    Complete training pipeline:
    1. Train/test split
    2. Preprocess
    3. Feature selection
    4. Train base models
    5. Train stacking ensemble
    6. Return all models, metrics, and pipeline artifacts
    """
    X_train_raw, X_val_raw, y_train_raw, y_val_raw = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessing_pipe = Pipeline([
        ('preprocessor', preprocessor)
    ])

    X_train_processed = preprocessing_pipe.fit_transform(X_train_raw)
    X_val_processed = preprocessing_pipe.transform(X_val_raw)

    feature_names_out = preprocessing_pipe.get_feature_names_out()

    if feature_selector:
        mask, selector = select_features(X_train_processed, y_train_raw, method=feature_selector)
        X_train_processed = X_train_processed[:, mask]
        X_val_processed = X_val_processed[:, mask]
        selected_feature_names = feature_names_out[mask]
    else:
        selector = None
        selected_feature_names = feature_names_out

    base_models, base_results = train_base_models(
        X_train_processed, y_train_raw, X_val_processed, y_val_raw
    )

    ensemble_model = None
    ensemble_metrics = None
    if use_ensemble:
        ensemble_model, ensemble_metrics = train_stacking_ensemble(
            X_train_processed, y_train_raw, X_val_processed, y_val_raw,
            base_models
        )
        base_results['StackingEnsemble'] = ensemble_metrics

    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('feature_selector', selector) if selector else ('passthrough', None),
    ])

    selected_names_clean = [n.split('__', 1)[-1] for n in selected_feature_names]

    return {
        'pipeline': full_pipeline,
        'base_models': base_models,
        'ensemble_model': ensemble_model,
        'base_results': base_results,
        'ensemble_metrics': ensemble_metrics,
        'selected_feature_names': list(selected_feature_names),
        'selected_feature_names_clean': selected_names_clean,
        'feature_names_all': list(feature_names_out),
        'feature_mask': mask if feature_selector else None,
        'X_train_raw': X_train_raw,
        'X_val_raw': X_val_raw,
        'y_train_raw': y_train_raw,
        'y_val_raw': y_val_raw,
        'X_train_processed': X_train_processed,
        'X_val_processed': X_val_processed,
    }


def save_models(pipeline, base_models, ensemble_model, path_base='./'):
    """Save trained pipeline and models using joblib."""
    joblib.dump(pipeline, f'{path_base}pipeline.pkl')
    joblib.dump(base_models, f'{path_base}base_models.pkl')
    if ensemble_model is not None:
        joblib.dump(ensemble_model, f'{path_base}ensemble_model.pkl')
