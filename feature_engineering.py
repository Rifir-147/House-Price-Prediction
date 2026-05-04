"""
Custom sklearn transformers for domain-specific feature engineering.
Supports Ames housing dataset and allows custom expression features.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates domain-specific features for Ames housing dataset."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        self.created_features_ = []

        if 'TotalBsmtSF' in X.columns and '1stFlrSF' in X.columns:
            X['TotalSF'] = (
                X['TotalBsmtSF'].fillna(0)
                + X['1stFlrSF'].fillna(0)
                + X.get('2ndFlrSF', pd.Series(0, index=X.index)).fillna(0)
            )
            self.created_features_.append('TotalSF')

        if 'YrSold' in X.columns and 'YearBuilt' in X.columns:
            X['HouseAge'] = X['YrSold'] - X['YearBuilt']
            X['HouseAge'] = X['HouseAge'].clip(lower=0)
            self.created_features_.append('HouseAge')

        if 'FullBath' in X.columns:
            half_bath = X.get('HalfBath', pd.Series(0, index=X.index)).fillna(0)
            bsmt_full = X.get('BsmtFullBath', pd.Series(0, index=X.index)).fillna(0)
            bsmt_half = X.get('BsmtHalfBath', pd.Series(0, index=X.index)).fillna(0)
            full_bath = X['FullBath'].fillna(0)
            X['TotalBath'] = full_bath + 0.5 * half_bath + bsmt_full + 0.5 * bsmt_half
            self.created_features_.append('TotalBath')

        porch_cols = ['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch']
        if any(c in X.columns for c in porch_cols):
            total = pd.Series(0, index=X.index, dtype=float)
            for col in porch_cols:
                if col in X.columns:
                    total += X[col].fillna(0)
            X['TotalPorchSF'] = total
            self.created_features_.append('TotalPorchSF')

        if 'PoolArea' in X.columns:
            X['HasPool'] = (X['PoolArea'] > 0).astype(int)
            self.created_features_.append('HasPool')

        if 'GarageArea' in X.columns or 'GarageCars' in X.columns:
            garage_col = 'GarageArea' if 'GarageArea' in X.columns else 'GarageCars'
            X['HasGarage'] = (X[garage_col].fillna(0) > 0).astype(int)
            self.created_features_.append('HasGarage')

        if 'Fireplaces' in X.columns:
            X['HasFireplace'] = (X['Fireplaces'].fillna(0) > 0).astype(int)
            self.created_features_.append('HasFireplace')

        return X


class InteractionFeatures(BaseEstimator, TransformerMixin):
    """Creates interaction features by multiplying top correlated features with target."""

    def __init__(self, n_interactions=3):
        self.n_interactions = n_interactions
        self.interaction_pairs_ = []

    def fit(self, X, y):
        self.interaction_pairs_ = []
        numeric_cols = X.select_dtypes(include=[np.number]).columns

        if y is not None and len(numeric_cols) >= 2:
            correlations = {}
            for col in numeric_cols:
                corr = abs(X[col].corr(y))
                if not np.isnan(corr):
                    correlations[col] = corr

            sorted_cols = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
            top_cols = [c[0] for c in sorted_cols[:self.n_interactions + 1]]

            for i in range(len(top_cols)):
                for j in range(i + 1, len(top_cols)):
                    self.interaction_pairs_.append((top_cols[i], top_cols[j]))

        return self

    def transform(self, X):
        X = X.copy()
        self.created_features_ = []

        for col1, col2 in self.interaction_pairs_:
            if col1 in X.columns and col2 in X.columns:
                name = f"{col1}_x_{col2}"
                X[name] = X[col1] * X[col2]
                self.created_features_.append(name)

        return X


class CustomExpressionFeatures(BaseEstimator, TransformerMixin):
    """Creates features from user-defined arithmetic expressions."""

    def __init__(self, expressions=None):
        self.expressions = expressions or []
        self.created_features_ = []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        self.created_features_ = []

        for i, expr in enumerate(self.expressions):
            try:
                safe_dict = {col: X[col] for col in X.columns}
                safe_dict.update({'np': np, 'pd': pd})
                X[f'custom_expr_{i}'] = eval(expr, {"__builtins__": {}}, safe_dict)
                self.created_features_.append(f'custom_expr_{i}')
            except Exception:
                pass

        return X


class SkewnessTransform(BaseEstimator, TransformerMixin):
    """Applies log1p transform to numeric columns with skewness > threshold."""

    def __init__(self, threshold=1.0):
        self.threshold = threshold
        self.skewed_cols_ = []

    def fit(self, X, y=None):
        self.skewed_cols_ = []
        numeric_cols = X.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            col_data = X[col].dropna()
            if len(col_data) > 0 and (col_data > 0).all():
                skew = col_data.skew()
                if abs(skew) > self.threshold:
                    self.skewed_cols_.append(col)

        return self

    def transform(self, X):
        X = X.copy()
        for col in self.skewed_cols_:
            X[col] = np.log1p(X[col])
        return X
