"""
Data preprocessing module: cleaning, encoding, scaling, rare category handling.
Builds sklearn ColumnTransformer for pipeline integration.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


QUAL_COND_KEYWORDS = ['Qual', 'Cond', 'QC', 'Qu']


class DataCleaner(BaseEstimator, TransformerMixin):
    """Handles missing values, outlier removal, and target transformation."""

    def __init__(self, remove_outliers=True, iqr_multiplier=1.5, log_target=True, log_features=False):
        self.remove_outliers = remove_outliers
        self.iqr_multiplier = iqr_multiplier
        self.log_target = log_target
        self.log_features = log_features
        self.outlier_mask_ = None
        self.skewed_numeric_cols_ = []

    def fit(self, X, y=None):
        self.skewed_numeric_cols_ = []
        numeric_cols = X.select_dtypes(include=[np.number]).columns

        if self.log_features:
            for col in numeric_cols:
                col_data = X[col].dropna()
                if len(col_data) > 0 and (col_data > 0).all():
                    skew = col_data.skew()
                    if abs(skew) > 1.0:
                        self.skewed_numeric_cols_.append(col)

        return self

    def transform(self, X, y=None):
        X = X.copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns

        for col in numeric_cols:
            X[col] = X[col].fillna(X[col].median())

        for col in categorical_cols:
            X[col] = X[col].fillna('None')

        if self.log_features:
            for col in self.skewed_numeric_cols_:
                if col in X.columns:
                    X[col] = np.log1p(X[col].clip(lower=0))

        self.outlier_mask_ = pd.Series(True, index=X.index)
        if self.remove_outliers and y is not None:
            y_series = pd.Series(y, index=X.index)
            Q1 = y_series.quantile(0.25)
            Q3 = y_series.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - self.iqr_multiplier * IQR
            upper = Q3 + self.iqr_multiplier * IQR
            self.outlier_mask_ = (y_series >= lower) & (y_series <= upper)
            X = X[self.outlier_mask_].reset_index(drop=True)

        return X


def detect_quality_cond_columns(df):
    """Identify columns that represent quality/condition ratings for ordinal encoding."""
    cols = []
    for col in df.columns:
        if any(kw in col for kw in QUAL_COND_KEYWORDS):
            cols.append(col)
    return cols


def combine_rare_categories(df, categorical_cols, threshold=0.01):
    """Combine rare categorical levels (less than threshold fraction) into 'Other'."""
    df = df.copy()
    for col in categorical_cols:
        if col in df.columns:
            value_counts = df[col].value_counts(normalize=True)
            rare_cats = value_counts[value_counts < threshold].index
            if len(rare_cats) > 0:
                df[col] = df[col].replace(rare_cats, 'Other')
    return df


def build_preprocessor(numeric_features, categorical_features, quality_cond_features=None):
    """
    Build a ColumnTransformer with appropriate preprocessing for each column type.

    Numeric: SimpleImputer (median) -> StandardScaler
    Ordinal (Qual/Cond): SimpleImputer (most_frequent) -> OrdinalEncoder
    Nominal categorical: SimpleImputer (constant='None') -> OneHotEncoder
    """
    if quality_cond_features is None:
        quality_cond_features = []

    nominal_categorical = [c for c in categorical_features if c not in quality_cond_features]

    transformers = []

    if len(numeric_features) > 0:
        numeric_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        transformers.append(('numeric', numeric_pipe, numeric_features))

    if len(quality_cond_features) > 0:
        ordinal_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
        ])
        transformers.append(('ordinal', ordinal_pipe, quality_cond_features))

    if len(nominal_categorical) > 0:
        nominal_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        transformers.append(('nominal', nominal_pipe, nominal_categorical))

    if len(transformers) == 0:
        return None

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
    return preprocessor
