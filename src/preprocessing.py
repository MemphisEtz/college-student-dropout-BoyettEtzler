"""Enrollment-only preprocessing for M3. Fit on training rows only."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

NUMERIC = ['Previous qualification (grade)', 'Admission grade', 'Age at enrollment']
CATEGORICAL = ['Marital status', 'Application mode', 'Application order', 'Course',
    'Daytime/evening attendance', 'Previous qualification', 'Nacionality',
    "Mother's qualification", "Father's qualification", "Mother's occupation",
    "Father's occupation", 'Displaced', 'Educational special needs', 'Gender',
    'International']
ELIGIBLE = NUMERIC + CATEGORICAL
ENGINEERED = ['grade_gap', 'age_over_25', 'age_evening_interaction']
SCALED = NUMERIC + ENGINEERED

class EnrollmentFeatures(TransformerMixin, BaseEstimator):
    """Fixed allowlist and row-wise features; learns no population statistics."""
    def fit(self, X, y=None):
        self._validate(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        self.n_samples_seen_ = len(X)
        return self

    @staticmethod
    def _validate(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('Pass a DataFrame with original column names.')
        missing = set(ELIGIBLE) - set(X.columns)
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}')
        if 'Target' in X.columns:
            raise ValueError('Remove Target before preprocessing.')

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        self._validate(X)
        out = X.loc[:, ELIGIBLE].copy()
        out = out.replace(r'^\s*$', np.nan, regex=True)
        for c in NUMERIC:
            out[c] = pd.to_numeric(out[c], errors='raise')
        # Missing inputs propagate to numeric engineered features for imputation.
        out['grade_gap'] = out['Admission grade'] - out['Previous qualification (grade)']
        out['age_over_25'] = (out['Age at enrollment'] - 25).clip(lower=0)
        attendance = pd.to_numeric(out['Daytime/evening attendance'], errors='raise')
        evening = attendance.map({0: 1.0, 1: 0.0})
        out['age_evening_interaction'] = out['Age at enrollment'] * evening
        # Canonical strings keep category dtype stable when nulls appear later.
        for c in CATEGORICAL:
            out[c] = pd.to_numeric(out[c], errors='raise').map(
                lambda v: np.nan if pd.isna(v) else format(float(v), '.15g'))
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ELIGIBLE + ENGINEERED, dtype=object)


def build_preprocessor(scaler='robust'):
    """Return an UNFITTED, cloneable pipeline for holdout or fold-local fitting."""
    if scaler not in ('robust', 'standard'):
        raise ValueError('scaler must be robust or standard')
    scale = RobustScaler() if scaler == 'robust' else StandardScaler()
    numeric = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', scale),
    ])
    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING',
                                  keep_empty_features=True)),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop=None,
                                sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ('numeric', numeric, SCALED),
        ('categorical', categorical, CATEGORICAL),
    ], remainder='drop', verbose_feature_names_out=True)
    # No trimming: valid extreme ages/grades are retained by EnrollmentFeatures.
    return Pipeline([('features', EnrollmentFeatures()), ('columns', columns)])
