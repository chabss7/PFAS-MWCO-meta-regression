"""Shared definitions for the machine-learning benchmark (five models chosen a priori).

Models: Ridge regression, random forest, XGBoost, support vector regression with RBF kernel (SVR) and TabPFN v3.5.
Response: logit of rejection, with rejection limited to 0.5 to 99.5%.
Inputs (12): MWCO, PFAS molar mass, carbon number, sulfonate head group, zeta potential, feed pH, ionic strength,
divalent cation concentration, pressure, feed concentration, DOC and pure water permeance. Ridge additionally receives
the size ratio log10(MW/MWCO).
Preprocessing: Ridge and random forest use median imputation with missing-value indicators (Ridge also standardisation);
SVR uses a log10 transform of skewed inputs, median imputation with indicators and standardisation; XGBoost and TabPFN
handle missing values natively.

TabPFN: the model weights are not distributed with this package. Obtain the TabPFN v3.5 regression checkpoint from the
official TabPFN distribution and pass its path with --tabpfn-model or the environment variable TABPFN_MODEL_PATH.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

from common import analysis_set, num

F = ['mw', 'MW_g_mol', 'carbon_number', 'PFSA', 'mz', 'feed_pH', 'ionic_strength_mM', 'divalent_cation_mM', 'pressure_bar',
     'feed_conc_ug_L', 'DOC_mg_L', 'PWP_LMH_bar']
LOG = ['mw', 'MW_g_mol', 'ionic_strength_mM', 'divalent_cation_mM', 'feed_conc_ug_L', 'DOC_mg_L', 'PWP_LMH_bar', 'pressure_bar']
MODELS = ['ridge', 'rf', 'xgb', 'svr', 'tabpfn']
NAMES = {'ridge': 'Ridge (linear)', 'rf': 'Random forest', 'xgb': 'XGBoost', 'svr': 'SVR (RBF kernel)', 'tabpfn': 'TabPFN v3.5'}
TABPFN_PATH = {'path': os.environ.get('TABPFN_MODEL_PATH')}


def load():
    """Analysis set, response (logit rejection) and study identifiers for the ML benchmark."""
    d = analysis_set().reset_index(drop=True)
    for c in F:
        d[c] = num(d[c]) if c != 'PFSA' else (d.PFAS_class == 'PFSA').astype(float)
    p = (d.rejection_pct / 100).clip(.005, .995)
    y = np.log(p / (1 - p)).values
    return d, y, d.study_id.astype(str).values


def design(X, model):
    """Model-specific input matrix: Ridge receives the size ratio as an additional column."""
    X = X[F].copy()
    if model == 'ridge':
        X['ratio'] = np.log10(X.MW_g_mol / X.mw)
    return X


def logt(A):
    """log10 transform of skewed inputs (used in the SVR pipeline)."""
    A = pd.DataFrame(A, columns=F).copy()
    for c in LOG:
        A[c] = np.log10(A[c].clip(lower=0) + 1e-3 if c not in ('mw', 'MW_g_mol') else A[c])
    return A.values


def pre():
    return [FunctionTransformer(logt), SimpleImputer(strategy='median', add_indicator=True), StandardScaler()]


def _rand_cfgs(space, n, seed):
    """Random draws from a hyperparameter search space (log-uniform, integer or uniform)."""
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        c = {}
        for k, (kind, lo, hi) in space.items():
            if kind == 'log':
                c[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            elif kind == 'int':
                c[k] = int(rng.integers(lo, hi + 1))
            elif kind == 'int50':
                c[k] = int(rng.integers(lo // 50, hi // 50 + 1) * 50)
            else:
                c[k] = float(rng.uniform(lo, hi))
        res.append(c)
    return res


# Candidate configurations for the nested tuning (first entry = default configuration, then random draws)
CFG = {
    'ridge': [dict(alpha=a) for a in (1.0, 0.01, 0.1, 10.0, 100.0, 1000.0)],
    'rf': [dict(min_samples_leaf=l, max_features=f) for l, f in ((3, 1.0), (1, 1.0), (10, 1.0), (3, 0.5), (1, 0.5), (10, 0.5))],
    'xgb': [dict(n_estimators=400, learning_rate=.05, max_depth=5, min_child_weight=5., subsample=.8, colsample_bytree=.8, reg_lambda=1., reg_alpha=0.)] +
           _rand_cfgs({'n_estimators': ('int50', 100, 1000), 'learning_rate': ('log', .01, .2), 'max_depth': ('int', 2, 8),
                       'min_child_weight': ('log', 1, 50), 'subsample': ('lin', .5, 1), 'colsample_bytree': ('lin', .4, 1),
                       'reg_lambda': ('log', 1e-2, 30), 'reg_alpha': ('log', 1e-3, 10)}, 7, 0),
    'svr': [dict(C=3.0, epsilon=0.1, gamma='scale')] + _rand_cfgs({'C': ('log', .05, 100), 'epsilon': ('log', .01, 1), 'gamma': ('log', 1e-3, 1)}, 9, 1),
    'tabpfn': [dict()]}


def make(model, cfg, n_jobs=1):
    """Unfitted estimator for a model and configuration."""
    if model == 'ridge':
        return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), Ridge(**cfg))
    if model == 'rf':
        return make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                             RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=n_jobs, **cfg))
    if model == 'xgb':
        import xgboost as xgb
        return xgb.XGBRegressor(random_state=0, n_jobs=n_jobs, tree_method='hist', **cfg)
    if model == 'svr':
        return make_pipeline(*pre(), SVR(**cfg))
    if model == 'tabpfn':
        from tabpfn import TabPFNRegressor
        path = TABPFN_PATH['path']
        if not path or not os.path.exists(path):
            raise FileNotFoundError('TabPFN v3.5 checkpoint not found. Pass --tabpfn-model PATH or set TABPFN_MODEL_PATH.')
        return TabPFNRegressor(model_path=path, device='cpu', ignore_pretraining_limits=True, random_state=0, n_estimators=8,
                               memory_saving_mode=True, fit_mode='fit_with_cache')
    raise ValueError(model)


def tabpfn_predict(m, X, batch=100, quantiles=None):
    """TabPFN predictions in batches of rows (limits memory use); optionally predictive quantiles."""
    pr = np.concatenate([m.predict(X[i:i + batch]) for i in range(0, len(X), batch)])
    if not quantiles:
        return pr, None
    Q = [m.predict(X[i:i + batch], output_type='quantiles', quantiles=quantiles) for i in range(0, len(X), batch)]
    return pr, np.column_stack([np.concatenate([q[j] for q in Q]) for j in range(len(quantiles))])


def fit_predict(model, cfg, Xtr, ytr, Xte, n_jobs=1, quantiles=None):
    """Fit on the training rows and predict the test rows (logit scale)."""
    m = make(model, cfg, n_jobs)
    if model == 'tabpfn':
        m.fit(Xtr.values.astype(float), ytr)
        return tabpfn_predict(m, Xte.values.astype(float), 100, quantiles)
    m.fit(Xtr, ytr)
    return m.predict(Xte), None
