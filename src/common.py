"""Shared definitions for the PFAS membrane rejection meta-analysis.

Contents
--------
* Paths of the input database and of the results folder (relative to the package root).
* Loading of the Records sheet and construction of the derived variables used by the mixed-effects models.
* Model sets and model formulas (linear mixed-effects models with a random intercept for each study).
* Reference conditions for the design values (feed pH 7, negatively charged membrane) and the list of PFAS.
* Helper functions for the MWCO design values: MWCO at the median prediction, plug-in prediction bounds,
  predictive probabilities and bounds from the full prediction interval.

Notation
--------
y        logit of the observed rejection, with rejection limited to 0.5 to 99.5%
ratio    size ratio log10(MW / MWCO), MW = PFAS molar mass (g/mol), MWCO in Da
sigma_u  standard deviation of the study random intercept
sigma_e  residual standard deviation
sigma_tot = sqrt(sigma_u^2 + sigma_e^2), standard deviation of a single record in a new study
"""
from pathlib import Path
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import brentq
from scipy.stats import norm

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = Path(os.environ.get('PFAS_DB', ROOT / 'data' / 'PFAS_membrane_rejection_DB.xlsx'))
RESULTS = Path(os.environ.get('PFAS_RESULTS', ROOT / 'results'))
RESULTS.mkdir(parents=True, exist_ok=True)
# PFAS_INCLUDE_RO=1 adds RO records to the analysis set and to model sets A and C (sensitivity analysis, Section S4.3)
INCLUDE_RO = os.environ.get('PFAS_INCLUDE_RO', '0') == '1'

# ---------------------------------------------------------------------------------------------------------------
# Model formulas
# CORE: size ratio, head group, carbon number, membrane charge class (reference: negative), centred feed pH and an
#       indicator for records whose feed pH is not reported as a single value (pH_c is then set to 0).
# FULL: model C, with measured zeta potential (mV) and log10 ionic strength (mM) instead of charge class and pH_miss.
CORE = 'y~ratio+PFSA+carbon_number+pos+neu+pH_c+pH_miss'
FULL = 'y~ratio+mz+pH_c+logIS+PFSA+carbon_number+pos+neu'

# Model labels used in all output files
#   B               primary model for the design values: MWCO measured in the same study (model set B)
#   A_excl_nominal  sensitivity analysis: model set A without records with a manufacturer-nominal MWCO
#   A               all NF records with an MWCO (model set A), reported in the Supporting Information
#   C               model set C with zeta potential and ionic strength (sensitivity analysis)
MODEL_ORDER = ['B', 'A_excl_nominal', 'A', 'C']
MODEL_DESCRIPTION = {
    'B': 'Model B: MWCO measured in the same study (primary analysis)',
    'A_excl_nominal': 'Model A without manufacturer-nominal MWCO records (sensitivity analysis)',
    'A': 'Model A: all NF records with an MWCO (Supporting Information)',
    'C': 'Model C: zeta potential and ionic strength (sensitivity analysis)'}
NOMINAL = 'Manufacturer nominal value'

# PFAS for which design values are reported: name, molar mass (g/mol), carbon number, sulfonate head group (1) or carboxylate (0)
PF = [('PFBA', 214.04, 4, 0), ('PFPeA', 264.05, 5, 0), ('PFHxA', 314.05, 6, 0), ('HFPO-DA (GenX)', 330.05, 6, 0),
      ('PFHpA', 364.06, 7, 0), ('PFOA', 414.07, 8, 0), ('PFNA', 464.08, 9, 0), ('PFDA', 514.09, 10, 0),
      ('PFBS', 300.10, 4, 1), ('PFHxS', 400.11, 6, 1), ('PFOS', 500.13, 8, 1)]
MAIN7 = ['PFBA', 'PFHxA', 'HFPO-DA (GenX)', 'PFOA', 'PFBS', 'PFHxS', 'PFOS']
MAIN5 = ['PFBA', 'PFHxA', 'PFOA', 'PFBS', 'PFOS']

# Reference conditions: feed pH 7 (pH_c = 0), pH reported as a single value, negatively charged membrane,
# zeta potential -25 mV and ionic strength 1 mM (model C only)
COND = dict(pH_c=0.0, pH_miss=0.0, pos=0.0, neu=0.0, mz=-25.0, logIS=0.0)
TARGETS = (0.80, 0.90, 0.95, 0.99)


def num(s):
    """Convert a column to numbers; text entries (for example pH ranges) become missing values."""
    return pd.to_numeric(s, errors='coerce')


def load_records(path=None):
    """Read the Records sheet of the public database."""
    path = Path(path) if path is not None else DATA_FILE
    if not path.exists():
        raise FileNotFoundError(f'Database not found: {path}. Place PFAS_membrane_rejection_DB.xlsx in data/ '
                                'or set the environment variable PFAS_DB.')
    R = pd.read_excel(path, sheet_name='Records')
    return include_ro(R) if INCLUDE_RO else R


EXCLUDED_FLAGS = ('electric_field_applied|value_not_located_in_source|time_or_recovery_series|duplicate_record_excluded|'
                  'value_identity_unverifiable|narrative_bound_only|nondetect_no_numeric_limit')


def include_ro(R):
    """Add RO records to the analysis set and to model sets A and C with the same criteria as for NF records.

    Analysis set: essential variables complete, observed permeate-based rejection (exact or approximate) and none of the
    exclusion flags. Model set A: MWCO of at most 1,000 Da, MWCO not estimated from PFAS rejection, defined carbon
    number and molar mass. Model set C: model set A with zeta potential, ionic strength and a single feed pH value.
    Model set B is not changed (NF records only). Applied to the NF records, these rules reproduce the published
    in_analysis_set and model_sets columns exactly."""
    R = R.copy()
    ro = R.membrane_class == 'RO'
    flags = R['flags'].fillna('').astype(str)
    obs = R.rejection_type.isin(['Exact', 'Approximate']) & R.rejection_basis.astype(str).str.startswith('Permeate-based rejection (observed)')
    ina = ro & (R.essential_variables_complete == 'Yes') & ~flags.str.contains(EXCLUDED_FLAGS) & obs
    mw = num(R.MWCO_Da)
    A = ina & (R.size_basis == 'MWCO') & mw.notna() & (mw <= 1000) & (R.MWCO_definition != 'Author estimate (from PFAS rejection)') \
        & num(R.carbon_number).notna() & num(R.MW_g_mol).notna()
    C = A & num(R.zeta_mV).notna() & num(R.ionic_strength_mM).notna() & num(R.feed_pH).notna()
    R.loc[ina, 'in_analysis_set'] = 'Yes'
    R.loc[A, 'model_sets'] = np.where(C[A], 'A;C', 'A')
    return R


def analysis_set(R=None):
    """Records of the analysis set (in_analysis_set == 'Yes', NF and UF) with the derived variables.

    Derived variables: mw (MWCO, Da), mz (zeta potential, mV), charge3 (charge class without qualifier), y, ratio,
    logIS, PFSA, pos, neu, pH_miss, pH_c and the model-set indicators setA, setB, setC and setA_excl_nominal.
    The row order of the Records sheet is kept (it determines the cross-validation splits)."""
    R = load_records() if R is None else R
    d = R[R.in_analysis_set == 'Yes'].copy().reset_index(drop=True)
    d['charge3'] = d.charge_class.str.split(' \\(').str[0]
    d['mw'] = num(d.MWCO_Da)
    d['mz'] = num(d.zeta_mV)
    for c in ['feed_pH', 'ionic_strength_mM', 'MW_g_mol', 'carbon_number', 'divalent_cation_mM']:
        d[c] = num(d[c])
    p = (d.rejection_pct / 100).clip(.005, .995)
    d['y'] = np.log(p / (1 - p))
    d['ratio'] = np.log10(d.MW_g_mol / d.mw)
    d['logIS'] = np.log10(d.ionic_strength_mM.clip(lower=0.01))
    d['PFSA'] = (d.PFAS_class == 'PFSA').astype(float)
    d['pos'] = (d.charge3 == 'Positive').astype(float)
    d['neu'] = (d.charge3 == 'Near neutral').astype(float)
    d['pH_miss'] = d.feed_pH.isna().astype(float)
    d['pH_c'] = (d.feed_pH - 7).fillna(0)
    ms = d.model_sets.fillna('')
    for k in 'ABC':
        d['set' + k] = ms.str.split(';').apply(lambda L: k in [x.strip() for x in L])
    d['setA_excl_nominal'] = d.setA & (d.MWCO_definition != NOMINAL)
    return d


def model_sets(d):
    """Dictionary label -> (records, formula) for the mixed-effects models.

    The order A, B, C, A_excl_nominal is the order in which random draws are made in the design and bootstrap scripts."""
    return {'A': (d[d.setA].copy(), CORE), 'B': (d[d.setB].copy(), CORE), 'C': (d[d.setC].copy(), FULL),
            'A_excl_nominal': (d[d.setA_excl_nominal].copy(), CORE)}


def fit(s, f, reml=True):
    """Linear mixed-effects model with a random intercept for each study (statsmodels MixedLM).

    Indicator terms (pos, neu, pH_miss) that are constant in the data are dropped from the formula."""
    terms = f.split('~')[1].split('+')
    keep = [t for t in terms if not (t in ('pos', 'neu', 'pH_miss') and s[t].nunique() < 2)]
    return smf.mixedlm(f.split('~')[0] + '~' + '+'.join(keep), s, groups=s.study_id).fit(reml=reml)


def sds(m):
    """Return sigma_u, sigma_e and sigma_tot of a fitted random-intercept model."""
    su2 = float(m.cov_re.iloc[0, 0])
    se2 = float(m.scale)
    return np.sqrt(su2), np.sqrt(se2), np.sqrt(su2 + se2)


def xref(fe, C, pfsa, cond=COND):
    """Linear predictor at the reference conditions without the size term."""
    return fe['Intercept'] + fe.get('PFSA', 0) * pfsa + fe.get('carbon_number', 0) * C + sum(fe.get(k, 0) * v for k, v in cond.items())


def bound(fe, sd, mw, C, pfsa, target, q, cond=COND):
    """MWCO design value.

    q = 0.5 gives the MWCO at the median prediction (fixed-effect curve, study effect 0). For q > 0.5 the function returns
    the plug-in prediction bound: the largest MWCO at which a single record in a new study reaches the target rejection
    with probability q, with sd = sigma_tot (or sigma_u or sigma_e for the variants)."""
    L = np.log(target / (1 - target))
    eta = L + (norm.ppf(q) * sd if q > 0.5 else 0)
    return mw / 10 ** ((eta - xref(fe, C, pfsa, cond)) / fe['ratio'])


def cvec(names, mw, C, pfsa, mwco, cond=COND):
    """Design vector of the fixed effects for one PFAS and MWCO at the reference conditions."""
    v = {'Intercept': 1.0, 'ratio': np.log10(mw / mwco), 'PFSA': pfsa, 'carbon_number': C, **cond}
    return np.array([v.get(n, 0.0) for n in names])


def fe_cov(m):
    """Names and covariance matrix of the fixed-effect estimates."""
    n = list(m.fe_params.index)
    return n, m.cov_params().loc[n, n].values


def p_new(m, mw, C, pfsa, mwco, target=0.9, cond=COND, param_var=False, sd=None):
    """Predictive probability that a single record in a new study reaches the target rejection at a given MWCO.

    param_var=True adds the variance of the estimated linear predictor (full prediction interval)."""
    fe = m.fe_params
    sd = sds(m)[2] if sd is None else sd
    eta = xref(fe, C, pfsa, cond) + fe['ratio'] * np.log10(mw / mwco)
    v = sd ** 2
    if param_var:
        n, Vb = fe_cov(m)
        c = cvec(n, mw, C, pfsa, mwco, cond)
        v = v + c @ Vb @ c
    return norm.cdf((eta - np.log(target / (1 - target))) / np.sqrt(v))


def bound_pi(m, mw, C, pfsa, target, q, cond=COND, sd=None):
    """Prediction bound from the full prediction interval (sigma_tot^2 plus the variance of the estimated linear predictor)."""
    f = lambda lm: p_new(m, mw, C, pfsa, 10 ** lm, target, cond, True, sd) - q
    try:
        return 10 ** brentq(f, 0, 6)
    except ValueError:
        return np.nan


def expit_pct(x):
    """Inverse logit in percent."""
    return 100 / (1 + np.exp(-x))


def out(name):
    """Path of an output file in the results folder."""
    return RESULTS / name
