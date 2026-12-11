"""Step 9: agreement between the ML models and mixed model B on the 90% rejection boundary and the MWCO dependence.

Each ML model is fitted to the full analysis set with the configuration chosen most often in the nested
leave-one-study-out tuning of step 8 (results/ml_config_choice.csv; first configuration if that run is missing).
(a) Reference curve: predicted logit rejection versus MWCO (80 to 2,000 Da, 70 log-spaced points) at zeta potential
    -25 mV, feed pH 7, ionic strength 1 mM, no divalent cations, DOC 0, and pressure, feed concentration and pure water
    permeance at their analysis-set medians.
(b) Partial dependence: MWCO and PFAS descriptors set, all other inputs taken from 120 randomly drawn model A records
    (seed 0), predictions averaged on the logit scale (25 log-spaced MWCO points; seven main PFAS).
(c) Spread: the reference curve from the five study-grouped training folds.
90% boundary = MWCO at which the predicted logit first falls below logit(0.9) as MWCO increases (linear interpolation
on log10 MWCO); -inf / inf = below the target over the whole grid / at or above the target over the whole grid.
MWCO dependence = least-squares slope of the predicted logit on log10(MW/MWCO) over 135 to 930 Da (MWCO range of model B).

Agreement criteria, fixed before inspecting the results:
(1) the ML reference boundary lies inside the 95% cluster-bootstrap CI of the model B MWCO at the median prediction;
(2) the ML MWCO dependence lies inside the 95% cluster-bootstrap CI of the model B size slope.

Usage: python scripts/09_ml_agreement.py [--models ridge,rf,xgb,svr,tabpfn] [--tabpfn-model PATH] [--summary-only]
Outputs: results/agreement_bounds.csv, agreement_summary.csv, agreement_curves.csv.gz (per-model files in results/agreement_cache/)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import MAIN7, PF, RESULTS, out  # noqa: E402
import ml_common as mc  # noqa: E402
from ml_common import CFG, F, NAMES, design, load, make, np, pd, tabpfn_predict  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

L9 = np.log(9)
CACHE = RESULTS / 'agreement_cache'


def chosen_config(model):
    """Index of the configuration chosen most often in the nested LOSO tuning (smallest index on ties)."""
    f = out('ml_config_choice.csv')
    if f.exists():
        c = pd.read_csv(f)
        c = c[(c.model == NAMES[model]) & (c.validation == 'Leave-one-study-out')]
        if len(c):
            return int(c.sort_values(['times_chosen', 'config_index'], ascending=[False, True]).config_index.iloc[0])
    print(f'{model}: no leave-one-study-out tuning results found, first configuration used', flush=True)
    return 0


def cross(xs, ys):
    """MWCO at which the curve first falls below logit(0.9)."""
    ok = ys >= L9
    if not ok[0]:
        return -np.inf
    if ok.all():
        return np.inf
    k = np.argmin(ok); x0, x1, y0, y1 = np.log10(xs[k - 1]), np.log10(xs[k]), ys[k - 1], ys[k]
    return 10 ** (x0 + (L9 - y0) * (x1 - x0) / (y1 - y0))


def dep(xs, ys, mw):
    s = (xs >= 135) & (xs <= 930); r = np.log10(mw / xs[s])
    return np.polyfit(r, ys[s], 1)[0]


def run(model):
    d, y, g = load(); X = design(d, model)
    cfg = CFG[model][chosen_config(model)]
    med = lambda c: float(np.nanmedian(d[c]))
    base = dict(mz=-25.0, feed_pH=7.0, ionic_strength_mM=1.0, divalent_cation_mM=0.0, pressure_bar=med('pressure_bar'), feed_conc_ug_L=med('feed_conc_ug_L'),
                DOC_mg_L=0.0, PWP_LMH_bar=med('PWP_LMH_bar'))
    grid = np.logspace(np.log10(80), np.log10(2000), 70); gpd = np.logspace(np.log10(80), np.log10(2000), 25)

    def rows_for(mw, C, pf, mwcos):
        return design(pd.DataFrame([dict(mw=m, MW_g_mol=mw, carbon_number=C, PFSA=pf, **base) for m in mwcos])[F], model)

    def predict(m, A, qs=None):
        if model == 'tabpfn':
            return tabpfn_predict(m, A.values.astype(float), 200, qs)
        return m.predict(A), None

    def fitm(tr):
        m = make(model, cfg, n_jobs=2)
        if model == 'tabpfn':
            m.fit(X.iloc[tr].values.astype(float), y[tr])
        else:
            m.fit(X.iloc[tr], y[tr])
        return m
    curves, bnds = [], []
    m = fitm(np.arange(len(y)))
    qs = [0.2, 0.5] if model == 'tabpfn' else None
    for p, mw, C, pf in PF:
        pr, Q = predict(m, rows_for(mw, C, pf, grid), qs)
        for i, gm in enumerate(grid):
            curves.append(dict(model=NAMES[model], kind='reference', fold='all', PFAS=p, MWCO=gm, logit=pr[i], rejection_pct=100 / (1 + np.exp(-pr[i])),
                               q20=Q[i, 0] if Q is not None else np.nan, q50=Q[i, 1] if Q is not None else np.nan))
        r = dict(model=NAMES[model], config=str(cfg), PFAS=p, MW=mw, ref_bound90=cross(grid, pr), ref_dependence=dep(grid, pr, mw),
                 ref_rejection_at_MW_pct=float(100 / (1 + np.exp(-np.interp(np.log10(mw), np.log10(grid), pr)))))
        if Q is not None:
            r['ref_bound90_q20'] = cross(grid, Q[:, 0]); r['ref_bound90_q50'] = cross(grid, Q[:, 1])
        bnds.append(r)
    dA = d[d.model_sets.fillna('').str.contains('A')].sample(120, random_state=0)
    for p, mw, C, pf in [x for x in PF if x[0] in MAIN7]:
        A = design(pd.concat([dA[F].assign(mw=gm, MW_g_mol=mw, carbon_number=C, PFSA=pf) for gm in gpd]), model)
        pr, _ = predict(m, A); pdv = pr.reshape(len(gpd), len(dA)).mean(1)
        for gm, v in zip(gpd, pdv):
            curves.append(dict(model=NAMES[model], kind='partial dependence', fold='all', PFAS=p, MWCO=gm, logit=v, rejection_pct=100 / (1 + np.exp(-v))))
        r = [b_ for b_ in bnds if b_['PFAS'] == p][0]; r['pd_bound90'] = cross(gpd, pdv); r['pd_dependence'] = dep(gpd, pdv, mw)
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
        mk = fitm(tr)
        for p, mw, C, pf in [x for x in PF if x[0] in MAIN7]:
            pr, _ = predict(mk, rows_for(mw, C, pf, grid))
            r = [b_ for b_ in bnds if b_['PFAS'] == p][0]; r[f'fold{k}_bound90'] = cross(grid, pr); r[f'fold{k}_dependence'] = dep(grid, pr, mw)
        print(model, 'fold', k, flush=True)
    CACHE.mkdir(exist_ok=True)
    pd.DataFrame(curves).to_csv(CACHE / f'{model}_curves.csv', index=False)
    pd.DataFrame(bnds).to_csv(CACHE / f'{model}_bounds.csv', index=False)


def summarise():
    DB = pd.read_csv(out('design_bounds_with_CI.csv')); DB = DB[DB.target_pct == 90]
    FT = pd.read_csv(out('design_fits.csv')).set_index('model')
    BQ = pd.read_csv(out('design_boot_quantiles.csv'))
    sl = BQ[(BQ.target_pct == 90) & (BQ.PFAS == 'PFOA')].set_index('model')[['slope_lo', 'slope_hi']]
    rows, curves = [], []
    for model in mc.MODELS:
        f = CACHE / f'{model}_bounds.csv'
        if not f.exists():
            continue
        A = pd.read_csv(f); curves.append(pd.read_csv(CACHE / f'{model}_curves.csv'))
        for _, r in A.iterrows():
            mb = DB[(DB.model == 'B') & (DB.PFAS == r.PFAS)].iloc[0]; ma = DB[(DB.model == 'A_excl_nominal') & (DB.PFAS == r.PFAS)].iloc[0]
            m0 = DB[(DB.model == 'A') & (DB.PFAS == r.PFAS)].iloc[0]
            fold = [r.get(f'fold{k}_bound90', np.nan) for k in range(5)]
            o = dict(ML_model=r.model, PFAS=r.PFAS, MW=r.MW, B_median_MWCO=mb.MWCO_median, B_CI95_lo=mb.median_CI95_boot_lo, B_CI95_hi=mb.median_CI95_boot_hi,
                     B_q80=mb.MWCO_q80, A_excl_nominal_median_MWCO=ma.MWCO_median, A_excl_nominal_CI95_lo=ma.median_CI95_boot_lo,
                     A_excl_nominal_CI95_hi=ma.median_CI95_boot_hi, A_median_MWCO=m0.MWCO_median, A_CI95_lo=m0.median_CI95_boot_lo,
                     A_CI95_hi=m0.median_CI95_boot_hi, ML_ref_bound90=r.ref_bound90, ML_pd_bound90=r.get('pd_bound90', np.nan),
                     ML_fold_min=np.nanmin(fold) if not all(pd.isna(fold)) else np.nan, ML_fold_max=np.nanmax(fold) if not all(pd.isna(fold)) else np.nan,
                     ML_ref_dependence=r.ref_dependence, ML_pd_dependence=r.get('pd_dependence', np.nan), B_slope=FT.loc['B', 'slope'],
                     B_slope_boot_lo=sl.loc['B', 'slope_lo'], B_slope_boot_hi=sl.loc['B', 'slope_hi'],
                     A_excl_nominal_slope=FT.loc['A_excl_nominal', 'slope'], A_slope=FT.loc['A', 'slope'], ML_ref_rejection_at_MW_pct=r.ref_rejection_at_MW_pct)
            if 'ref_bound90_q20' in r:
                o['TabPFN_q20_bound90'] = r.ref_bound90_q20; o['TabPFN_q50_bound90'] = r.ref_bound90_q50
            o['bound_in_B_CI'] = bool(mb.median_CI95_boot_lo <= r.ref_bound90 <= mb.median_CI95_boot_hi)
            o['pd_bound_in_B_CI'] = bool(mb.median_CI95_boot_lo <= o['ML_pd_bound90'] <= mb.median_CI95_boot_hi) if pd.notna(o['ML_pd_bound90']) else np.nan
            o['bound_in_A_excl_nominal_CI'] = bool(ma.median_CI95_boot_lo <= r.ref_bound90 <= ma.median_CI95_boot_hi)
            o['bound_in_A_CI'] = bool(m0.median_CI95_boot_lo <= r.ref_bound90 <= m0.median_CI95_boot_hi)
            o['dependence_in_B_CI'] = bool(sl.loc['B', 'slope_lo'] <= r.ref_dependence <= sl.loc['B', 'slope_hi'])
            rows.append(o)
    T = pd.DataFrame(rows); T.to_csv(out('agreement_bounds.csv'), index=False)
    pd.concat(curves).to_csv(out('agreement_curves.csv.gz'), index=False)
    Tm = T[T.PFAS.isin(MAIN7)]
    S = Tm.groupby('ML_model').agg(PFAS_compared=('PFAS', 'size'), bound_in_B_CI=('bound_in_B_CI', 'sum'), pd_bound_in_B_CI=('pd_bound_in_B_CI', 'sum'),
                                   bound_in_A_excl_nominal_CI=('bound_in_A_excl_nominal_CI', 'sum'),
                                   bound_in_A_CI=('bound_in_A_CI', 'sum'), dependence_in_B_CI=('dependence_in_B_CI', 'sum'),
                                   median_ref_dependence=('ML_ref_dependence', 'median'), min_ref_dependence=('ML_ref_dependence', 'min'),
                                   max_ref_dependence=('ML_ref_dependence', 'max')).reset_index()
    S.to_csv(out('agreement_summary.csv'), index=False)
    pd.set_option('display.width', 300)
    print(Tm[['ML_model', 'PFAS', 'B_median_MWCO', 'B_CI95_lo', 'B_CI95_hi', 'ML_ref_bound90', 'ML_pd_bound90', 'ML_ref_dependence', 'bound_in_B_CI']].round(2).to_string(index=False))
    print(S.round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default='ridge,rf,xgb,svr,tabpfn')
    ap.add_argument('--tabpfn-model', default=None)
    ap.add_argument('--summary-only', action='store_true')
    a = ap.parse_args()
    if a.tabpfn_model:
        os.environ['TABPFN_MODEL_PATH'] = a.tabpfn_model; mc.TABPFN_PATH['path'] = a.tabpfn_model
    if not a.summary_only:
        for model in [m for m in a.models.split(',') if m]:
            run(model)
    summarise()


if __name__ == '__main__':
    main()
