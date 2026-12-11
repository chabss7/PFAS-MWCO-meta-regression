"""Step 3: cluster bootstrap by study of the MWCO design values.

Studies are resampled with replacement (1,000 resamples per model; a study drawn k times enters with k distinct
identifiers so that each copy receives its own random intercept) and the mixed model is refitted to each resample.
Percentile 95% confidence intervals are reported for the MWCO at the median prediction, the plug-in prediction bounds
(80, 90 and 95%), the predictive probability of reaching the target at MWCO = MW, the size slope and the variance
components, and for every fixed effect of each model.

Usage: python scripts/03_bootstrap_ci.py [--reps 1000] [--jobs 1]
The resamples are drawn in a fixed order (models B, A, C, A_excl_nominal; seed 42) before fitting, so the results do
not depend on the number of parallel jobs.

Outputs: results/design_boot_quantiles.csv  percentile limits by model, PFAS and target
         results/design_bounds_with_CI.csv  design_bounds.csv of step 2 with the bootstrap limits added
         results/coef_boot_quantiles.csv    percentile limits of the fixed effects by model
         results/coef_boot_draws_modelB.csv fixed effects of every resample of model B
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403

SEED = 42
BOOT_ORDER = ['B', 'A', 'C', 'A_excl_nominal']
_V = {}


def _init():
    _V.update(model_sets(analysis_set()))


def one_rep(job):
    """Refit one bootstrap resample; returns a list of result rows (empty if the fit fails)."""
    name, i, pick = job
    s, f = _V[name]
    bs = pd.concat([s[s.study_id == sid].assign(study_id=f'{sid}_{k}') for k, sid in enumerate(pick)])
    try:
        m = fit(bs, f)
    except Exception:
        return []
    su, se, st = sds(m); fe = m.fe_params
    coefs = {'fe_' + k: v for k, v in fe.items()}
    rows = []
    for p, mw, C, pf in PF:
        for t in TARGETS:
            rows.append(dict(model=name, rep=i, PFAS=p, target_pct=int(round(t * 100)), conv=bool(m.converged), slope=fe['ratio'], sd_u=su, sd_e=se,
                             typ=bound(fe, st, mw, C, pf, t, 0.5), a80=bound(fe, st, mw, C, pf, t, 0.8), a90=bound(fe, st, mw, C, pf, t, 0.9),
                             a95=bound(fe, st, mw, C, pf, t, 0.95), p_at_MW=float(p_new(m, mw, C, pf, mw, t)), **coefs))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reps', type=int, default=1000)
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    _init()
    rng = np.random.default_rng(SEED)
    jobs = []
    for name in BOOT_ORDER:
        studies = _V[name][0].study_id.unique()
        for i in range(a.reps):
            jobs.append((name, i, rng.choice(studies, len(studies), replace=True)))
    if a.jobs > 1:
        with Pool(a.jobs, initializer=_init) as pool:
            res = pool.map(one_rep, jobs, chunksize=20)
    else:
        res = [one_rep(j) for j in jobs]
    fails = sum(1 for r in res if not r)
    Bd = pd.DataFrame([x for r in res for x in r])
    agg = {}
    for c in ['typ', 'a80', 'a90', 'a95', 'p_at_MW', 'slope', 'sd_u', 'sd_e']:
        agg[c + '_lo'] = (c, lambda x: x.quantile(.025))
        agg[c + '_hi'] = (c, lambda x: x.quantile(.975))
    q = Bd.groupby(['model', 'PFAS', 'target_pct']).agg(reps=('rep', 'nunique'), nonconv=('conv', lambda x: int((~x).sum())), **agg).reset_index()
    q = q.rename(columns={'typ_lo': 'median_CI95_boot_lo', 'typ_hi': 'median_CI95_boot_hi'})
    q['_o'] = q.model.map(MODEL_ORDER.index)
    q = q.sort_values(['_o', 'PFAS', 'target_pct']).drop(columns='_o')
    fe_cols = [c for c in Bd.columns if c.startswith('fe_')]
    q.drop(columns=[c for c in q.columns if c.startswith('fe_')]).to_csv(out('design_boot_quantiles.csv'), index=False)
    # fixed effects: one row per resample; terms absent from a resample (indicator constant in it) are left out
    Cf = Bd.drop_duplicates(['model', 'rep'])[['model', 'rep'] + fe_cols].melt(id_vars=['model', 'rep'], var_name='term').dropna()
    Cf['term'] = Cf.term.str[3:]
    cq = Cf.groupby(['model', 'term']).value.agg(boot_lo=lambda x: x.quantile(.025), boot_hi=lambda x: x.quantile(.975), reps='count').reset_index()
    cq.assign(_o=cq.model.map(MODEL_ORDER.index)).sort_values(['_o', 'term']).drop(columns='_o').to_csv(out('coef_boot_quantiles.csv'), index=False)
    # fixed effects of every resample of model B (used by step 16 for design values at other targets)
    Dr = Bd[Bd.model == 'B'].drop_duplicates(['model', 'rep'])[['model', 'rep'] + fe_cols]
    Dr.rename(columns={c: c[3:] for c in fe_cols}).to_csv(out('coef_boot_draws_modelB.csv'), index=False)
    B = pd.read_csv(out('design_bounds.csv'))
    B.merge(q, on=['model', 'PFAS', 'target_pct'], how='left').to_csv(out('design_bounds_with_CI.csv'), index=False)
    print('failed fits:', fails)
    print(q[q.target_pct == 90][['model', 'PFAS', 'reps', 'median_CI95_boot_lo', 'median_CI95_boot_hi', 'slope_lo', 'slope_hi']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
