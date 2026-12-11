"""Step 18: held-out predictions by feed water matrix and the relation of rejection to permeance across membranes.

Feed water matrix (feed_matrix_type of the database: Ultrapure water, Model water, Real water), from the
leave-one-study-out predictions of step 4 (results/loso_records.csv.gz):
  * observed and predicted shares of held-out records reaching 90% rejection and mean residual of logit rejection by
    matrix (models B and A), with checks for model B (laboratory-made membranes at a feed pH of 7.5 or below or not
    single; without the study with most real-water records; number of real-water studies with a negative mean residual);
  * model B with an indicator for real water (maximum likelihood), with and without an indicator for commercial
    membranes, and the resulting design MWCO for 90% rejection with 95% CIs from 1,000 cluster bootstrap resamples of
    studies (seed 42);
  * difference between real water and other feeds within the same membrane and PFAS (analysis set).
95% CIs of differences: percentile intervals from 2,000 bootstrap resamples of the held-out studies (seed 0).

Permeance: slope of logit rejection on log10 pure water permeance with fixed effects for the PFAS and standard errors
clustered by study, for NF and RO records of the analysis set with RO included (same rules as step 14) and for
subsets; the same slope with fixed effects for the study added (within-study slope).

Pore diameter: share of model B records with a reported pore diameter that reached 90% rejection below and at or
above thresholds of 0.4 and 0.8 nm, for PFAS with five or fewer and with eight or more carbon atoms.

Outputs: results/loso_by_feed_matrix.csv, feed_matrix_indicator.csv, permeance_rejection_slopes.csv, pore_threshold_check.csv,
         model_B_value_types.csv (share of approximate rejection values in model set B)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403

rng = np.random.default_rng(0)


def boot(t, fn, nb=2000):
    st = t.study.unique()
    if len(st) < 3:
        return np.nan, np.nan
    grp = {k: v for k, v in t.groupby('study')}
    return tuple(np.percentile([fn(pd.concat([grp[k] for k in rng.choice(st, len(st))])) for _ in range(nb)], [2.5, 97.5]))


def row(model, label, t, **k):
    lo, hi = boot(t, lambda x: x.obs90.mean() - x.p90.mean())
    rlo, rhi = boot(t, lambda x: x.res.mean())
    return dict(model=model, subset=label, records=len(t), studies=t.study.nunique(), obs=t.obs90.mean(), pred=t.p90.mean(),
                diff=t.obs90.mean() - t.p90.mean(), diff_CI95_lo=lo, diff_CI95_hi=hi, mean_residual=t.res.mean(),
                residual_CI95_lo=rlo, residual_CI95_hi=rhi, **k)


def feed_matrix(d):
    L = pd.read_csv(out('loso_records.csv.gz')); x = d.set_index('record_id')
    L['mt'] = L.record_id.map(x.feed_matrix_type); r = L.rej.clip(.5, 99.5) / 100; L['res'] = np.log(r / (1 - r)) - L.eta
    rows = []
    for mname in ('B', 'A'):
        g = L[L.model == mname]
        for mt in ('Ultrapure water', 'Model water', 'Real water'):
            rows.append(row(mname, mt, g[g.mt == mt]))
    g = L[L.model == 'B'].copy(); ph = g.pH.astype(float) if g.pH.dtype != object else num(g.pH)
    g['alk'] = ph > 7.5; g['com'] = g.origin == 'Commercial'; rw = g[g.mt == 'Real water']
    top = rw.study.value_counts().index[0]; sm = rw.groupby('study').res.mean(); low = sm.idxmin(); neg = int((sm < 0).sum())
    rows += [row('B', 'Real water: without the study with most records', rw[rw.study != top], note=f'{top}; share of real-water records {(rw.study == top).mean():.3f}'),
             row('B', 'Real water: without the study with the lowest mean residual', rw[rw.study != low], note=f'{low}; share of real-water records {(rw.study == low).mean():.3f}; mean residual {sm[low]:.2f}'),
             row('B', 'Real water: laboratory-made membranes, feed pH 7.5 or below or not single', rw[~rw.alk & ~rw.com]),
             row('B', 'Real water: commercial membranes', rw[rw.com]),
             row('B', 'Not real water: commercial membranes', g[(g.mt != 'Real water') & g.com]),
             dict(model='B', subset='Real water: studies with a negative mean residual', studies=rw.study.nunique(), records=neg)]
    pd.DataFrame(rows).to_csv(out('loso_by_feed_matrix.csv'), index=False)


def indicator_boot(s, f, reps=1000, seed=42):
    """Cluster bootstrap by study of the model with the real-water indicator (as in step 3: studies resampled with
    replacement, each copy with its own random intercept; maximum likelihood). Resamples without a real-water study or
    with a failed fit are left out. Returns the 2.5th and 97.5th percentiles, the number of resamples used and the
    share of resamples with a negative indicator coefficient (design MWCO lower in real water than in the other feeds)."""
    r = np.random.default_rng(seed); st = s.study_id.unique(); grp = {k: v for k, v in s.groupby('study_id')}; R = []
    for _ in range(reps):
        bs = pd.concat([grp[sid].assign(study_id=f'{sid}_{k}') for k, sid in enumerate(r.choice(st, len(st), replace=True))])
        if bs.real.nunique() < 2:
            continue
        try:
            fe = fit(bs, f + '+real', reml=False).fe_params
        except Exception:
            continue
        q = {'coef': fe.real}
        for p, mw, C, pf in PF:
            x = fe.Intercept + fe.PFSA * pf + fe.carbon_number * C
            q['syn|' + p] = mw / 10 ** ((np.log(9) - x) / fe.ratio); q['real|' + p] = mw / 10 ** ((np.log(9) - x - fe.real) / fe.ratio)
            q['rs|' + p] = q['real|' + p] / q['syn|' + p]
        R.append(q)
    B = pd.DataFrame(R)
    return pd.DataFrame({'lo': B.quantile(.025), 'hi': B.quantile(.975)}), len(B), float((B.coef < 0).mean())


def indicator(d):
    s, f = model_sets(d)['B']; s = s.reset_index(drop=True)
    s['real'] = (s.feed_matrix_type == 'Real water').astype(float); s['com'] = (s.membrane_origin == 'Commercial').astype(float)
    m0 = smf.mixedlm(f, s, groups=s.study_id).fit(reml=False); m1 = smf.mixedlm(f + '+real', s, groups=s.study_id).fit(reml=False)
    m2 = smf.mixedlm(f + '+real+com', s, groups=s.study_id).fit(reml=False); fe = m1.fe_params; fe0 = fit(s, f).fe_params
    rows = [dict(item='real-water records in model set B', value=int(s.real.sum()), studies=s[s.real == 1].study_id.nunique()),
            dict(item='indicator coefficient', value=fe.real, se=m1.bse.real, LR=2 * (m1.llf - m0.llf)),
            dict(item='indicator coefficient with commercial indicator', value=m2.fe_params.real, se=m2.bse.real),
            dict(item='commercial indicator in the same model', value=m2.fe_params.com, se=m2.bse.com)]
    Bq, reps, neg = indicator_boot(s, f)
    rows[1].update(CI95_boot_lo=Bq.loc['coef', 'lo'], CI95_boot_hi=Bq.loc['coef', 'hi'], boot_reps=reps, boot_share_negative=neg)
    for p, mw, C, pf in PF:
        x = fe.Intercept + fe.PFSA * pf + fe.carbon_number * C; x1 = fe0.Intercept + fe0.PFSA * pf + fe0.carbon_number * C
        syn = mw / 10 ** ((np.log(9) - x) / fe.ratio); real = mw / 10 ** ((np.log(9) - x - fe.real) / fe.ratio)
        rows.append(dict(item='design MWCO, 90%: ' + p, value=real, synthetic=syn, main_model=mw / 10 ** ((np.log(9) - x1) / fe0.ratio), real_over_main=real / (mw / 10 ** ((np.log(9) - x1) / fe0.ratio)),
                         CI95_boot_lo=Bq.loc['real|' + p, 'lo'], CI95_boot_hi=Bq.loc['real|' + p, 'hi'], synthetic_CI95_boot_lo=Bq.loc['syn|' + p, 'lo'],
                         synthetic_CI95_boot_hi=Bq.loc['syn|' + p, 'hi'], real_over_synthetic=real / syn, real_over_synthetic_CI95_boot_lo=Bq.loc['rs|' + p, 'lo'],
                         real_over_synthetic_CI95_boot_hi=Bq.loc['rs|' + p, 'hi'], boot_reps=reps))
    # real water against other feeds within the same membrane and PFAS (analysis set), as for the factors of step 7
    a = d.copy(); a['real'] = (a.feed_matrix_type == 'Real water').astype(float); k = ['study_id', 'membrane_id', 'PFAS']
    g = a.groupby(k).filter(lambda q: q.real.nunique() == 2).copy()
    g['yc'] = g.y - g.groupby(k).y.transform('mean'); g['rc'] = g.real - g.groupby(k).real.transform('mean')
    w = smf.ols('yc ~ rc - 1', g).fit(cov_type='cluster', cov_kwds={'groups': g.study_id})
    sm = g.groupby(k + ['real']).y.mean().unstack(); sm = (sm[1.0] - sm[0.0]).groupby(level=0).mean()
    rows.append(dict(item='real water within the same membrane and PFAS', value=w.params.rc, se=w.bse.rc, studies=g.study_id.nunique(),
                     records=len(g), studies_negative=int((sm < 0).sum())))
    pd.DataFrame(rows).to_csv(out('feed_matrix_indicator.csv'), index=False)


def permeance(d):
    idB = set(model_sets(d)['B'][0].record_id)
    T = analysis_set(include_ro(load_records())); T = T[T.membrane_class.isin(['NF', 'RO'])].copy()
    T['pwp'] = num(T.PWP_LMH_bar); T = T[T.pwp > 0].copy(); T['lA'] = np.log10(T.pwp)
    T['inB'] = T.record_id.isin(idB); T['com'] = T.membrane_origin == 'Commercial'; nf = T.membrane_class == 'NF'
    rows = []
    for lab, t in [('NF and RO', T), ('RO', T[~nf]), ('NF', T[nf]), ('NF, commercial', T[nf & T.com]), ('NF, laboratory-made', T[nf & ~T.com]),
                   ('NF, model set B', T[T.inB]), ('NF, not in model set B', T[nf & ~T.inB])]:
        m = smf.ols('y ~ lA + C(PFAS)', t).fit(cov_type='cluster', cov_kwds={'groups': t.study_id}); lo, hi = m.conf_int().loc['lA']
        w = smf.ols('y ~ lA + C(PFAS) + C(study_id)', t).fit(cov_type='cluster', cov_kwds={'groups': t.study_id})
        rows.append(dict(subset=lab, records=len(t), membranes=t.membrane_id.nunique(), studies=t.study_id.nunique(), slope=m.params['lA'], se=m.bse['lA'],
                         CI95_lo=lo, CI95_hi=hi, within_study_slope=w.params['lA'], within_study_se=w.bse['lA'],
                         median_permeance=t.pwp.median(), median_rejection_pct=t.rejection_pct.median()))
    pd.DataFrame(rows).to_csv(out('permeance_rejection_slopes.csv'), index=False)


def pore_threshold(d):
    """Share of model B records reaching 90% rejection below and at or above a pore diameter threshold, by chain length."""
    s = model_sets(d)['B'][0].copy(); s['pore'] = num(s.pore_nm); t = s[s.pore.notna()].copy(); t['r90'] = t.rejection_pct >= 90
    rows = [dict(item='records with a reported pore diameter', records=len(t), membranes=t.membrane_id.nunique(), studies=t.study_id.nunique())]
    for th in (0.4, 0.8):
        for lab, c in [('C <= 5', t.carbon_number <= 5), ('C >= 8', t.carbon_number >= 8)]:
            for side, q in [('below', t.pore < th), ('at or above', t.pore >= th)]:
                g = t[q & c]; rows.append(dict(item=f'{lab}, pore diameter {side} {th} nm', records=len(g), studies=g.study_id.nunique(), share_reaching_90=g.r90.mean()))
        pm = t[t.PFAS == 'PFOA'].groupby('membrane_id').agg(pore=('pore', 'median'), rej=('rejection_pct', 'median'), st=('study_id', 'first')); big = pm[pm.pore >= th]
        rows.append(dict(item=f'PFOA membranes with pore diameter at or above {th} nm', membranes=len(big), studies=big.st.nunique(), share_reaching_90=(big.rej >= 90).mean(), records=int((big.rej >= 90).sum())))
    pd.DataFrame(rows).to_csv(out('pore_threshold_check.csv'), index=False)


def value_types(d):
    """Share of approximate rejection values (nearly all digitized from figures) in model set B."""
    s = model_sets(d)['B'][0]; n = s.rejection_type.value_counts()
    pd.DataFrame([dict(rejection_type=k, records=int(v), share=v / len(s), studies=s[s.rejection_type == k].study_id.nunique()) for k, v in n.items()]).to_csv(out('model_B_value_types.csv'), index=False)


def main():
    d = analysis_set()
    feed_matrix(d); indicator(d); permeance(d); pore_threshold(d); value_types(d)
    pd.set_option('display.width', 250)
    for n in ('loso_by_feed_matrix.csv', 'feed_matrix_indicator.csv', 'permeance_rejection_slopes.csv', 'pore_threshold_check.csv', 'model_B_value_types.csv'): print(pd.read_csv(out(n)).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
