"""Step 16: design MWCO for other targets and concentrations, validation at other targets, feed concentration and permeance.

All analyses reuse model B (step 2), its cluster bootstrap resamples (step 3) and its leave-one-study-out refits (step 4).
  * Design MWCO for target rejections of 90 to 99% (Eq. (3)), with percentile 95% CIs from the bootstrap resamples; the
    common factor by which a higher target divides the 90% value; the highest target for which the design MWCO stays
    within the MWCO range of model B.
  * Design MWCO for a feed concentration and a target permeate concentration, T = 1 - C_permeate / C_feed.
  * Feed concentration of the PFAS: distribution in model B, coefficient when added to model B, and the effect within
    the same membrane and PFAS (centred within series; standard errors clustered by study), as for the feed-water
    factors of step 7.
  * Held-out predictions (Eq. (4)) for targets of 80 to 99%: observed and predicted shares, Brier score, calibration
    slope, bins of predicted probability and records at or below the design MWCO of the target.
  * Median predicted rejection on a grid of MWCO and feed pH (contour map) for PFBA and PFOA.
  * Pure water permeance: membrane-level medians, correlation with MWCO, slope within studies and log10 permeance as a
    covariate of model B; median observed PFOA rejection by membrane.

Outputs: results/target_design_mwco.csv, target_factors.csv, target_feed_scenarios.csv, feed_conc_effect.csv,
         loso_targets.csv, loso_targets_bins.csv, contour_points.csv, permeance_membranes.csv, permeance_pfoa.csv,
         permeance_summary.csv
Seeds: bootstrap of the observed minus predicted share over studies 1.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403
import statsmodels.api as sm  # noqa: E402
from scipy.stats import pearsonr, spearmanr, t as tdist  # noqa: E402

TARGETS16 = (0.90, 0.95, 0.97, 0.98, 0.99)
LOSO_TARGETS = (0.80, 0.90, 0.95, 0.97, 0.99)
lg = lambda T: np.log(T / (1 - T))


def mwco_T(c, mw, C, pf, T, ph=7.0):
    """MWCO at which the median predicted rejection equals T (negatively charged membrane, single feed pH)."""
    x = c['Intercept'] + c['PFSA'] * pf + c['carbon_number'] * C + c['pH_c'] * (ph - 7)
    return mw / 10 ** ((lg(T) - x) / c['ratio'])


def design_targets(fe, BA, lo_mw, hi_mw):
    rows, fac = [], []
    for p, mw, C, pf in PF:
        for T in TARGETS16:
            dr = mwco_T(BA, mw, C, pf, T); med = float(mwco_T(fe, mw, C, pf, T))
            rows.append(dict(PFAS=p, target_pct=round(100 * T), design_MWCO=med, CI95_boot_lo=np.percentile(dr, 2.5), CI95_boot_hi=np.percentile(dr, 97.5),
                             within_MWCO_range=bool(lo_mw <= med <= hi_mw)))
        x = fe['Intercept'] + fe['PFSA'] * pf + fe['carbon_number'] * C + fe['ratio'] * np.log10(mw / lo_mw); Tmax = 1 / (1 + np.exp(-x))
        fac.append(dict(item='highest target within MWCO range (%)', PFAS=p, value=100 * Tmax, feed_for_4_ngL=4 / (1 - Tmax)))
    for T in TARGETS16[1:]:
        d = 10 ** ((lg(T) - lg(0.9)) / BA['ratio'])
        fac.append(dict(item=f'factor relative to 90%, target {round(100 * T)}%', PFAS='all', value=10 ** ((lg(T) - lg(0.9)) / fe['ratio']), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    pd.DataFrame(rows).to_csv(out('target_design_mwco.csv'), index=False); pd.DataFrame(fac).to_csv(out('target_factors.csv'), index=False)
    rows = []
    for p, mw, C, pf in [x for x in PF if x[0] in ('PFOA', 'PFOS')]:
        for ct in (4, 10, 100):
            for cf in (10, 20, 40, 70, 100, 200, 400, 1000):
                T = 1 - ct / cf
                if T < 0.5: continue
                dr = mwco_T(BA, mw, C, pf, T)
                rows.append(dict(PFAS=p, target_permeate_ngL=ct, feed_ngL=cf, required_rejection_pct=100 * T, design_MWCO=float(mwco_T(fe, mw, C, pf, T)),
                                 CI95_boot_lo=np.percentile(dr, 2.5), CI95_boot_hi=np.percentile(dr, 97.5)))
    pd.DataFrame(rows).to_csv(out('target_feed_scenarios.csv'), index=False)


def feed_concentration(s, f, fe):
    rows = []
    fc = num(s.feed_conc_ug_L); q = fc.quantile([.25, .5, .75])
    rows.append(dict(item='model B: feed concentration (ug/L)', records=int(fc.notna().sum()), studies=s[fc.notna()].study_id.nunique(), median=q[.5], q25=q[.25], q75=q[.75],
                     records_below_1=int((fc < 1).sum()), studies_below_1=s[fc < 1].study_id.nunique()))
    sc = s.assign(lc=np.log10(fc)); sc = sc[sc.lc.notna()]; ff = f
    for t in ('pos', 'neu', 'pH_miss'):
        if sc[t].nunique() < 2: ff = ff.replace('+' + t, '')
    m = smf.mixedlm(ff + '+lc', sc, groups=sc.study_id).fit(); rng_ = sc.groupby('study_id').lc.agg(lambda x: x.max() - x.min())
    rows.append(dict(item='model B plus log10 feed concentration: coefficient', records=len(sc), studies=sc.study_id.nunique(), estimate=m.fe_params['lc'], se=m.bse['lc'],
                     studies_with_1_log_range=int((rng_ >= 1).sum())))
    R = load_records(); d = R[R.in_within_membrane_set == 'Yes'].copy()
    p = d.rejection_pct.clip(0.5, 99.5) / 100; d['y'] = np.log(p / (1 - p)); d['lc'] = np.log10(num(d.feed_conc_ug_L)); d['grp'] = d.membrane_id.astype(str) + '|' + d.PFAS.astype(str)
    g = d[d.lc.notna()].groupby('grp').filter(lambda t: t.lc.nunique() > 1).copy()
    for c in ('lc', 'y'): g[c + '_d'] = g[c] - g.groupby('grp')[c].transform('mean')
    mo = smf.ols('y_d~lc_d-1', g).fit(cov_type='cluster', cov_kwds={'groups': g.study_id}); G = g.study_id.nunique(); tq = float(tdist.ppf(0.975, G - 1))
    per = g.groupby('study_id').apply(lambda t: np.polyfit(t.lc_d, t.y_d, 1)[0])
    b = mo.params.lc_d
    rows.append(dict(item='within membrane and PFAS: effect per log10 feed concentration', records=len(g), studies=G, estimate=b, se=mo.bse.lc_d, lo=b - tq * mo.bse.lc_d, hi=b + tq * mo.bse.lc_d,
                     studies_increase=int((per > 0).sum()), studies_decrease=int((per < 0).sum()), conc_min_ugL=10 ** g.lc.min(), conc_max_ugL=10 ** g.lc.max()))
    k = 10 ** (-b * 3 / fe['ratio'])
    rows.append(dict(item='design MWCO factor if the within-membrane effect held over 3 log units', estimate=k, PFOA_90=float(mwco_T(fe, 414.07, 8, 0, 0.9)) * k))
    pd.DataFrame(rows).to_csv(out('feed_conc_effect.csv'), index=False)


def cal_slope(g):
    pp = g.p.clip(1e-4, 1 - 1e-4); lp = np.log(pp / (1 - pp))
    m = sm.GLM(g.o.astype(float).values, sm.add_constant(lp.values), family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.study)[0]})
    return m.params[1], m.bse[1]


def loso_targets():
    L = pd.read_csv(out('loso_records.csv.gz')); g = L[L.model == 'B'].copy(); rng = np.random.default_rng(1)
    rows, bins = [], []
    for T in LOSO_TARGETS:
        g['p'] = norm.cdf((g.eta - lg(T)) / g.sd_tot); g['o'] = g.rej >= 100 * T
        cs, cse = cal_slope(g)
        S = g.groupby('study').agg(n=('o', 'size'), o=('o', 'sum'), p=('p', 'sum'))
        idx = rng.integers(0, len(S), (2000, len(S))); dd = (S.o.values[idx].sum(1) - S.p.values[idx].sum(1)) / S.n.values[idx].sum(1)
        hi_ = g[g.p >= 0.8]; at = g[g.p >= 0.5]
        rows.append(dict(target_pct=round(100 * T), records=len(g), studies=g.study.nunique(), obs=g.o.mean(), pred=g.p.mean(), diff=g.o.mean() - g.p.mean(),
                         diff_CI95_lo=np.percentile(dd, 2.5), diff_CI95_hi=np.percentile(dd, 97.5), brier=((g.p - g.o) ** 2).mean(), brier_null=((g.o.mean() - g.o) ** 2).mean(),
                         cal_slope=cs, cal_slope_lo=cs - 1.96 * cse, cal_slope_hi=cs + 1.96 * cse,
                         records_p80=len(hi_), studies_p80=hi_.study.nunique(), obs_p80=hi_.o.mean(), pred_p80=hi_.p.mean(),
                         records_at_or_below_design=len(at), studies_at_or_below_design=at.study.nunique(), obs_at_or_below_design=at.o.mean(), pred_at_or_below_design=at.p.mean(),
                         records_reaching=int(g.o.sum()), studies_reaching=g[g.o].study.nunique()))
        g['bin'] = pd.cut(g.p, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
        for bn, s_ in g.groupby('bin', observed=True):
            bins.append(dict(target_pct=round(100 * T), bin=str(bn), records=len(s_), studies=s_.study.nunique(), pred=s_.p.mean(), obs=s_.o.mean()))
    V = pd.DataFrame(rows); V['brier_skill'] = 1 - V.brier / V.brier_null
    V.to_csv(out('loso_targets.csv'), index=False); pd.DataFrame(bins).to_csv(out('loso_targets_bins.csv'), index=False)
    print(V[['target_pct', 'obs', 'pred', 'brier', 'cal_slope', 'obs_p80', 'pred_p80']].round(3).to_string(index=False))


def contour_points(s):
    """Model B records behind the MWCO x pH map: negatively charged membranes with a single feed pH value."""
    o = s[s.PFAS.isin(['PFBA', 'PFOA']) & (s.pH_miss == 0) & (s.pos == 0)]
    o.assign(feed_pH=o.feed_pH.astype(float))[['record_id', 'study_id', 'PFAS', 'mw', 'feed_pH', 'rejection_pct']].rename(columns={'mw': 'MWCO_Da'}).to_csv(out('contour_points.csv'), index=False)


def permeance(s, f, fe):
    s = s.assign(pwp=num(s.PWP_LMH_bar)); sp = s[s.pwp.notna()].copy(); sp['lp'] = np.log10(sp.pwp)
    M = sp.groupby('membrane_id').agg(study=('study_id', 'first'), MWCO_Da=('mw', 'median'), PWP_LMH_bar=('pwp', 'median'), origin=('membrane_origin', 'first'), records=('y', 'size')).reset_index()
    M.to_csv(out('permeance_membranes.csv'), index=False)
    po = sp[sp.PFAS == 'PFOA'].groupby('membrane_id').agg(PFOA_rejection_median=('rejection_pct', 'median'), PFOA_records=('y', 'size')).reset_index().merge(M, on='membrane_id')
    po.to_csv(out('permeance_pfoa.csv'), index=False)
    rows = []; add = lambda item, **k: rows.append(dict(item=item, **k))
    add('records with permeance', value=len(sp), of=len(s)); add('studies with permeance', value=sp.study_id.nunique(), of=s.study_id.nunique())
    add('membranes with permeance', value=len(M), of=s.membrane_id.nunique())
    for o, g in M.groupby('origin'): add(f'membranes, {o}', value=len(g), r=pearsonr(np.log10(g.MWCO_Da), np.log10(g.PWP_LMH_bar))[0])
    q = M.PWP_LMH_bar.quantile([.25, .5, .75]); add('permeance over membranes: median', value=q[.5], q25=q[.25], q75=q[.75], min=M.PWP_LMH_bar.min(), max=M.PWP_LMH_bar.max())
    r, pv = pearsonr(np.log10(M.MWCO_Da), np.log10(M.PWP_LMH_bar)); add('Pearson r, log10 permeance and log10 MWCO', value=r, p=pv)
    r, pv = spearmanr(M.MWCO_Da, M.PWP_LMH_bar); add('Spearman r, permeance and MWCO', value=r, p=pv)
    M2 = M.groupby('study').filter(lambda t: len(t) > 1).copy()
    M2['a'] = np.log10(M2.MWCO_Da) - np.log10(M2.MWCO_Da).groupby(M2.study).transform('mean'); M2['b'] = np.log10(M2.PWP_LMH_bar) - np.log10(M2.PWP_LMH_bar).groupby(M2.study).transform('mean')
    mm = smf.ols('b~a-1', M2).fit(cov_type='cluster', cov_kwds={'groups': M2.study}); add('within-study slope of log10 permeance on log10 MWCO', value=mm.params.a, se=mm.bse.a, membranes=len(M2), studies=M2.study.nunique())
    ff = f
    for t in ('pos', 'neu', 'pH_miss'):
        if sp[t].nunique() < 2: ff = ff.replace('+' + t, '')
    m0 = smf.mixedlm(ff, sp, groups=sp.study_id).fit(reml=False); m1 = smf.mixedlm(ff + '+lp', sp, groups=sp.study_id).fit(reml=False)
    add('model B plus log10 permeance: coefficient', value=m1.fe_params.lp, se=m1.bse.lp, LR=2 * (m1.llf - m0.llf), size_slope_with=m1.fe_params.ratio, size_slope_without=m0.fe_params.ratio)
    add('membranes with PFOA records', value=len(po), studies=po.study.nunique())
    r, pv = spearmanr(po.MWCO_Da, po.PFOA_rejection_median); add('Spearman r, median PFOA rejection and MWCO', value=r, p=pv)
    r, pv = spearmanr(po.PWP_LMH_bar, po.PFOA_rejection_median); add('Spearman r, median PFOA rejection and permeance', value=r, p=pv)
    for T in (90, 95):
        a = po[po.PFOA_rejection_median >= T]; add(f'membranes with median PFOA rejection >= {T}%', value=len(a), with_permeance_at_least_20=int((a.PWP_LMH_bar >= 20).sum()))
    d95 = float(mwco_T(fe, 414.07, 8, 0, 0.95)); a = M[M.MWCO_Da <= d95]
    add('membranes with MWCO at or below the PFOA design MWCO for 95%', value=len(a), median_permeance=a.PWP_LMH_bar.median(), median_permeance_others=M[M.MWCO_Da > d95].PWP_LMH_bar.median())
    pd.DataFrame(rows).to_csv(out('permeance_summary.csv'), index=False)


def main():
    d = analysis_set(); s, f = model_sets(d)['B']; s = s.reset_index(drop=True)
    m = fit(s, f); fe = m.fe_params
    B = pd.read_csv(out('coef_boot_draws_modelB.csv'))
    BA = {c: B[c].values for c in ('Intercept', 'ratio', 'PFSA', 'carbon_number', 'pH_c')}
    design_targets(fe, BA, s.mw.min(), s.mw.max())
    feed_concentration(s, f, fe)
    loso_targets()
    contour_points(s)
    permeance(s, f, fe)
    print(pd.read_csv(out('target_design_mwco.csv')).query("PFAS in ['PFBA', 'PFOA', 'PFOS']").round(0).to_string(index=False))


if __name__ == '__main__':
    main()
