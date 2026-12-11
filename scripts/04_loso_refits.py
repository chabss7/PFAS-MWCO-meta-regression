"""Step 4: leave-one-study-out (LOSO) refits of the mixed models A, B and C.

Each study is held out in turn and the model is refitted to the remaining studies.
(1) Out-of-study evaluation: for every held-out record (own covariates; a charge class absent from the training studies
    is treated as the reference class) the predictive probability of reaching 90% rejection (sigma_tot of the refit) and
    whether its MWCO lies at or below the median-prediction MWCO and the 80% plug-in bound of the refit.
    Summaries: observed versus predicted share reaching 90% (difference with a 95% cluster-bootstrap CI, 2,000 resamples
    of studies, seed 0), Brier score, calibration slope (logistic regression of the outcome on the logit of the predicted
    probability with cluster-robust standard errors by study), calibration bins and results by carbon number.
(2) Stability of the design values at the reference conditions over the LOSO refits.

Outputs: results/loso_records.csv.gz, loso_refits.csv, loso_validation.csv, loso_calibration_bins.csv, loso_by_carbon.csv,
         loso_bound_stability.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403
import statsmodels.api as sm  # noqa: E402

L9 = np.log(9)
rng = np.random.default_rng(0)


def boot_stat(s, stat, nb=2000):
    """Percentile 95% interval of a statistic over cluster-bootstrap resamples of studies."""
    st = s.study.unique(); grp = {k: v for k, v in s.groupby('study')}; B = []
    for _ in range(nb):
        x = pd.concat([grp[k] for k in rng.choice(st, len(st))]); B.append(stat(x))
    return np.percentile(B, [2.5, 97.5])


boot_diff = lambda s: boot_stat(s, lambda x: x.obs90.mean() - x.p90.mean())
boot_obs = lambda s: boot_stat(s, lambda x: x.obs90.mean())


def cal_slope(g):
    """Calibration slope with cluster-robust standard error by study."""
    pp = g.p90.clip(1e-4, 1 - 1e-4); lp = np.log(pp / (1 - pp))
    m = sm.GLM(g.obs90.astype(float).values, sm.add_constant(lp.values), family=sm.families.Binomial()).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(g.study)[0]})
    return m.params[1], m.bse[1]


def main():
    d = analysis_set(); V = model_sets(d)
    res, refits = [], []
    for name in ['A', 'B', 'C']:
        s, f = V[name]
        for sid in s.study_id.unique():
            tr = s[s.study_id != sid]; te = s[s.study_id == sid]
            m = fit(tr, f); fe = m.fe_params; su, se, st = sds(m)
            X = te.copy(); X['Intercept'] = 1.0
            eta = sum(fe[k] * X[k] for k in fe.index)
            p90 = norm.cdf((eta - L9) / st)
            r_typ = (L9 - (eta - fe.ratio * te.ratio)) / fe.ratio
            r_80 = (L9 + norm.ppf(.8) * st - (eta - fe.ratio * te.ratio)) / fe.ratio
            res.append(pd.DataFrame({'model': name, 'study': sid, 'record_id': te.record_id.values, 'PFAS': te.PFAS.values, 'carbon_number': te.carbon_number.values,
                                     'origin': te.membrane_origin.astype(str).values, 'pH': te.feed_pH.values, 'rej': te.rejection_pct.values,
                                     'obs90': (te.rejection_pct >= 90).values, 'p90': np.asarray(p90), 'eta': np.asarray(eta), 'sd_tot': st,
                                     'below_typ': (te.mw <= te.MW_g_mol / 10 ** r_typ).values, 'below_80': (te.mw <= te.MW_g_mol / 10 ** r_80).values}))
            r = dict(model=name, study_left_out=sid, records_removed=len(te), converged=m.converged, slope=fe.ratio, sd_u=su, sd_e=se)
            for p, mw, C, pf in PF:
                r[f'{p} median'] = bound(fe, st, mw, C, pf, .9, .5); r[f'{p} q80'] = bound(fe, st, mw, C, pf, .9, .8)
            refits.append(r)
        print(name, 'done', flush=True)
    R = pd.concat(res); R.to_csv(out('loso_records.csv.gz'), index=False)
    RF = pd.DataFrame(refits); RF.to_csv(out('loso_refits.csv'), index=False)
    rows, cal, byc = [], [], []
    for name, g in R.groupby('model'):
        cs, cse = cal_slope(g)
        rows.append(dict(model=name, subset='all held-out records', records=len(g), studies=g.study.nunique(), obs=g.obs90.mean(), pred=g.p90.mean(),
                         diff=g.obs90.mean() - g.p90.mean(), brier=((g.p90 - g.obs90) ** 2).mean(), brier_null=((g.obs90.mean() - g.obs90) ** 2).mean(),
                         cal_slope=cs, cal_slope_lo=cs - 1.96 * cse, cal_slope_hi=cs + 1.96 * cse))
        for lab, mask in [('MWCO at or below 80% bound', g.below_80), ('MWCO at or below median-prediction MWCO', g.below_typ),
                          ('MWCO above median-prediction MWCO', ~g.below_typ),
                          ('at or below 80% bound, carbon number >= 7', g.below_80 & (g.carbon_number >= 7)),
                          ('at or below 80% bound, carbon number <= 6', g.below_80 & (g.carbon_number <= 6)),
                          ('at or below 80% bound, commercial', g.below_80 & g.origin.str.startswith('Commercial')),
                          ('at or below 80% bound, laboratory-made', g.below_80 & ~g.origin.str.startswith('Commercial')),
                          ('at or below 80% bound, feed pH > 7.5', g.below_80 & (g.pH > 7.5)),
                          ('at or below 80% bound, feed pH <= 7.5 or not single', g.below_80 & ~(g.pH > 7.5))]:
            s = g[mask]
            if s.study.nunique() < 2:
                continue
            lo, hi = boot_diff(s)
            rows.append(dict(model=name, subset=lab, records=len(s), studies=s.study.nunique(), obs=s.obs90.mean(), pred=s.p90.mean(),
                             diff=s.obs90.mean() - s.p90.mean(), diff_CI95_lo=lo, diff_CI95_hi=hi))
        # without the study that contributes most records at or below the 80% bound
        top = g[g.below_80].study.value_counts().index[0]; s = g[g.below_80 & (g.study != top)]; lo, hi = boot_diff(s)
        rows.append(dict(model=name, subset=f'at or below 80% bound, without study {top}', records=len(s), studies=s.study.nunique(), obs=s.obs90.mean(),
                         pred=s.p90.mean(), diff=s.obs90.mean() - s.p90.mean(), diff_CI95_lo=lo, diff_CI95_hi=hi))
        cs2, cse2 = cal_slope(g[g.study != top])
        rows.append(dict(model=name, subset=f'all held-out records, without study {top}', records=int((g.study != top).sum()),
                         studies=g[g.study != top].study.nunique(), cal_slope=cs2, cal_slope_lo=cs2 - 1.96 * cse2, cal_slope_hi=cs2 + 1.96 * cse2))
        g = g.assign(bin=pd.cut(g.p90, [0, .2, .4, .6, .8, .9, 1.0], include_lowest=True))
        for bn, s in g.groupby('bin', observed=True):
            lo, hi = boot_obs(s) if s.study.nunique() > 1 else (np.nan, np.nan)
            cal.append(dict(model=name, bin=str(bn), records=len(s), studies=s.study.nunique(), pred=s.p90.mean(), obs=s.obs90.mean(), obs_CI95_lo=lo, obs_CI95_hi=hi))
        for cn, s in g.groupby('carbon_number'):
            if s.study.nunique() < 5:
                continue
            lo, hi = boot_diff(s)
            byc.append(dict(model=name, carbon_number=cn, records=len(s), studies=s.study.nunique(), obs=s.obs90.mean(), pred=s.p90.mean(),
                            diff=s.obs90.mean() - s.p90.mean(), diff_CI95_lo=lo, diff_CI95_hi=hi))
    VT = pd.DataFrame(rows); VT.to_csv(out('loso_validation.csv'), index=False)
    pd.DataFrame(cal).to_csv(out('loso_calibration_bins.csv'), index=False)
    pd.DataFrame(byc).to_csv(out('loso_by_carbon.csv'), index=False)
    st_rows = []
    for name, g in RF.groupby('model'):
        for c in ['slope'] + [f'{p} {k}' for p, *_ in PF for k in ('median', 'q80')]:
            st_rows.append(dict(model=name, quantity=c, refits=len(g), min=g[c].min(), max=g[c].max(), median=g[c].median(),
                                study_at_min=g.loc[g[c].idxmin(), 'study_left_out'], study_at_max=g.loc[g[c].idxmax(), 'study_left_out']))
    S = pd.DataFrame(st_rows); S.to_csv(out('loso_bound_stability.csv'), index=False)
    pd.set_option('display.width', 250)
    print(VT[VT.subset == 'all held-out records'].round(3).to_string(index=False))
    print(S[S.quantity.isin(['slope', 'PFOA median', 'PFOA q80'])].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
