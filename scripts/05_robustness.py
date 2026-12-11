"""Step 5: robustness of the MWCO design values (90% rejection, pH 7, negatively charged membrane).

Base models: B (primary) and A. For each analysis the size slope, the variance components, the MWCO at the median
prediction and the 80% plug-in bound are reported for PFBA, PFHxA, PFOA, PFBS and PFOS.
  * One-sided MWCO values (reported only as an upper or lower limit) excluded
  * Values read from figures or reported approximately excluded
  * Records with a measured zeta potential only
  * Rejection limited to 0.1 to 99.9% instead of 0.5 to 99.5% before the logit transform
  * Records with rejection >= 99.5% excluded
  * Mundlak specification: the study mean of the size ratio is added, separating the within-study and between-study
    slopes; design values evaluated at the mean over records and over studies
  * Natural cubic regression spline in the size ratio (4 degrees of freedom), inverted numerically within the 1st to
    99th percentile of the size ratio
  * Random intercepts for study and for membrane within study (variance component), with the design values computed
    from the total predictive variance; design values for all 11 PFAS
  * Model B only: records whose MWCO was defined by 90% rejection of the probe
  * Interaction between size ratio and carbon number: likelihood-ratio test (ML fits), size slope at four and eight
    carbon atoms and design values for all 11 PFAS
  * Censored rejections (lower bounds) that meet the criteria of the base model, added at their limit (models A and B)
    and, for model B, imputed by stochastic expectation maximization from the predictive distribution truncated at the
    limit (60 iterations; design values averaged over the last 40)
  * Model A structure only: generalised estimating equations
    (logistic, exchangeable working correlation by study) for passing 90% rejection, with and without censored values
    of at least 90% counted as passing
  * Random size slope by study: likelihood-ratio test (ML fits), residual excess kurtosis, bounds from the
    ratio-dependent predictive variance and the 95% prediction interval of rejection at the MWCO at the median
    prediction for all 11 PFAS
  * Bayesian hierarchical model (bambi defaults, weakly informative priors; 4 chains, 2,000 draws after 3,000 tuning
    steps, target acceptance 0.9, seed 0): posterior median and 95% credible interval of the design values.
    Skipped with --skip-bayes or when bambi is not installed.

Outputs: results/robust_bounds.csv, robust_random_slope.csv, bayes_bounds.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403
import statsmodels.api as sm  # noqa: E402
from scipy.stats import chi2, kurtosis, truncnorm  # noqa: E402

P5 = [x for x in PF if x[0] in MAIN5]
L9 = np.log(9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skip-bayes', action='store_true')
    ap.add_argument('--bayes-cores', type=int, default=1)
    a = ap.parse_args()
    R = load_records(); d = analysis_set(R); V = model_sets(d)
    rows = []

    def add_mixed(lab, base, s, f=CORE, approach='Mixed model, logit rejection'):
        m = fit(s, f); fe = m.fe_params; st = sds(m)[2]
        r = dict(base_model=base, analysis=lab, approach=approach, records=len(s), studies=s.study_id.nunique(), slope=fe.ratio, slope_se=m.bse.ratio,
                 sd_u=sds(m)[0], sd_e=sds(m)[1])
        for p, mw, C, pf in P5:
            r[f'{p} median'] = bound(fe, st, mw, C, pf, .9, .5); r[f'{p} q80'] = bound(fe, st, mw, C, pf, .9, .8)
        rows.append(r)
        return m

    for bl in ['B', 'A']:
        s, f = V[bl]
        add_mixed('Main', bl, s)
        one = s['flags'].astype(str).str.contains('MWCO_lower_bound|MWCO_upper_bound')
        add_mixed('MWCO values reported only as bounds excluded', bl, s[~one])
        nofig = ~s.value_source.astype(str).str.contains('figure') & (s.rejection_type != 'Approximate')
        add_mixed('Approximate values (nearly all digitized from figures) excluded', bl, s[nofig])
        zM = s.zeta_source.astype(str).str.startswith('Measured') & ~s.zeta_source.astype(str).str.contains('figure only|not at this')
        add_mixed('Measured zeta potential only', bl, s[zM])
        p = s.rejection_pct / 100; t = s.copy(); q = p.clip(0.001, 0.999); t['y'] = np.log(q / (1 - q))
        add_mixed('Rejection limit 99.9%', bl, t)
        add_mixed('Records with rejection >= 99.5% excluded', bl, s[s.rejection_pct < 99.5])
        # Mundlak specification
        t = s.copy(); t['ratio_m'] = t.groupby('study_id').ratio.transform('mean'); t['ratio_w'] = t.ratio - t.ratio_m
        mw_ = fit(t, f.replace('ratio', 'ratio_w+ratio_m', 1)); m2 = fit(t, f + '+ratio_m'); fe = m2.fe_params; st = sds(m2)[2]
        for ref, val in [('mean over records', t.ratio_m.mean()), ('mean over studies', t.groupby('study_id').ratio.mean().mean())]:
            r = dict(base_model=bl, analysis=f'Mundlak specification (study mean of size ratio at its {ref})', approach='Mixed model, logit rejection',
                     records=len(t), studies=t.study_id.nunique(), slope=mw_.fe_params.ratio_w, slope_se=mw_.bse.ratio_w,
                     between_slope=mw_.fe_params.ratio_m, between_slope_se=mw_.bse.ratio_m)
            for p_, mw, C, pf in P5:
                x = xref(fe, C, pf) + fe['ratio_m'] * val
                r[f'{p_} median'] = mw / 10 ** ((L9 - x) / fe.ratio); r[f'{p_} q80'] = mw / 10 ** ((L9 + norm.ppf(.8) * st - x) / fe.ratio)
            rows.append(r)
        # natural cubic regression spline in the size ratio
        fs = f.replace('ratio', 'cr(ratio,df=4,constraints="center")', 1)
        m = smf.mixedlm(fs, s, groups=s.study_id).fit(reml=True); st = sds(m)[2]
        lo, hi = s.ratio.quantile(.01), s.ratio.quantile(.99)
        r = dict(base_model=bl, analysis='Natural cubic spline size term (df 4)', approach='Mixed model, logit rejection', records=len(s),
                 studies=s.study_id.nunique(), sd_u=sds(m)[0], sd_e=sds(m)[1])
        for p_, mw, C, pf in P5:
            def eta(rr):
                return float(np.asarray(m.predict(pd.DataFrame({'ratio': [rr], 'PFSA': [pf], 'carbon_number': [C], 'pos': [0.], 'neu': [0.], 'pH_c': [0.], 'pH_miss': [0.]})))[0])
            for k, z in [('median', 0.), ('q80', norm.ppf(.8) * st)]:
                try:
                    r[f'{p_} {k}'] = mw / 10 ** brentq(lambda rr: eta(rr) - L9 - z, lo, hi)
                except ValueError:
                    r[f'{p_} {k}'] = np.nan
        rows.append(r)
        # random intercepts for study and for membrane within study
        m = smf.mixedlm(f, s, groups=s.study_id, re_formula='1', vc_formula={'membrane': '0+membrane_id'}).fit(reml=True)
        fe = m.fe_params; su2 = float(m.cov_re.iloc[0, 0]); sm2 = float(m.vcomp[0]); st = np.sqrt(su2 + sm2 + m.scale)
        r = dict(base_model=bl, analysis='Random intercepts for study and for membrane within study', approach='Mixed model, logit rejection',
                 records=len(s), studies=s.study_id.nunique(), slope=fe.ratio, slope_se=m.bse.ratio, sd_u=np.sqrt(su2), sd_e=np.sqrt(m.scale),
                 sd_membrane=np.sqrt(sm2))
        for p_, mw, C, pf in PF:
            r[f'{p_} median'] = bound(fe, st, mw, C, pf, .9, .5); r[f'{p_} q80'] = bound(fe, st, mw, C, pf, .9, .8)
        rows.append(r)
        # MWCO defined by 90% rejection of the probe (model B; in model A these are the model B records)
        if bl == 'B':
            add_mixed('MWCO defined by 90% probe rejection only', bl, s[s.MWCO_definition.astype(str).str.contains('90%')])
        # interaction between size ratio and carbon number
        fi = f.replace('ratio', 'ratio*carbon_number', 1)
        lr = 2 * (smf.mixedlm(fi, s, groups=s.study_id).fit(reml=False).llf - smf.mixedlm(f, s, groups=s.study_id).fit(reml=False).llf)
        m = smf.mixedlm(fi, s, groups=s.study_id).fit(reml=True); fe = m.fe_params; st = sds(m)[2]
        b_ = lambda C: fe['ratio'] + fe['ratio:carbon_number'] * C
        r = dict(base_model=bl, analysis='Size ratio x carbon number interaction', approach='Mixed model, logit rejection', records=len(s),
                 studies=s.study_id.nunique(), slope_C4=b_(4), slope_C8=b_(8), LR=lr, LR_p_chi2_df1=chi2.sf(lr, 1), sd_u=sds(m)[0], sd_e=sds(m)[1])
        for p_, mw, C, pf in PF:
            x = xref(fe, C, pf)
            r[f'{p_} median'] = mw / 10 ** ((L9 - x) / b_(C)); r[f'{p_} q80'] = mw / 10 ** ((L9 + norm.ppf(.8) * st - x) / b_(C))
        rows.append(r)

    # censored rejections and GEE: model A structure rebuilt from the Records sheet, including censored records
    nm = lambda c: pd.to_numeric(R[c], errors='coerce')
    f_ = R['flags'].fillna('').astype(str)
    excl = f_.str.contains('electric_field_applied|value_not_located_in_source|time_or_recovery_series|duplicate_record_excluded|'
                           'value_identity_unverifiable|narrative_bound_only|nondetect_no_numeric_limit')
    basemask = (~excl & (R.membrane_class == 'NF') & (R.size_basis == 'MWCO') & nm('MWCO_Da').notna() & (nm('MWCO_Da') <= 1000) & nm('carbon_number').notna()
                & nm('MW_g_mol').notna() & (R.MWCO_definition != 'Author estimate (from PFAS rejection)') & R.charge_class.notna()
                & (R.charge_class != 'Unknown') & (R.rejection_basis == 'Permeate-based rejection (observed)'))
    q = R[basemask].copy()
    for c in ['feed_pH', 'MW_g_mol', 'carbon_number', 'MWCO_Da', 'rejection_pct']:
        q[c] = pd.to_numeric(q[c], errors='coerce')
    q['mw'] = q.MWCO_Da; q['ratio'] = np.log10(q.MW_g_mol / q.mw); q['PFSA'] = (q.PFAS_class == 'PFSA').astype(float)
    ch = q.charge_class.str.split(' \\(').str[0]; q['pos'] = (ch == 'Positive').astype(float); q['neu'] = (ch == 'Near neutral').astype(float)
    q['pH_miss'] = q.feed_pH.isna().astype(float); q['pH_c'] = (q.feed_pH - 7).fillna(0)
    pp = q.rejection_pct.clip(.5, 99.5) / 100; q['y'] = np.log(pp / (1 - pp))
    obs = q[q.rejection_type.isin(['Exact', 'Approximate'])]; cen = q[q.rejection_type == 'Lower bound (censored)']
    print('model A structure rebuilt from Records: observed', len(obs), obs.study_id.nunique(), '(model set A', len(V['A'][0]), '); censored', len(cen), cen.study_id.nunique())
    add_mixed('Censored rejections added at their lower bounds', 'A', pd.concat([obs, cen]))
    # model B: the same structure restricted to the model B records and to censored records with an MWCO definition used in model B
    sB = V['B'][0]
    obsB = obs[obs.record_id.isin(sB.record_id)]; cenB = cen[cen.MWCO_definition.isin(sB.MWCO_definition.unique())]
    print('model B: observed', len(obsB), '; censored meeting the model B criteria', len(cenB), cenB.study_id.nunique())
    DB = pd.concat([obsB, cenB]); cm = DB.rejection_type.eq('Lower bound (censored)').values; lim = DB.y.values.copy()
    m = add_mixed('Censored rejections added at their lower bounds', 'B', DB)
    rng = np.random.default_rng(3); top = np.log(.995 / .005); keep = []
    for it in range(60):
        se = sds(m)[1]; mu = m.fittedvalues.values; X = DB.copy()
        X.loc[cm, 'y'] = np.minimum(truncnorm.rvs((lim[cm] - mu[cm]) / se, np.inf, loc=mu[cm], scale=se, random_state=rng), top)
        m = fit(X, CORE)
        if it >= 20:
            fe = m.fe_params; st = sds(m)[2]
            k = dict(slope=fe.ratio, sd_u=sds(m)[0], sd_e=sds(m)[1])
            for p_, mw, C, pf in P5:
                k[f'{p_} median'] = bound(fe, st, mw, C, pf, .9, .5); k[f'{p_} q80'] = bound(fe, st, mw, C, pf, .9, .8)
            keep.append(k)
    rows.append(dict(base_model='B', analysis='Censored rejections imputed from the truncated predictive distribution', approach='Mixed model, logit rejection',
                     records=len(DB), studies=DB.study_id.nunique(), **pd.DataFrame(keep).mean().to_dict()))

    def add_gee(lab, s):
        m = sm.GEE.from_formula(CORE.replace('y~', 'pass90~'), groups='study_id', data=s, family=sm.families.Binomial(),
                                cov_struct=sm.cov_struct.Exchangeable()).fit()
        fe = m.params
        r = dict(base_model='A', analysis=lab, approach='GEE logistic (pass = rejection >= 90%), population average', records=len(s),
                 studies=s.study_id.nunique(), slope=fe.ratio, slope_se=m.bse.ratio)
        for p_, mw, C, pf in P5:
            x = fe.Intercept + fe.PFSA * pf + fe.carbon_number * C
            r[f'{p_} median'] = mw / 10 ** ((0 - x) / fe.ratio); r[f'{p_} q80'] = mw / 10 ** ((np.log(4) - x) / fe.ratio)   # P(pass) = 0.5 and 0.8
        rows.append(r)
    o2 = obs.copy(); o2['pass90'] = (o2.rejection_pct >= 90).astype(float)
    add_gee('Pass or fail at 90%, observed only', o2)
    c3 = cen[cen.rejection_pct >= 90].copy(); c3['pass90'] = 1.0
    add_gee('Pass or fail at 90%, censored values >= 90% added as pass', pd.concat([o2, c3]))
    T = pd.DataFrame(rows); T.to_csv(out('robust_bounds.csv'), index=False)

    # random size slope by study
    rs = []
    for bl in ['B', 'A']:
        s, f = V[bl]
        m0 = smf.mixedlm(f, s, groups=s.study_id).fit(reml=False); m1 = smf.mixedlm(f, s, groups=s.study_id, re_formula='~ratio').fit(reml=False)
        lr = 2 * (m1.llf - m0.llf)
        m = smf.mixedlm(f, s, groups=s.study_id, re_formula='~ratio').fit(reml=True); G = m.cov_re.values; fe = m.fe_params
        r = dict(base_model=bl, excess_kurtosis_resid=kurtosis(m0.resid), LR=lr, LR_p_chi2_df2=chi2.sf(lr, 2), slope=fe.ratio, slope_se=m.bse.ratio,
                 sd_intercept=np.sqrt(G[0, 0]), sd_slope=np.sqrt(G[1, 1]), converged=m.converged)
        for p_, mw, C, pf in P5:
            x = xref(fe, C, pf)

            def P(mm):
                rr = np.log10(mw / mm)
                return norm.cdf((x + fe.ratio * rr - L9) / np.sqrt(G[0, 0] + 2 * rr * G[0, 1] + rr ** 2 * G[1, 1] + m.scale))
            r[f'{p_} median'] = mw / 10 ** ((L9 - x) / fe.ratio)
            try:
                r[f'{p_} q80'] = brentq(lambda mm: P(mm) - 0.8, 10, 5000)
            except ValueError:
                r[f'{p_} q80'] = np.nan
        for p_, mw, C, pf in PF:
            rr = (L9 - xref(fe, C, pf)) / fe.ratio   # size ratio at the MWCO at the median prediction
            sd = np.sqrt(G[0, 0] + 2 * rr * G[0, 1] + rr ** 2 * G[1, 1] + m.scale)
            r[f'{p_} PI95 lo at median MWCO'] = expit_pct(L9 - 1.96 * sd); r[f'{p_} PI95 hi at median MWCO'] = expit_pct(L9 + 1.96 * sd)
        rs.append(r)
    pd.DataFrame(rs).to_csv(out('robust_random_slope.csv'), index=False)
    pd.set_option('display.width', 300)
    print(T[['base_model', 'analysis', 'records', 'studies', 'slope', 'PFOA median', 'PFOA q80']].round(2).to_string(index=False))
    print(pd.DataFrame(rs).round(3).to_string(index=False))
    if a.skip_bayes:
        return
    try:
        import arviz as az
        import bambi as bmb
    except ImportError:
        print('bambi not installed: Bayesian hierarchical model skipped')
        return
    brow = []
    for bl in ['B', 'A']:
        s = V[bl][0].copy(); cols = ['y', 'ratio', 'PFSA', 'carbon_number', 'pos', 'neu', 'pH_c', 'pH_miss']
        s = s[cols + ['study_id']].astype({c: float for c in cols}); s['study_id'] = s.study_id.astype(str)
        m = bmb.Model('y ~ ratio + PFSA + carbon_number + pos + neu + pH_c + pH_miss + (1|study_id)', s)
        idata = m.fit(draws=2000, tune=3000, chains=4, cores=a.bayes_cores, random_seed=0, target_accept=0.9, progressbar=False)
        po = idata.posterior
        sdu = po['1|study_id_sigma'].values.ravel(); sig = po['sigma'].values.ravel()
        I = po['Intercept'].values.ravel(); Rr = po['ratio'].values.ravel(); Cn = po['carbon_number'].values.ravel(); Pf = po['PFSA'].values.ravel()
        VV = ['ratio', '1|study_id_sigma', 'sigma']; rr = az.rhat(idata, var_names=VV)
        rhat = max(float(np.max(np.asarray(rr[v]))) for v in VV)
        ess = min(float(np.min(np.asarray(az.ess(idata, var_names=VV)[v]))) for v in VV)
        rec = dict(model=bl, records=len(s), studies=s.study_id.nunique(), slope_mean=Rr.mean(), slope_lo=np.quantile(Rr, .025), slope_hi=np.quantile(Rr, .975),
                   sd_u_mean=sdu.mean(), sigma_mean=sig.mean(), max_rhat=rhat, min_ess_bulk=ess)
        for p, mw, C, pf in P5:
            x = I + Cn * C + Pf * pf
            typ = mw / 10 ** ((L9 - x) / Rr); a80 = mw / 10 ** ((L9 + norm.ppf(.8) * np.sqrt(sdu ** 2 + sig ** 2) - x) / Rr)
            for k, v in [('median', typ), ('q80', a80)]:
                rec[f'{p} {k}'] = np.median(v); rec[f'{p} {k} lo'] = np.quantile(v, .025); rec[f'{p} {k} hi'] = np.quantile(v, .975)
        brow.append(rec)
        print('Bayesian model', bl, 'slope', round(rec['slope_mean'], 3), 'max R-hat', round(rhat, 4), flush=True)
    pd.DataFrame(brow).to_csv(out('bayes_bounds.csv'), index=False)


if __name__ == '__main__':
    main()
