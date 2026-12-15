"""Step 12: additional sensitivity analyses of model B reported in Sections 3.3 to 3.6 and S4.3 and in Table S6.

  * Commercial membranes: indicator for commercial membranes added to model B; the same indicator estimated without
    the two studies that tested both commercial and laboratory-made membranes (between-study contrast only); and an
    interaction between the indicator and the size ratio (size slope and design values for each group).
  * Polyelectrolyte multilayer separation layers: interaction between an indicator for these layers and the size ratio,
    with and without the study that contributed most of these records, design values for each group and a cluster
    bootstrap of the interaction (300 resamples of studies, seed 7).
  * Rejections at the upper limit of 99.5% treated as right-censored: stochastic expectation-maximization (logit
    rejection drawn from the predictive distribution truncated at the limit; 60 iterations, estimates averaged over the
    last 40; seed 3).
  * Random intercepts for study and for membrane within study: likelihood-ratio test and Akaike information criterion
    against the model with a random intercept for study only (maximum likelihood fits).
  * Interaction between size ratio and carbon number: Akaike information criterion (maximum likelihood fits).
  * Observed share of model B records reaching 90% rejection at an MWCO of 0.71 to 1.0 times the PFAS molar mass, for
    PFAS with up to five and with six or more carbon atoms (perfluoroalkyl carboxylic, sulfonic and ether carboxylic
    acids), with 95% cluster bootstrap CIs (2,000 resamples of studies, seed 1).

Outputs: results/add_sensitivity_design.csv (one row per analysis and group: size slope, variance components and
design values for the 11 PFAS), results/add_sensitivity_tests.csv (test statistics and coefficients) and
results/add_ratio_window.csv (observed shares).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403
from scipy.stats import chi2, truncnorm  # noqa: E402

L9 = np.log(9)
UPPER = np.log(0.995 / 0.005)


def drop_const(f, s):
    """Remove indicator terms that are constant in the data from a formula."""
    for t in ('pos', 'neu', 'pH_miss'):
        if s[t].nunique() < 2:
            f = f.replace('+' + t, '')
    return f


def design_row(label, group, fe, st, slope, extra=0.0, su=np.nan, se=np.nan, records=np.nan, studies=np.nan):
    """Design values at the reference conditions for a given slope and an additive shift of the linear predictor."""
    r = dict(analysis=label, group=group, records=records, studies=studies, slope=slope, sd_u=su, sd_e=se, sd_tot=st)
    for p, mw, C, pf in PF:
        x = xref(fe, C, pf) + extra
        r[f'{p} median'] = mw / 10 ** ((L9 - x) / slope)
        r[f'{p} q80'] = mw / 10 ** ((L9 + norm.ppf(0.8) * st - x) / slope)
    r['PI95 lower at median MWCO (%)'] = expit_pct(L9 - 1.96 * st)
    return r


def main():
    d = analysis_set(); s, f = model_sets(d)['B']
    s = s.reset_index(drop=True)
    f = drop_const(f, s)
    D, T = [], []

    # ---------------- commercial membranes ----------------
    s['com'] = s.membrane_origin.astype(str).str.startswith('Commercial').astype(float)
    mix = s.groupby('study_id').com.agg(lambda x: x.nunique() > 1)
    mixed = list(mix[mix].index)
    m = smf.mixedlm(f + '+com', s, groups=s.study_id).fit()
    su, se, st = sds(m)
    T.append(dict(analysis='Commercial-membrane indicator', term='com', estimate=m.fe_params['com'], se=m.bse['com'],
                  note=f'{int(s.com.sum())} commercial records from {s[s.com == 1].study_id.nunique()} studies; '
                       f'mixed studies: {", ".join(mixed)}'))
    D.append(design_row('Commercial-membrane indicator', 'laboratory-made (indicator 0)', m.fe_params, st, m.fe_params.ratio,
                        su=su, se=se, records=len(s), studies=s.study_id.nunique()))
    s2 = s[~s.study_id.isin(mixed)]
    m2 = smf.mixedlm(drop_const(f, s2) + '+com', s2, groups=s2.study_id).fit()
    T.append(dict(analysis='Commercial-membrane indicator without the mixed studies (between-study contrast)', term='com',
                  estimate=m2.fe_params['com'], se=m2.bse['com'], note=f'{len(s2)} records, {s2.study_id.nunique()} studies'))
    mi = smf.mixedlm(f + '+com+ratio:com', s, groups=s.study_id).fit()
    su, se, st = sds(mi); fe = mi.fe_params
    T.append(dict(analysis='Commercial x size ratio interaction', term='ratio:com', estimate=fe['ratio:com'], se=mi.bse['ratio:com'], note=''))
    D.append(design_row('Commercial x size ratio interaction', 'laboratory-made membranes', fe, st, fe.ratio, su=su, se=se,
                        records=len(s), studies=s.study_id.nunique()))
    D.append(design_row('Commercial x size ratio interaction', 'commercial membranes', fe, st, fe.ratio + fe['ratio:com'],
                        extra=fe['com'], su=su, se=se, records=len(s), studies=s.study_id.nunique()))

    # ---------------- polyelectrolyte multilayer separation layers ----------------
    s['PE'] = s.membrane_material.astype(str).str.contains('polyelectrolyte|PSS|PDADMAC', case=False).astype(float)
    pe_counts = s[s.PE == 1].study_id.value_counts()
    top = pe_counts.index[0]
    mp = smf.mixedlm(f + '+PE+ratio:PE', s, groups=s.study_id).fit()
    su, se, st = sds(mp); fe = mp.fe_params
    T.append(dict(analysis='Polyelectrolyte x size ratio interaction', term='ratio:PE', estimate=fe['ratio:PE'], se=mp.bse['ratio:PE'],
                  note=f'{int(s.PE.sum())} records from {len(pe_counts)} studies; MWCO {s[s.PE == 1].mw.min():.0f} to {s[s.PE == 1].mw.max():.0f} Da'))
    D.append(design_row('Polyelectrolyte x size ratio interaction', 'other layers', fe, st, fe.ratio, su=su, se=se,
                        records=len(s), studies=s.study_id.nunique()))
    D.append(design_row('Polyelectrolyte x size ratio interaction', 'polyelectrolyte layers', fe, st, fe.ratio + fe['ratio:PE'],
                        extra=fe['PE'], su=su, se=se, records=len(s), studies=s.study_id.nunique()))
    s3 = s[s.study_id != top]
    mp3 = smf.mixedlm(drop_const(f, s3) + '+PE+ratio:PE', s3, groups=s3.study_id).fit()
    T.append(dict(analysis=f'Polyelectrolyte x size ratio interaction without study {top}', term='ratio:PE',
                  estimate=mp3.fe_params['ratio:PE'], se=mp3.bse['ratio:PE'], note=f'study {top} contributed {pe_counts.iloc[0]} records'))
    idx = {k: np.where(s.study_id.values == k)[0] for k in s.study_id.unique()}; st_ids = list(idx)
    rng = np.random.default_rng(7); bs = []
    for _ in range(300):
        pick = rng.choice(st_ids, len(st_ids))
        rows = np.concatenate([idx[k] for k in pick]); g = np.concatenate([[i] * len(idx[k]) for i, k in enumerate(pick)])
        b = s.iloc[rows].copy(); b['gid'] = g
        if b.PE.sum() == 0:
            bs.append(np.nan); continue
        try:
            bs.append(smf.mixedlm(drop_const(f, b) + '+PE+ratio:PE', b, groups=b.gid).fit().fe_params['ratio:PE'])
        except Exception:
            bs.append(np.nan)
    bs = np.array(bs)
    T.append(dict(analysis='Polyelectrolyte x size ratio interaction, cluster bootstrap (300 resamples)', term='ratio:PE',
                  estimate=np.nanmedian(bs), se=np.nan, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                  note=f'valid resamples {np.isfinite(bs).sum()}; positive in {100 * np.nanmean(bs > 0):.0f}%'))

    # ---------------- right-censoring at 99.5% (stochastic EM) ----------------
    sc = s.copy(); cen = (sc.rejection_pct >= 99.5).values
    rng = np.random.default_rng(3); res = []
    for it in range(60):
        mm = fit(sc, f); fe = mm.fe_params; su, se, st = sds(mm)
        mu = mm.fittedvalues.values
        a_ = (UPPER - mu[cen]) / se
        sc.loc[cen, 'y'] = mu[cen] + se * truncnorm.rvs(a_, np.inf, random_state=rng)
        if it >= 20:
            r = dict(slope=fe.ratio, chain=fe.carbon_number, su=su, se=se, st=st)
            for p, mw, C, pf in PF:
                x = xref(fe, C, pf)
                r[f'{p} median'] = mw / 10 ** ((L9 - x) / fe.ratio)
                r[f'{p} q80'] = mw / 10 ** ((L9 + norm.ppf(0.8) * st - x) / fe.ratio)
            r['PI95 lower at median MWCO (%)'] = expit_pct(L9 - 1.96 * st)
            res.append(r)
    A = pd.DataFrame(res).mean()
    row = dict(analysis='Rejections at 99.5% treated as right-censored', group='all', records=len(s), studies=s.study_id.nunique(),
               slope=A.slope, sd_u=A.su, sd_e=A.se, sd_tot=A.st)
    row.update({k: A[k] for k in A.index if k.endswith(('median', 'q80', '(%)'))})
    D.append(row)
    T.append(dict(analysis='Rejections at 99.5% treated as right-censored', term='carbon_number', estimate=A.chain, se=np.nan,
                  note=f'{int(cen.sum())} records from {s[cen].study_id.nunique()} studies at the limit; '
                       f'60 iterations, mean of the last 40'))

    # ---------------- nested random intercepts and interaction: LR and AIC (ML fits) ----------------
    m0 = smf.mixedlm(f, s, groups=s.study_id).fit(reml=False)
    k0 = len(m0.fe_params) + 2
    mn = smf.mixedlm(f, s, groups=s.study_id, re_formula='1', vc_formula={'membrane': '0+membrane_id'}).fit(reml=False)
    kn = k0 + 1
    lr = 2 * (mn.llf - m0.llf)
    T.append(dict(analysis='Random intercepts for study and membrane within study versus study only (ML)', term='LR',
                  estimate=lr, se=np.nan, note=f'p = {chi2.sf(lr, 1):.1e}; AIC {2 * kn - 2 * mn.llf:.0f} versus {2 * k0 - 2 * m0.llf:.0f}; '
                                              f'membrane SD {np.sqrt(float(mn.vcomp[0])):.2f}'))
    s['C_ratio'] = s.carbon_number * s.ratio
    mI = smf.mixedlm(f + '+C_ratio', s, groups=s.study_id).fit(reml=False)
    lrI = 2 * (mI.llf - m0.llf)
    T.append(dict(analysis='Size ratio x carbon number interaction versus main model (ML)', term='LR', estimate=lrI, se=np.nan,
                  note=f'p = {chi2.sf(lrI, 1):.1e}; AIC {2 * (k0 + 1) - 2 * mI.llf:.0f} versus {2 * k0 - 2 * m0.llf:.0f}'))

    # ---------------- observed shares at MWCO/MW of 0.71 to 1.0 ----------------
    w = s[(s.mw / s.MW_g_mol >= 0.71) & (s.mw / s.MW_g_mol <= 1.0)].copy()
    w = w[w.PFAS_class.isin(['PFCA', 'PFSA', 'PFECA'])]
    w['hit'] = w.rejection_pct >= 90
    w['grp'] = np.where(w.carbon_number <= 5, 'up to five carbon atoms', 'six or more carbon atoms')
    rng = np.random.default_rng(1); ids = w.study_id.unique(); W = []
    for g, x in w.groupby('grp'):
        bsw = []
        for _ in range(2000):
            pick = rng.choice(ids, len(ids))
            xx = pd.concat([x[x.study_id == k] for k in pick])
            if len(xx):
                bsw.append(xx.hit.mean())
        W.append(dict(group=g, records=len(x), studies=x.study_id.nunique(), share_pct=100 * x.hit.mean(),
                      ci_lo_pct=100 * np.percentile(bsw, 2.5), ci_hi_pct=100 * np.percentile(bsw, 97.5)))

    pd.DataFrame(D).to_csv(out('add_sensitivity_design.csv'), index=False)
    pd.DataFrame(T).to_csv(out('add_sensitivity_tests.csv'), index=False)
    pd.DataFrame(W).to_csv(out('add_ratio_window.csv'), index=False)
    pd.set_option('display.width', 250)
    cols = ['analysis', 'group', 'slope', 'sd_tot', 'PFBA median', 'PFOA median', 'PFOS median', 'PFOA q80', 'PI95 lower at median MWCO (%)']
    print(pd.DataFrame(D)[cols].round(3).to_string(index=False))
    print(pd.DataFrame(T).round(3).to_string(index=False))
    print(pd.DataFrame(W).round(1).to_string(index=False))


if __name__ == '__main__':
    main()
