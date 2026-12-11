"""Step 7: within-membrane factor effects and mechanism checks.

Within-membrane set: records with in_within_membrane_set == 'Yes' (observed permeate-based rejections of NF and UF
membranes). Response: logit of rejection limited to 0.5 to 99.5%.
  * Carbon number and head group (sulfonate versus carboxylate): records of the same membrane under identical coded
    conditions are compared (fixed-effects regression after centring within membrane and condition groups). The head
    group is also compared at the same number of perfluorinated carbons (within membrane and in model B).
  * Feed-water factors (feed pH, divalent and monovalent cations, ionic strength, DOC): same membrane and same PFAS,
    one factor at a time (centred within membrane and PFAS series); overall and by MWCO class.
  * Charge class and size ratio across membranes (mixed models A and B), for comparison.
  Standard errors are clustered by study; 95% CIs use t quantiles with (number of studies - 1) degrees of freedom.
Mechanism checks
  * Variance decomposition of models A and B (ML fits): marginal R2 of the fixed effects partitioned into size, chain length
    and head group, and electrostatic blocks by Shapley values; between-study and within-study variance shares.
  * Chain-length slope within membrane by MWCO class against the slope expected from size alone (models A and B).
  * Residuals of a size-only mixed model by MWCO class and chain length; feed pH effect by subset.
  * Block Shapley decomposition of out-of-study predictive skill: gradient boosting (scikit-learn
    HistGradientBoostingRegressor) on 20 variables in four blocks (steric, electrostatic, hydrophobic and chemistry,
    operational and matrix), held-out R2 averaged over 25 splits that each withhold 25% of studies (seed 0).
    Skipped with --skip-blocks.

Outputs: results/within_factor_effects.csv, within_cofactors_by_mwco.csv, within_set_counts.csv,
         mech_variance_decomposition.csv, mech_chain_by_mwco.csv, mech_residual_by_mwco.csv, mech_pH_by_subset.csv,
         mech_blocks_gbm.csv
"""
import argparse
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403
from scipy.stats import t as tdist  # noqa: E402

tq = lambda G: float(tdist.ppf(0.975, G - 1))
MWC3 = ['MWCO below 300 Da', 'MWCO 300 to 1,000 Da', 'MWCO above 1,000 Da']


def ols_cl(s, f):
    """OLS with cluster-robust standard errors by study."""
    return smf.ols(f, s).fit(cov_type='cluster', cov_kwds={'groups': s.study_id})


def within_effects(R, d_an):
    d = R[R.in_within_membrane_set == 'Yes'].copy()
    p = d.rejection_pct.clip(0.5, 99.5) / 100; d['y'] = np.log(p / (1 - p))
    d['C'] = num(d.carbon_number); d['MW'] = num(d.MW_g_mol); d['mwco'] = num(d.MWCO_Da); d['pH'] = num(d.feed_pH)
    d['IS'] = num(d.ionic_strength_mM); d['di'] = num(d.divalent_cation_mM); d['mono'] = num(d.monovalent_cation_mM); d['DOC'] = num(d.DOC_mg_L)
    d['cond'] = d[['feed_pH', 'ionic_strength_mM', 'feed_conc_ug_L', 'pressure_bar', 'feed_matrix', 'DOC_mg_L', 'temperature_C', 'operation_mode']] \
        .astype(object).fillna('NA').astype(str).apply(lambda r: '|'.join(r), axis=1)
    d['grp'] = d.membrane_id + '|' + d.cond; d['grp2'] = d.membrane_id + '|' + d.PFAS
    d['mwc'] = pd.cut(d.mwco, [0, 300, 1000, 1e9], labels=MWC3).astype(object); d.loc[d.mwc.isna(), 'mwc'] = 'MWCO not reported'
    k = d[d.mwco.notna() & d.MW.notna()]
    cnt = [('Within-membrane set', len(d), d.study_id.nunique()), ('  NF share', round((d.membrane_class == 'NF').mean(), 3), np.nan),
           ('  records with MWCO and PFAS MW', len(k), k.study_id.nunique())]
    T = []
    # carbon number and head group jointly, same membrane and coded conditions
    s = d[d.PFAS_class.isin(['PFCA', 'PFSA']) & d.C.between(3, 12)].copy(); s['PFSA'] = (s.PFAS_class == 'PFSA').astype(float)
    g = s.groupby('grp').filter(lambda t: t.C.nunique() > 1 or t.PFSA.nunique() > 1).copy()
    for c in ['C', 'PFSA', 'y']:
        g[c + '_d'] = g[c] - g.groupby('grp')[c].transform('mean')
    m = ols_cl(g, 'y_d~C_d+PFSA_d-1'); G = g.study_id.nunique()
    for term, lab, unit in [('C_d', 'Carbon number (PFCA, PFSA)', 'per CF2 unit'), ('PFSA_d', 'Sulfonate vs carboxylate head (same carbon number)', 'PFSA minus PFCA')]:
        T.append(dict(Factor=lab, Unit=unit, Effect=m.params[term], SE=m.bse[term], CI95_lo=m.params[term] - tq(G) * m.bse[term],
                      CI95_hi=m.params[term] + tq(G) * m.bse[term], Studies=G, Records=len(g), Basis='Same membrane and coded conditions, different PFAS'))
    # head group at the same number of perfluorinated carbons (PFCA: carbon number - 1; PFSA: carbon number)
    g['nCF_d'] = (g.C - 1 + g.PFSA) - (g.C - 1 + g.PFSA).groupby(g.grp).transform('mean')
    m = ols_cl(g, 'y_d~nCF_d+PFSA_d-1')
    T.append(dict(Factor='Sulfonate vs carboxylate head (same number of perfluorinated carbons)', Unit='PFSA minus PFCA', Effect=m.params.PFSA_d, SE=m.bse.PFSA_d,
                  CI95_lo=m.params.PFSA_d - tq(G) * m.bse.PFSA_d, CI95_hi=m.params.PFSA_d + tq(G) * m.bse.PFSA_d, Studies=G, Records=len(g),
                  Basis='Same membrane and coded conditions, different PFAS'))
    CF = [('Feed pH', 'pH', None, 'per pH unit'), ('Divalent cations (Ca, Mg)', 'di', lambda x: np.log10(x + 1), 'per log10(mM + 1)'),
          ('Monovalent cations (Na, K)', 'mono', lambda x: np.log10(x + 1), 'per log10(mM + 1)'), ('Ionic strength', 'IS', lambda x: np.log10(x + 1), 'per log10(mM + 1)'),
          ('DOC or humic acid', 'DOC', lambda x: x / 10, 'per 10 mg/L')]

    def prep(v, tr):
        s = d.dropna(subset=[v]).copy(); n_ = s.groupby('grp2')[v].nunique(); s = s[s.grp2.isin(n_[n_ > 1].index)].copy()
        x = s[v] if tr is None else tr(s[v])
        s['xd'] = x - x.groupby(s.grp2).transform('mean'); s['yd'] = s.y - s.y.groupby(s.grp2).transform('mean')
        return s

    def slope(s):
        if s.study_id.nunique() < 2 or (s.xd ** 2).sum() == 0:
            return np.nan, np.nan
        m = ols_cl(s, 'yd~xd-1')
        return m.params.xd, m.bse.xd
    crow = []
    for lab, v, tr, unit in CF:
        s = prep(v, tr); b_, se_ = slope(s); G = s.study_id.nunique()
        ss = s.groupby('study_id').apply(lambda t: (t.xd * t.yd).sum() / (t.xd ** 2).sum() if (t.xd ** 2).sum() > 0 else np.nan).dropna()
        T.append(dict(Factor=lab, Unit=unit, Effect=b_, SE=se_, CI95_lo=b_ - tq(G) * se_, CI95_hi=b_ + tq(G) * se_, Studies=G, Records=len(s), Series=s.grp2.nunique(),
                      Range=f'{s[v].min():g} to {s[v].max():g}', Studies_increase=int((ss > 0).sum()), Studies_decrease=int((ss < 0).sum()),
                      Median_study_effect=ss.median(), Basis='Same membrane and PFAS, one factor examined'))
        for c in MWC3:
            t = s[s.mwc == c]; bb, ee = slope(t); Gc = t.study_id.nunique()
            crow.append(dict(Factor=lab, MWCO_class=c, Studies=Gc, Records=len(t), Effect=bb, SE=ee,
                             CI95_lo=bb - tq(Gc) * ee if Gc > 1 else np.nan, CI95_hi=bb + tq(Gc) * ee if Gc > 1 else np.nan))
    V = model_sets(d_an)
    mA = fit(*V['A']); sA = V['A'][0]
    for k2, lab in [('neu', 'Membrane charge: near neutral vs negative'), ('pos', 'Membrane charge: positive vs negative')]:
        T.append(dict(Factor=lab, Unit='class difference', Effect=mA.fe_params[k2], SE=mA.bse[k2], CI95_lo=mA.fe_params[k2] - 1.96 * mA.bse[k2],
                      CI95_hi=mA.fe_params[k2] + 1.96 * mA.bse[k2], Studies=sA[sA[k2] == 1].study_id.nunique(), Records=int(sA[k2].sum()),
                      Basis='Across membranes (mixed model A); few studies, indicative only'))
    for nm in ['A', 'B']:
        mm = fit(*V[nm])
        T.append(dict(Factor=f'Size ratio log10(MW/MWCO), model {nm}', Unit='per log10 unit', Effect=mm.fe_params.ratio, SE=mm.bse.ratio,
                      CI95_lo=mm.fe_params.ratio - 1.96 * mm.bse.ratio, CI95_hi=mm.fe_params.ratio + 1.96 * mm.bse.ratio, Studies=V[nm][0].study_id.nunique(),
                      Records=len(V[nm][0]), Basis='Across membranes (mixed model, random study intercept)'))
    # model B with the number of perfluorinated carbons instead of the carbon number (equivalent parameterization)
    sb = V['B'][0].copy(); sb['nCF'] = sb.carbon_number - 1 + sb.PFSA
    mm = fit(sb, CORE.replace('carbon_number', 'nCF'))
    T.append(dict(Factor='Sulfonate vs carboxylate head (same number of perfluorinated carbons), model B', Unit='PFSA minus PFCA', Effect=mm.fe_params.PFSA,
                  SE=mm.bse.PFSA, CI95_lo=mm.fe_params.PFSA - 1.96 * mm.bse.PFSA, CI95_hi=mm.fe_params.PFSA + 1.96 * mm.bse.PFSA, Studies=sb.study_id.nunique(),
                  Records=len(sb), Basis='Across membranes (mixed model, random study intercept)'))
    pd.DataFrame(T).to_csv(out('within_factor_effects.csv'), index=False)
    pd.DataFrame(crow).to_csv(out('within_cofactors_by_mwco.csv'), index=False)

    # variance decomposition (model A and model B records, ML fits, Shapley values over three blocks)
    VD = []
    for vd_model in ['A', 'B']:
        b = V[vd_model][0].copy()
        GB = {'Size (ratio)': ['ratio'], 'Chain length and head group': ['carbon_number', 'PFSA'],
              'Electrostatic (charge class, feed pH, pH_miss)': ['pos', 'neu', 'pH_c', 'pH_miss']}
        names = list(GB)

        def vfit(terms):
            m = smf.mixedlm('y~' + ('+'.join(terms) if terms else '1'), b, groups=b.study_id).fit(reml=False)
            return (np.var(m.predict(b)) if terms else 0.0), float(m.cov_re.iloc[0, 0]), m.scale
        res = {frozenset(sub): vfit(sum([GB[names[i]] for i in sub], [])) for kk in range(4) for sub in itertools.combinations(range(3), kk)}
        fx, u, e = res[frozenset(range(3))]; tot = fx + u + e
        r2m = lambda s_: res[s_][0] / sum(res[s_])
        shap = {names[i]: sum(math.factorial(len(s_)) * math.factorial(2 - len(s_)) / 6 * (r2m(s_ | {i}) - r2m(s_)) for s_ in res if i not in s_) for i in range(3)}
        D = pd.DataFrame([dict(Component=n, Share_pct=100 * shap[n], Alone_pct=100 * r2m(frozenset([i]))) for i, n in enumerate(names)] +
                         [dict(Component='Fixed effects total (marginal R2)', Share_pct=100 * fx / tot), dict(Component='Between-study (random intercept)', Share_pct=100 * u / tot),
                          dict(Component='Within-study residual', Share_pct=100 * e / tot)])
        D['model'] = vd_model; D['records'] = len(b); D['studies'] = b.study_id.nunique(); VD.append(D)
    pd.concat(VD).to_csv(out('mech_variance_decomposition.csv'), index=False)

    # chain-length slope by MWCO class against the size-only expectation
    mB = fit(*V['B'])
    s = d[d.PFAS_class.isin(['PFCA', 'PFSA']) & d.C.between(4, 12)].copy(); s['PFSA'] = (s.PFAS_class == 'PFSA').astype(float)
    s['mc'] = pd.cut(s.mwco, [0, 300, 1000, 1e9], labels=['below 300 Da', '300 to 1,000 Da', 'above 1,000 Da']).astype(object)
    rows = []
    for mc in ['below 300 Da', '300 to 1,000 Da']:
        t = s[s.mc == mc].groupby('grp').filter(lambda x: x.C.nunique() > 1).copy()
        for c in ['C', 'PFSA', 'y']:
            t[c + '_d'] = t[c] - t.groupby('grp')[c].transform('mean')
        m = ols_cl(t, 'y_d~C_d+PFSA_d-1'); G = t.study_id.nunique()
        rows.append(dict(MWCO_class=mc, Studies=G, Records=len(t), Chain_slope=m.params.C_d, SE=m.bse.C_d, CI95_lo=m.params.C_d - tq(G) * m.bse.C_d,
                         CI95_hi=m.params.C_d + tq(G) * m.bse.C_d, Size_only_expectation_modelA=mA.fe_params.ratio * np.log10(464.08 / 414.07),
                         Size_only_expectation_modelB=mB.fe_params.ratio * np.log10(464.08 / 414.07)))
    pd.DataFrame(rows).to_csv(out('mech_chain_by_mwco.csv'), index=False)

    # residuals over a size-only mixed model (fitted to the model A records)
    ms = smf.mixedlm('y~ratio', b, groups=b.study_id).fit(reml=False)
    q = d[d.mwco.notna() & d.MW.notna() & d.PFAS_class.isin(['PFCA', 'PFSA']) & d.C.between(4, 12)].copy(); q['ratio'] = np.log10(q.MW / q.mwco)
    q['res'] = q.y - (ms.fe_params.Intercept + ms.fe_params.ratio * q.ratio)
    q['mc'] = pd.cut(q.mwco, [0, 300, 1000, 1e9], labels=['below 300 Da', '300 to 1,000 Da', 'above 1,000 Da']).astype(object)
    q['chain'] = np.where(q.C <= 6, 'Short (C4 to C6)', np.where(q.C >= 8, 'Long (C8 to C12)', 'C7'))
    RS = q[q.chain != 'C7'].groupby(['mc', 'chain']).agg(Studies=('study_id', 'nunique'), Records=('res', 'size'), Median_residual=('res', 'median'),
                                                        Median_rejection=('rejection_pct', 'median')).reset_index()
    RS['size_only_slope'] = ms.fe_params.ratio; RS.to_csv(out('mech_residual_by_mwco.csv'), index=False)

    # feed pH effect within membrane and PFAS, by subset
    e = prep('pH', None); e['mc'] = pd.cut(e.mwco, [0, 300, 1000, 1e9], labels=['below 300 Da', '300 to 1,000 Da', 'above 1,000 Da']).astype(object)
    e['chain'] = np.where(e.C <= 6, 'Short (C4 to C6)', np.where(e.C >= 8, 'Long (C8 and above)', 'other'))
    rows = []
    for lab, sub in [('All', e)] + [(f'MWCO {k_}', e[e.mc == k_]) for k_ in ['below 300 Da', '300 to 1,000 Da']] + \
                    [(k_, e[e.chain == k_]) for k_ in ['Short (C4 to C6)', 'Long (C8 and above)']]:
        if sub.study_id.nunique() < 2:
            continue
        b_, se_ = slope(sub); G = sub.study_id.nunique()
        rows.append(dict(Subset=lab, Studies=G, Records=len(sub), pH_effect=b_, SE=se_, CI95_lo=b_ - tq(G) * se_, CI95_hi=b_ + tq(G) * se_))
    pd.DataFrame(rows).to_csv(out('mech_pH_by_subset.csv'), index=False)
    pd.DataFrame(cnt, columns=['Item', 'Records (or value)', 'Studies']).to_csv(out('within_set_counts.csv'), index=False)


def blocks(R):
    """Block Shapley decomposition of the held-out R2 of gradient boosting (analysis set, 20 variables in 4 blocks)."""
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    from sklearn.metrics import r2_score
    from sklearn.model_selection import GroupShuffleSplit
    d = R[R.in_analysis_set == 'Yes'].copy().reset_index(drop=True)
    d['mz'] = num(d.zeta_mV); d['mw'] = num(d.MWCO_Da)
    for c in ['feed_pH', 'ionic_strength_mM', 'MW_g_mol', 'carbon_number', 'pore_nm', 'monovalent_cation_mM', 'divalent_cation_mM', 'pressure_bar',
              'PWP_LMH_bar', 'feed_conc_ug_L', 'temperature_C', 'DOC_mg_L', 'WCA_deg']:
        d[c] = num(d[c])
    p = (d.rejection_pct / 100).clip(.005, .995); d['y'] = np.log(p / (1 - p))
    d['logMWCO'] = np.log10(d.mw); d['ratio'] = np.log10(d.MW_g_mol / d.mw); d['logIS'] = np.log10(d.ionic_strength_mM.clip(lower=0.01))
    d['PFSA'] = (d.PFAS_class == 'PFSA').astype(float); d['PFCA'] = (d.PFAS_class == 'PFCA').astype(float)
    d['logP'] = np.log10(d.pressure_bar.clip(lower=0.1)); d['logC'] = np.log10(d.feed_conc_ug_L.clip(lower=0.001)); d['logPWP'] = np.log10(d.PWP_LMH_bar.clip(lower=0.01))
    d['real'] = (d.feed_matrix_type == 'Real water').astype(float); d['lab'] = (d.membrane_origin == 'Laboratory').astype(float)
    B = {'Steric (size)': ['logMWCO', 'pore_nm', 'MW_g_mol', 'ratio'],
         'Electrostatic': ['mz', 'feed_pH', 'logIS', 'monovalent_cation_mM', 'divalent_cation_mM'],
         'Hydrophobic / chemistry (adsorption proxy)': ['carbon_number', 'PFSA', 'PFCA', 'WCA_deg'],
         'Operational and matrix': ['logP', 'logC', 'logPWP', 'temperature_C', 'DOC_mg_L', 'real', 'lab']}
    names = list(B)
    spl = list(GroupShuffleSplit(n_splits=25, test_size=.25, random_state=0).split(d, groups=d.study_id))

    def cvr2(cols):
        if not cols:
            return 0.0
        s = []
        for tr, te in spl:
            m = H(max_iter=200, learning_rate=.06, max_depth=4, min_samples_leaf=20, l2_regularization=1.0, random_state=0).fit(d.loc[tr, cols], d.y[tr])
            s.append(r2_score(d.y[te], m.predict(d.loc[te, cols])))
        return float(np.mean(s))
    res = {}
    for k in range(len(names) + 1):
        for sub in itertools.combinations(range(len(names)), k):
            res[frozenset(sub)] = max(cvr2(sum([B[names[i]] for i in sub], [])), -1)
    n = len(names); full = frozenset(range(n)); shap = {}
    for i in range(n):
        shap[names[i]] = sum(math.factorial(len(sub)) * math.factorial(n - len(sub) - 1) / math.factorial(n) * (res[sub | {i}] - v) for sub, v in res.items() if i not in sub)
    T = pd.DataFrame({'alone_R2': {names[i]: res[frozenset([i])] for i in range(n)}, 'Shapley_share': shap,
                      'drop_loss': {names[i]: res[full] - res[full - {i}] for i in range(n)}})
    T['Shapley_pct_of_full'] = T.Shapley_share / res[full] * 100
    T.index.name = 'Block'
    T.to_csv(out('mech_blocks_gbm.csv'))
    print('held-out R2 of the full model (logit, held-out studies):', round(res[full], 3))
    print(T.round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skip-blocks', action='store_true')
    a = ap.parse_args()
    R = load_records(); d_an = analysis_set(R)
    within_effects(R, d_an)
    pd.set_option('display.width', 250)
    for f_ in ['within_set_counts', 'within_factor_effects', 'within_cofactors_by_mwco', 'mech_variance_decomposition', 'mech_chain_by_mwco',
               'mech_residual_by_mwco', 'mech_pH_by_subset']:
        print('==', f_); print(pd.read_csv(out(f_ + '.csv')).round(3).to_string(index=False))
    if not a.skip_blocks:
        blocks(R)


if __name__ == '__main__':
    main()
