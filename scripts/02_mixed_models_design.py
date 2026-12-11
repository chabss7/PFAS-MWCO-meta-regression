"""Step 2: mixed-effects models and MWCO design values.

Models (random study intercept, REML): B (primary; MWCO measured in the same study), A_excl_nominal (sensitivity
analysis; model set A without manufacturer-nominal MWCO records), A (all NF records with an MWCO) and C (zeta potential
and ionic strength). Reference conditions: feed pH 7, negatively charged membrane (model C: zeta potential -25 mV,
ionic strength 1 mM).

For each model, PFAS and target rejection (80, 90, 95, 99%):
  * MWCO at the median prediction (fixed-effect curve, study effect 0) with a 95% Wald confidence interval obtained by
    parametric simulation from the estimated covariance matrix of the fixed effects (20,000 draws). The cluster-bootstrap
    confidence interval is computed in step 3;
  * the 95% prediction interval of the rejection of a single record in a new study at the median-prediction MWCO;
  * the predictive probability of reaching the target at MWCO = MW, with and without the variance of the estimated
    linear predictor (full prediction interval);
  * supplementary probability-based bounds: plug-in prediction bounds (MWCO at which a single record in a new study
    reaches the target with probability 0.8, 0.9 and 0.95; sigma_tot^2 = sigma_u^2 + sigma_e^2), the 80% and 90% bounds
    from the full prediction interval and the 80% bound with sigma_u only or sigma_e only.
Probability curve: for MWCO 80 to 2,000 Da (10 Da steps) the median predicted rejection with its 95% confidence band,
the 95% prediction interval and the predictive probability of reaching 90% rejection.

Outputs: results/design_fits.csv, design_coefficients.csv, design_bounds.csv, design_prob_curves.csv, design_conditions.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403

SEED = 1          # random seed of the parametric simulation for the Wald intervals
NSIM = 20000      # number of simulated fixed-effect vectors


def main():
    d = analysis_set()
    V = model_sets(d)
    rng = np.random.default_rng(SEED)
    fits, coefs, rows, curves, M = [], [], [], [], {}
    for name, (s, f) in V.items():        # order A, B, C, A_excl_nominal fixes the random stream
        m = fit(s, f); M[name] = m
        su, se, st = sds(m); fe = m.fe_params
        n, Vb = fe_cov(m)
        fits.append(dict(model=name, records=len(s), studies=s.study_id.nunique(), membranes=s.membrane_id.nunique(), formula=f,
                         converged=m.converged, MWCO_min=s.mw.min(), MWCO_max=s.mw.max(), slope=fe['ratio'], slope_se=m.bse['ratio'],
                         sd_u=su, sd_e=se, sd_tot=st, ICC=su ** 2 / st ** 2, median_to_q80_factor=10 ** (norm.ppf(.8) * st / fe['ratio']),
                         pH_miss_records=int(s.pH_miss.sum()), approx_share=float((s.rejection_type == 'Approximate').mean()),
                         commercial_records=int((s.membrane_origin.astype(str).str.startswith('Commercial')).sum()),
                         pos_studies=s[s.pos == 1].study_id.nunique(), neu_studies=s[s.neu == 1].study_id.nunique(), REML_llf=m.llf))
        for t in fe.index:
            coefs.append(dict(model=name, term=t, estimate=fe[t], SE=m.bse[t], CI95_lo=fe[t] - 1.96 * m.bse[t], CI95_hi=fe[t] + 1.96 * m.bse[t],
                              z=fe[t] / m.bse[t], p=m.pvalues[t]))
        Dr = pd.DataFrame(rng.multivariate_normal(fe.values, Vb, NSIM), columns=n)
        for p, mw, C, pf in PF:
            for t in TARGETS:
                L = np.log(t / (1 - t))
                typ = bound(fe, st, mw, C, pf, t, 0.5)
                xs = sum(Dr.get(k, 0) * v for k, v in {'Intercept': 1, 'PFSA': pf, 'carbon_number': C, **COND}.items() if k in Dr)
                sim = mw / 10 ** ((L - xs) / Dr['ratio'])
                lo, hi = np.percentile(sim, [2.5, 97.5])
                eta_mw = xref(fe, C, pf)    # linear predictor at MWCO = MW (size term zero)
                r = dict(model=name, PFAS=p, MW=mw, target_pct=int(round(t * 100)),
                         MWCO_median=typ, median_CI95_wald_lo=lo, median_CI95_wald_hi=hi,
                         PI95_rejection_at_median_MWCO_lo=expit_pct(L - 1.96 * st), PI95_rejection_at_median_MWCO_hi=expit_pct(L + 1.96 * st),
                         median_rejection_at_MW_pct=expit_pct(eta_mw),
                         P_at_MW=float(p_new(m, mw, C, pf, mw, t)), P_at_MW_fullPI=float(p_new(m, mw, C, pf, mw, t, param_var=True)),
                         P_at_median_MWCO_fullPI=float(p_new(m, mw, C, pf, typ, t, param_var=True)),
                         P_at_median_CI_lo=float(p_new(m, mw, C, pf, lo, t)), P_at_median_CI_hi=float(p_new(m, mw, C, pf, hi, t)),
                         MWCO_q80=bound(fe, st, mw, C, pf, t, 0.8), MWCO_q90=bound(fe, st, mw, C, pf, t, 0.9), MWCO_q95=bound(fe, st, mw, C, pf, t, 0.95),
                         MWCO_q80_fullPI=bound_pi(m, mw, C, pf, t, 0.8), MWCO_q90_fullPI=bound_pi(m, mw, C, pf, t, 0.9),
                         MWCO_q80_sigma_u_only=bound(fe, su, mw, C, pf, t, 0.8), MWCO_q80_sigma_e_only=bound(fe, se, mw, C, pf, t, 0.8))
                r['median_over_MW'] = typ / mw
                r['q80_over_MW'] = r['MWCO_q80'] / mw
                rows.append(r)
            for mwco in np.arange(80, 2001, 10):
                eta = xref(fe, C, pf) + fe['ratio'] * np.log10(mw / mwco)
                c = cvec(n, mw, C, pf, mwco); vf = c @ Vb @ c
                curves.append(dict(model=name, PFAS=p, MWCO=mwco, median_rejection_pct=expit_pct(eta),
                                   median_CI95_lo=expit_pct(eta - 1.96 * np.sqrt(vf)), median_CI95_hi=expit_pct(eta + 1.96 * np.sqrt(vf)),
                                   PI95_lo=expit_pct(eta - 1.96 * np.sqrt(st ** 2 + vf)), PI95_hi=expit_pct(eta + 1.96 * np.sqrt(st ** 2 + vf)),
                                   P90_plugin=norm.cdf((eta - np.log(9)) / st), P90_fullPI=norm.cdf((eta - np.log(9)) / np.sqrt(st ** 2 + vf)),
                                   within_data_range=bool(s.mw.min() <= mwco <= s.mw.max())))
        print(name, 'fitted', flush=True)
    order = lambda T: T.assign(_o=T.model.map(MODEL_ORDER.index)).sort_values('_o', kind='stable').drop(columns='_o')
    FT = order(pd.DataFrame(fits)); FT.to_csv(out('design_fits.csv'), index=False)
    order(pd.DataFrame(coefs)).to_csv(out('design_coefficients.csv'), index=False)
    BT = order(pd.DataFrame(rows)); BT.to_csv(out('design_bounds.csv'), index=False)
    order(pd.DataFrame(curves)).to_csv(out('design_prob_curves.csv'), index=False)
    # design values for 90% rejection under other feed pH values and charge classes
    cr = []
    for name in ['B', 'A_excl_nominal', 'A']:
        m = M[name]; fe = m.fe_params; st = sds(m)[2]
        for p, mw, C, pf in [x for x in PF if x[0] in ('PFBA', 'PFHxA', 'PFBS', 'PFOA', 'PFOS')]:
            for lab, cond in [(f'pH {ph}, negative', dict(COND, pH_c=ph - 7.0)) for ph in (5, 6, 7, 8, 9)] + \
                             [('pH 7, positive', dict(COND, pos=1.0)), ('pH 7, near neutral', dict(COND, neu=1.0))]:
                cr.append(dict(model=name, PFAS=p, condition=lab, MWCO_median=bound(fe, st, mw, C, pf, .9, .5, cond),
                               MWCO_q80=bound(fe, st, mw, C, pf, .9, .8, cond)))
    pd.DataFrame(cr).to_csv(out('design_conditions.csv'), index=False)
    pd.set_option('display.width', 250)
    print(FT[['model', 'records', 'studies', 'slope', 'slope_se', 'sd_u', 'sd_e', 'sd_tot']].round(3).to_string(index=False))
    print(BT[BT.target_pct == 90][['model', 'PFAS', 'MWCO_median', 'median_CI95_wald_lo', 'median_CI95_wald_hi', 'P_at_MW']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
