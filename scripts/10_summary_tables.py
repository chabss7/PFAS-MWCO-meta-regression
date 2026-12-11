"""Step 10: formatted summary tables for the manuscript and the Supporting Information.

Reads the CSV files of steps 2 to 9 (missing inputs are skipped) and writes rounded tables:
  table_design_mwco_90.csv          design MWCO for 90% rejection at pH 7, negatively charged membrane: MWCO at the median
                                    prediction with 95% Wald and cluster-bootstrap CIs, 95% prediction interval of the
                                    rejection at that MWCO, predictive probability and median rejection at MWCO = MW;
                                    models B (primary) and A_excl_nominal (sensitivity analysis)
  table_S_design_mwco_90_A_C.csv    the same for models A and C
  table_S_probability_bounds_90.csv supplementary probability-based bounds (80, 90, 95%; full prediction interval;
                                    sigma_u only and sigma_e only), all models
  table_S_design_conditions.csv     median-prediction MWCO under other feed pH values and charge classes
  table_mixed_model_coefficients.csv fixed effects and variance components of the mixed models
  table_ml_benchmark.csv            R2 (logit scale) and MAE (percentage points) of the five ML models
  table_ml_agreement.csv            ML 90% boundary and MWCO dependence against the model B confidence intervals
  table_within_membrane_effects.csv within-membrane factor effects
MWCO values are rounded to 10 Da below 1,000 Da and to 100 Da above.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import MODEL_ORDER, np, out, pd  # noqa: E402


def r10(v):
    if pd.isna(v):
        return ''
    if v == np.inf:
        return '>2000'
    if v == -np.inf:
        return '<80'
    return f'{int(round(v, -1)):,}' if v < 1000 else f'{int(round(v, -2)):,}'


ci = lambda a, b: f'{r10(a)} to {r10(b)}'


def design_tables():
    f = out('design_bounds_with_CI.csv')
    if not f.exists():
        return
    M = pd.read_csv(f); S = M[M.target_pct == 90].copy()
    T = pd.DataFrame({
        'Model': S.model, 'PFAS': S.PFAS, 'MW (g/mol)': S.MW,
        'MWCO at median prediction (Da)': S.MWCO_median.map(r10),
        '95% CI, Wald': [ci(a, b) for a, b in zip(S.median_CI95_wald_lo, S.median_CI95_wald_hi)],
        '95% CI, cluster bootstrap': [ci(a, b) for a, b in zip(S.median_CI95_boot_lo, S.median_CI95_boot_hi)],
        '95% PI of rejection at that MWCO (%)': [f'{a:.1f} to {b:.1f}' for a, b in zip(S.PI95_rejection_at_median_MWCO_lo, S.PI95_rejection_at_median_MWCO_hi)],
        'P(rejection >= 90%) at MWCO = MW': S.P_at_MW.round(2),
        'P at MWCO = MW, 95% CI bootstrap': [f'{a:.2f} to {b:.2f}' for a, b in zip(S.p_at_MW_lo, S.p_at_MW_hi)],
        'P at MWCO = MW, full PI': S.P_at_MW_fullPI.round(2),
        'Median predicted rejection at MWCO = MW (%)': S.median_rejection_at_MW_pct.round(1),
        'MWCO at median prediction / MW': S.median_over_MW.round(2)})
    T[T.Model.isin(['B', 'A_excl_nominal'])].to_csv(out('table_design_mwco_90.csv'), index=False)
    T[T.Model.isin(['A', 'C'])].to_csv(out('table_S_design_mwco_90_A_C.csv'), index=False)
    P = pd.DataFrame({
        'Model': S.model, 'PFAS': S.PFAS,
        '80% bound, plug-in (Da)': S.MWCO_q80.map(r10), '80% bound, 95% CI bootstrap': [ci(a, b) for a, b in zip(S.a80_lo, S.a80_hi)],
        '90% bound (Da)': S.MWCO_q90.map(r10), '95% bound (Da)': S.MWCO_q95.map(r10),
        '80% bound, full PI (Da)': S.MWCO_q80_fullPI.map(r10), '90% bound, full PI (Da)': S.MWCO_q90_fullPI.map(r10),
        '80% bound, sigma_u only (Da)': S.MWCO_q80_sigma_u_only.map(r10), '80% bound, sigma_e only (Da)': S.MWCO_q80_sigma_e_only.map(r10),
        '80% bound / MW': S.q80_over_MW.round(2), 'P at median-prediction MWCO, full PI': S.P_at_median_MWCO_fullPI.round(3)})
    P.to_csv(out('table_S_probability_bounds_90.csv'), index=False)
    f = out('design_conditions.csv')
    if f.exists():
        C = pd.read_csv(f)
        C.assign(MWCO_median=C.MWCO_median.map(r10), MWCO_q80=C.MWCO_q80.map(r10)).rename(
            columns={'MWCO_median': 'MWCO at median prediction (Da)', 'MWCO_q80': '80% bound, plug-in (Da)'}).to_csv(out('table_S_design_conditions.csv'), index=False)


def coef_table():
    f1, f2 = out('design_coefficients.csv'), out('design_fits.csv')
    if not (f1.exists() and f2.exists()):
        return
    C = pd.read_csv(f1); Ft = pd.read_csv(f2).set_index('model'); rows = []
    for m in MODEL_ORDER:
        for _, r in C[C.model == m].iterrows():
            rows.append(dict(Model=m, Term=r.term, Estimate=round(r.estimate, 3), SE=round(r.SE, 3), CI95=f'{r.CI95_lo:.3f} to {r.CI95_hi:.3f}', p=f'{r.p:.2g}'))
        x = Ft.loc[m]
        for lab, v in [('sigma_u (between-study SD)', x.sd_u), ('sigma_e (residual SD)', x.sd_e), ('sigma_tot', x.sd_tot), ('ICC', x.ICC),
                       ('Records', x.records), ('Studies', x.studies)]:
            rows.append(dict(Model=m, Term=lab, Estimate=round(float(v), 3)))
    pd.DataFrame(rows).to_csv(out('table_mixed_model_coefficients.csv'), index=False)


def ml_tables():
    f = out('ml_metrics.csv')
    if f.exists():
        M = pd.read_csv(f); rows = []
        for model in M.model.unique():
            g = M[M.model == model].set_index('validation'); r = {'Model': model}
            for v, lab in [('Repeated random 80:20 (10 repeats)', 'Random 80:20'), ('Study-grouped 5-fold (GroupKFold)', 'Study-grouped 5-fold'),
                           ('Leave-one-study-out', 'LOSO')]:
                if v in g.index and g.loc[v, 'status'] == 'complete':
                    x = g.loc[v]
                    r[f'{lab} R2'] = f'{x.R2_logit:.2f}' + (f' ({x.R2_sd:.2f})' if 'R2_sd' in x and pd.notna(x.R2_sd) else '')
                    r[f'{lab} MAE (%-points)'] = f'{x.MAE_pct:.2f}'
                elif v in g.index:
                    r[f'{lab} R2'] = g.loc[v, 'status']
            if 'any' in g.index:
                r['Random 80:20 R2'] = r['Study-grouped 5-fold R2'] = r['LOSO R2'] = '0'
                r['Random 80:20 MAE (%-points)'] = r['Study-grouped 5-fold MAE (%-points)'] = r['LOSO MAE (%-points)'] = f"{g.loc['any', 'MAE_pct']:.2f}"
            rows.append(r)
        pd.DataFrame(rows).to_csv(out('table_ml_benchmark.csv'), index=False)
    f = out('agreement_bounds.csv')
    if f.exists():
        A = pd.read_csv(f); rows = []
        for _, r in A.iterrows():
            rows.append({'ML model': r.ML_model, 'PFAS': r.PFAS, 'Model B MWCO at median prediction (95% CI)': f'{r10(r.B_median_MWCO)} ({ci(r.B_CI95_lo, r.B_CI95_hi)})',
                         'ML 90% boundary, reference curve': r10(r.ML_ref_bound90), 'ML 90% boundary, partial dependence': r10(r.ML_pd_bound90),
                         'ML boundary over grouped folds': ci(r.ML_fold_min, r.ML_fold_max), 'ML MWCO dependence (logit per log10 unit)': round(r.ML_ref_dependence, 2),
                         'Boundary inside model B CI': r.bound_in_B_CI, 'Dependence inside model B slope CI': r.dependence_in_B_CI})
        pd.DataFrame(rows).to_csv(out('table_ml_agreement.csv'), index=False)


def within_table():
    f = out('within_factor_effects.csv')
    if not f.exists():
        return
    W = pd.read_csv(f)
    pd.DataFrame({'Factor': W.Factor, 'Unit': W.Unit, 'Effect (logit)': W.Effect.round(2), '95% CI': [f'{a:+.2f} to {b:+.2f}' for a, b in zip(W.CI95_lo, W.CI95_hi)],
                  'Studies': W.Studies, 'Records': W.Records, 'Studies with increase / decrease': [
                      '' if pd.isna(a) else f'{int(a)} / {int(b)}' for a, b in zip(W.get('Studies_increase', np.nan), W.get('Studies_decrease', np.nan))],
                  'Basis': W.Basis}).to_csv(out('table_within_membrane_effects.csv'), index=False)


def main():
    design_tables(); coef_table(); ml_tables(); within_table()
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 20)
    f = out('table_design_mwco_90.csv')
    if f.exists():
        print(pd.read_csv(f).iloc[:, :8].to_string(index=False))


if __name__ == '__main__':
    main()
