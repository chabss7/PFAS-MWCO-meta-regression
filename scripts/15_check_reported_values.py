"""Step 15: compare the outputs in results/ with the values reported in the manuscript and Supplementary material.

Each check reads one output file, rounds the computed value as it is reported and compares it with the reported value.
Each label starts with the section, table or figure of the manuscript or Supplementary material in which the value is
reported; "Descriptive" marks values computed by the package that the current text does not quote.
Checks whose output file or value is missing (TabPFN without its checkpoint, the comparison with the supporting dataset
of Tomsovic et al. without that file, or the RO sensitivity when step 14 was skipped) are listed as MISSING. Output: results/check_reported_values.csv; the script exits with status 1 if any check fails.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import RESULTS  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_cache = {}


def rd(name):
    p = RESULTS / name
    if name not in _cache:
        _cache[name] = pd.read_csv(p) if p.exists() else None
    return _cache[name]


def r10(x):
    """Round an MWCO as in the tables (10 Da)."""
    return int(round(x / 10.0) * 10)


def ro_ml_r2(fun, all_models=False):
    d = rd('ro_sensitivity/ml_metrics.csv')
    if d is None:
        raise FileNotFoundError('ro_sensitivity/ml_metrics.csv')
    v = d.query("validation == 'Leave-one-study-out'").R2_logit
    if all_models and (len(v) < 5 or v.isna().any()):  # the value belongs to a model that was not run (TabPFN)
        raise FileNotFoundError('ro_sensitivity/ml_metrics.csv: not all five models')
    return R2(fun(v.dropna()))


def cell(name, where, col):
    d = rd(name)
    if d is None:
        raise FileNotFoundError(name)
    for k, v in where.items():
        d = d[d[k] == v]
    if len(d) == 0:  # the item was not computed (optional input or model not available)
        raise FileNotFoundError(f'{name}: no row for {where}')
    if len(d) != 1:
        raise KeyError(f'{name}: {len(d)} rows for {where}')
    return d.iloc[0][col]


def desc(item):
    return cell('descriptive_statistics.csv', {'item': item}, 'value')


def coef(model, term, col='estimate'):
    return cell('design_coefficients.csv', {'model': model, 'term': term}, col)


def boot(model, term, col):
    return cell('coef_boot_quantiles.csv', {'model': model, 'term': term}, col)


def dsg(model, pfas, col, target=90):
    return cell('design_bounds_with_CI.csv', {'model': model, 'PFAS': pfas, 'target_pct': target}, col)


def rob(base, analysis, col):
    return cell('robust_bounds.csv', {'base_model': base, 'analysis': analysis}, col)


def add_d(analysis, group, col):
    return cell('add_sensitivity_design.csv', {'analysis': analysis, 'group': group}, col)


def add_t(analysis, col='estimate'):
    return cell('add_sensitivity_tests.csv', {'analysis': analysis}, col)


def loso(model, subset, col):
    return cell('loso_validation.csv', {'model': model, 'subset': subset}, col)


def ml(model, validation, col='R2_logit', name='ml_metrics.csv'):
    return cell(name, {'model': model, 'validation': validation}, col)


def tgt(pfas, target, col):
    return cell('target_design_mwco.csv', {'PFAS': pfas, 'target_pct': target}, col)


def fce(item, col):
    return cell('feed_conc_effect.csv', {'item': item}, col)


def pwp(item, col='value'):
    return cell('permeance_summary.csv', {'item': item}, col)


def lt(target, col):
    return cell('loso_targets.csv', {'target_pct': target}, col)


def lbc(model, cls, col):
    return cell('loso_by_concentration.csv', {'model': model, 'feed_concentration': cls}, col)


def scc(subset, col):
    return cell('short_chain_checks.csv', {'subset': subset}, col)


def lfm(model, subset, col):
    return cell('loso_by_feed_matrix.csv', {'model': model, 'subset': subset}, col)


def fmi(item, col='value'):
    return cell('feed_matrix_indicator.csv', {'item': item}, col)


def prs(subset, col='slope'):
    return cell('permeance_rejection_slopes.csv', {'subset': subset}, col)


R2 = lambda x: round(float(x), 2)
R3 = lambda x: round(float(x), 3)
PCT = lambda x: int(np.floor(100 * float(x) + 0.5))
INT = lambda x: int(np.floor(float(x) + 0.5))
P1 = lambda x: round(float(x), 1)

CHECKS = [
    # Section 3.1 and descriptive statistics
    ('2.1 database records', 6838, lambda: INT(desc('Database records')), None),
    ('2.1 database studies', 135, lambda: INT(desc('Database studies')), None),
    ('Descriptive: studies since 2020', 107, lambda: INT(desc('Studies published since 2020')), None),
    ('S2.2 records curated in this study', 4335, lambda: INT(desc('Records curated in this study')), None),
    ('S2.2 NF records', 4708, lambda: INT(desc('NF records')), None),
    ('3.6 ceramic records', 33, lambda: INT(desc('Ceramic membrane records')), None),
    ('3.1 Tomsovic records changed', 1731, lambda: INT(desc('Tomsovic records changed (rejection > 0.5 pp, censoring, zeta, feed pH or concentration)')), None),
    ('3.1 rejection differs > 0.5 pp', 225, lambda: INT(desc('Rejection differs by more than 0.5 percentage points: records')), None),
    ('3.1 recoded as censored', 340, lambda: INT(desc('Recoded as censored lower bounds')), None),
    ('3.1 zeta differs > 1 mV', 884, lambda: INT(desc('Zeta potential differs by more than 1 mV')), None),
    ('3.1 MWCO added', 2295, lambda: INT(desc('MWCO added (not in the supporting dataset)')), None),
    ('S2.2 PFCA records', 1279, lambda: INT(desc('Analysis set: PFCA records')), None),
    ('S2.2 short-chain records', 1059, lambda: INT(desc('Analysis set: short-chain records')), None),
    ('3.1 MWCO measured in same study', 1517, lambda: INT(desc('Analysis set: MWCO measured in the same study')), None),
    ('S2.2 non-anionic records in model B', 50, lambda: INT(desc('Model B: records of non-anionic compounds')), None),
    ('S2.2 model B records at feed pH of 3 or below', 8, lambda: INT(desc('Model B: records with feed pH of 3 or below')), None),
    ('S8 polyamide separation layers in model B (%)', 79, lambda: INT(desc('Model B: polyamide separation layers (%)')), None),
    ('S2.2 probe not distinguished (%)', 90, lambda: INT(desc('Model B: probe not distinguished (%)')), None),
    ('3.5 ultrapure or model water (%)', 87, lambda: INT(desc('Analysis set: ultrapure or model water (%)')), None),
    # Table 1
    ('Table 1 model B records', 1301, lambda: INT(cell('design_fits.csv', {'model': 'B'}, 'records')), None),
    ('Table 1 model A records', 2355, lambda: INT(cell('design_fits.csv', {'model': 'A'}, 'records')), None),
    ('Table 1 model C records', 1611, lambda: INT(cell('design_fits.csv', {'model': 'C'}, 'records')), None),
    # Section 3.2
    ('3.2 size slope model B', 3.20, lambda: R2(coef('B', 'ratio')), None),
    ('3.2 slope bootstrap CI low', 2.33, lambda: R2(boot('B', 'ratio', 'boot_lo')), None),
    ('3.2 slope bootstrap CI high', 4.39, lambda: R2(boot('B', 'ratio', 'boot_hi')), None),
    ('3.5 slope model A without nominal', 2.86, lambda: R2(coef('A_excl_nominal', 'ratio')), None),
    ('3.5 slope model A', 1.71, lambda: R2(coef('A', 'ratio')), None),
    ('3.2 ICC model B', 0.42, lambda: R2(cell('design_fits.csv', {'model': 'B'}, 'ICC')), None),
    ('Table S5 sd_u model B', 0.80, lambda: R2(cell('design_fits.csv', {'model': 'B'}, 'sd_u')), None),
    ('Table S5 sd_e model B', 0.93, lambda: R2(cell('design_fits.csv', {'model': 'B'}, 'sd_e')), None),
    ('3.2 variance share of the electrostatic terms, model B (%)', 8, lambda: INT(cell('mech_variance_decomposition.csv', {'model': 'B', 'Component': 'Electrostatic (charge class, feed pH, pH_miss)'}, 'Share_pct')), None),
    ('3.2 chain-length coefficient', 0.135, lambda: R3(coef('B', 'carbon_number')), None),
    ('3.2 feed pH coefficient', 0.33, lambda: R2(coef('B', 'pH_c')), None),
    ('3.2 positive charge coefficient', -0.89, lambda: R2(coef('B', 'pos')), None),
    ('S2.2 bootstrap resamples with the positive class', 622, lambda: INT(boot('B', 'pos', 'reps')), None),
    ('3.2 within-membrane carbon number effect', 0.31, lambda: R2(cell('within_factor_effects.csv', {'Factor': 'Carbon number (PFCA, PFSA)'}, 'Effect')), None),
    ('3.2 interaction LR', 11.5, lambda: P1(add_t('Size ratio x carbon number interaction versus main model (ML)')), None),
    # Table 2 and Section 3.3
    ('Table 2 PFBA design MWCO', 190, lambda: r10(dsg('B', 'PFBA', 'MWCO_median')), None),
    ('Table 2 PFOA design MWCO', 530, lambda: r10(dsg('B', 'PFOA', 'MWCO_median')), None),
    ('Table 2 PFOA bootstrap CI low', 410, lambda: r10(dsg('B', 'PFOA', 'median_CI95_boot_lo')), None),
    ('Table 2 PFOA bootstrap CI high', 840, lambda: r10(dsg('B', 'PFOA', 'median_CI95_boot_hi')), None),
    ('Table 2 PFOS design MWCO', 610, lambda: r10(dsg('B', 'PFOS', 'MWCO_median')), None),
    ('Table 2 PFDA design MWCO', 800, lambda: r10(dsg('B', 'PFDA', 'MWCO_median')), None),
    ('Table 2 PFOA P(R >= 90%) at MW', 0.61, lambda: R2(dsg('B', 'PFOA', 'P_at_MW')), None),
    ('3.3 PFOA MWCO at P = 0.8', 250, lambda: r10(dsg('B', 'PFOA', 'MWCO_q80')), None),
    ('3.3 PFOA MWCO at P = 0.8, CI low', 190, lambda: r10(dsg('B', 'PFOA', 'a80_lo')), None),
    ('3.3 PFOA MWCO at P = 0.8, CI high', 360, lambda: r10(dsg('B', 'PFOA', 'a80_hi')), None),
    ('Table S4 PFOA at feed pH 9', 850, lambda: r10(cell('design_conditions.csv', {'model': 'B', 'PFAS': 'PFOA', 'condition': 'pH 9, negative'}, 'MWCO_median')), None),
    ('3.3 PFOA on positive membrane', 280, lambda: r10(cell('design_conditions.csv', {'model': 'B', 'PFAS': 'PFOA', 'condition': 'pH 7, positive'}, 'MWCO_median')), None),
    ('3.3 C <= 5 share at MWCO/MW 0.71 to 1.0 (%)', 32, lambda: INT(cell('add_ratio_window.csv', {'group': 'up to five carbon atoms'}, 'share_pct')), None),
    ('3.3 C >= 6 share at MWCO/MW 0.71 to 1.0 (%)', 72, lambda: INT(cell('add_ratio_window.csv', {'group': 'six or more carbon atoms'}, 'share_pct')), None),
    ('3.3 interaction model PFOA', 570, lambda: r10(rob('B', 'Size ratio x carbon number interaction', 'PFOA median')), None),
    # Section 3.4 (design MWCO for other targets and concentrations, feed pH map, permeance; step 16) and Sections S3, S6, S7
    ('3.4 PFOA design MWCO, 95%', 310, lambda: r10(tgt('PFOA', 95, 'design_MWCO')), None),
    ('3.4 PFOA design MWCO, 95%: CI low', 230, lambda: r10(tgt('PFOA', 95, 'CI95_boot_lo')), None),
    ('3.4 PFOA design MWCO, 95%: CI high', 430, lambda: r10(tgt('PFOA', 95, 'CI95_boot_hi')), None),
    ('3.4 PFOA design MWCO, 97%', 210, lambda: r10(tgt('PFOA', 97, 'design_MWCO')), None),
    ('3.4 PFOA design MWCO, 99%', 90, lambda: r10(tgt('PFOA', 99, 'design_MWCO')), None),
    ('Table S3 PFOS design MWCO, 95%', 350, lambda: r10(tgt('PFOS', 95, 'design_MWCO')), None),
    ('Table S3 PFOS design MWCO, 97%', 240, lambda: r10(tgt('PFOS', 97, 'design_MWCO')), None),
    ('Table S3 PFOS design MWCO, 99%', 110, lambda: r10(tgt('PFOS', 99, 'design_MWCO')), None),
    ('Fig. 4 PFOA design MWCO, 98%', 160, lambda: r10(tgt('PFOA', 98, 'design_MWCO')), None),
    ('3.4 PFOA design MWCO, 98%: CI low', 100, lambda: r10(tgt('PFOA', 98, 'CI95_boot_lo')), None),
    ('3.4 PFOA design MWCO, 98%: CI high', 230, lambda: r10(tgt('PFOA', 98, 'CI95_boot_hi')), None),
    ('Fig. 4b PFOA, feed 1,000 ng/L to 100 ng/L', 530, lambda: r10(cell('target_feed_scenarios.csv', {'PFAS': 'PFOA', 'target_permeate_ngL': 100, 'feed_ngL': 1000}, 'design_MWCO')), None),
    ('3.4 factor for 95%', 1.7, lambda: P1(cell('target_factors.csv', {'item': 'factor relative to 90%, target 95%'}, 'value')), None),
    ('3.4 factor for 99%', 5.6, lambda: P1(cell('target_factors.csv', {'item': 'factor relative to 90%, target 99%'}, 'value')), None),
    ('3.4 factor for 99%: CI high', 10.7, lambda: P1(cell('target_factors.csv', {'item': 'factor relative to 90%, target 99%'}, 'hi')), None),
    ('3.4 highest target within MWCO range, PFOA (%)', 98.4, lambda: P1(cell('target_factors.csv', {'item': 'highest target within MWCO range (%)', 'PFAS': 'PFOA'}, 'value')), None),
    ('3.4 highest target within MWCO range, PFBA (%)', 93.4, lambda: P1(cell('target_factors.csv', {'item': 'highest target within MWCO range (%)', 'PFAS': 'PFBA'}, 'value')), None),
    ('3.4 PFOA, feed 100 ng/L to 4 ng/L', 260, lambda: r10(cell('target_feed_scenarios.csv', {'PFAS': 'PFOA', 'target_permeate_ngL': 4, 'feed_ngL': 100}, 'design_MWCO')), None),
    ('3.4 PFOA, feed 200 ng/L to 4 ng/L', 160, lambda: r10(cell('target_feed_scenarios.csv', {'PFAS': 'PFOA', 'target_permeate_ngL': 4, 'feed_ngL': 200}, 'design_MWCO')), None),
    ('3.4 change of the design MWCO per pH unit (%)', 26, lambda: INT(100 * (10 ** (coef('B', 'pH_c') / coef('B', 'ratio')) - 1)), None),
    ('3.4 change per pH unit: CI low (%)', 8, lambda: INT(100 * (10 ** (boot('B', 'pH_c', 'boot_lo') / coef('B', 'ratio')) - 1)), None),
    ('3.4 change per pH unit: CI high (%)', 48, lambda: INT(100 * (10 ** (boot('B', 'pH_c', 'boot_hi') / coef('B', 'ratio')) - 1)), None),
    ('3.4 feed concentration effect within membrane', 0.18, lambda: R2(fce('within membrane and PFAS: effect per log10 feed concentration', 'estimate')), None),
    ('3.4 feed concentration effect: CI low', 0.02, lambda: R2(fce('within membrane and PFAS: effect per log10 feed concentration', 'lo')), None),
    ('3.4 feed concentration effect: CI high', 0.34, lambda: R2(fce('within membrane and PFAS: effect per log10 feed concentration', 'hi')), None),
    ('S6 feed concentration effect: records', 901, lambda: INT(fce('within membrane and PFAS: effect per log10 feed concentration', 'records')), None),
    ('3.4 PFOA 90% design MWCO with concentration effect over 3 log units', 360, lambda: r10(fce('design MWCO factor if the within-membrane effect held over 3 log units', 'PFOA_90')), None),
    ('S3 model B plus feed concentration: coefficient', 0.19, lambda: R2(fce('model B plus log10 feed concentration: coefficient', 'estimate')), None),
    ('S7 records with permeance', 1171, lambda: INT(pwp('records with permeance')), None),
    ('3.4 membranes with permeance', 91, lambda: INT(pwp('membranes with permeance')), None),
    ('3.4 permeance and MWCO: Pearson r', 0.12, lambda: R2(pwp('Pearson r, log10 permeance and log10 MWCO')), None),
    ('S7 permeance on MWCO within studies', 0.40, lambda: R2(pwp('within-study slope of log10 permeance on log10 MWCO')), None),
    ('S7 permeance on MWCO within studies: standard error', 0.27, lambda: R2(pwp('within-study slope of log10 permeance on log10 MWCO', 'se')), None),
    ('S7 permeance coefficient in model B', 0.12, lambda: R2(pwp('model B plus log10 permeance: coefficient')), None),
    ('3.4 membranes with PFOA rejection >= 90%', 63, lambda: INT(pwp('membranes with median PFOA rejection >= 90%')), None),
    ('3.4 of these, permeance >= 20', 23, lambda: INT(pwp('membranes with median PFOA rejection >= 90%', 'with_permeance_at_least_20')), None),
    # Section 3.5: held-out studies at other targets (step 16; Table S12)
    ('3.5 LOSO 95%: observed (%)', 41, lambda: PCT(lt(95, 'obs')), None),
    ('3.5 LOSO 95%: predicted (%)', 45, lambda: PCT(lt(95, 'pred')), None),
    ('Table S12 LOSO 80%: calibration slope', 1.04, lambda: R2(lt(80, 'cal_slope')), None),
    ('3.5 LOSO 95%: calibration slope', 0.62, lambda: R2(lt(95, 'cal_slope')), None),
    ('3.5 LOSO 95%: calibration slope, CI low', 0.27, lambda: R2(lt(95, 'cal_slope_lo')), None),
    ('3.5 LOSO 95%: calibration slope, CI high', 0.98, lambda: R2(lt(95, 'cal_slope_hi')), None),
    ('3.5 LOSO 99%: calibration slope', 0.51, lambda: R2(lt(99, 'cal_slope')), None),
    ('3.5 LOSO 95%, MWCO <= design: observed (%)', 63, lambda: PCT(lt(95, 'obs_at_or_below_design')), None),
    ('3.5 LOSO 95%, MWCO <= design: predicted (%)', 75, lambda: PCT(lt(95, 'pred_at_or_below_design')), None),
    ('3.5 LOSO 99%, MWCO <= design: observed (%)', 50, lambda: PCT(lt(99, 'obs_at_or_below_design')), None),
    ('3.5 LOSO 90%, P >= 0.8: observed (%)', 86, lambda: PCT(lt(90, 'obs_p80')), None),
    ('3.5 LOSO 90%, P >= 0.8: predicted (%)', 92, lambda: PCT(lt(90, 'pred_p80')), None),
    ('Table S12 LOSO 95%, P >= 0.8: observed (%)', 78, lambda: PCT(lt(95, 'obs_p80')), None),
    ('Table S12 LOSO 99%, P >= 0.8: observed (%)', 58, lambda: PCT(lt(99, 'obs_p80')), None),
    ('S4.4 records with rejection >= 99%', 194, lambda: INT(lt(99, 'records_reaching')), None),
    ('Table S12 Brier score, 99%', 0.115, lambda: R3(lt(99, 'brier')), None),
    # Sections 3.4 and 3.5: held-out predictions by feed concentration and short-chain checks (step 17; Table S13, Section S4.4)
    ('3.4 LOSO model A at 1 ug/L or less: records', 276, lambda: INT(lbc('A', '1 ug/L or less', 'records')), None),
    ('3.4 LOSO model A at 1 ug/L or less: observed (%)', 61, lambda: PCT(lbc('A', '1 ug/L or less', 'obs')), None),
    ('3.4 LOSO model A at 1 ug/L or less: predicted (%)', 62, lambda: PCT(lbc('A', '1 ug/L or less', 'pred')), None),
    ('S4.4 LOSO model B at 1 ug/L or less: observed (%)', 68, lambda: PCT(lbc('B', '1 ug/L or less', 'obs')), None),
    ('S4.4 LOSO model B at 1 ug/L or less: predicted (%)', 66, lambda: PCT(lbc('B', '1 ug/L or less', 'pred')), None),
    ('3.4 LOSO model A above 100 ug/L: observed (%)', 79, lambda: PCT(lbc('A', 'above 100 ug/L', 'obs')), None),
    ('3.4 LOSO model A above 100 ug/L: predicted (%)', 56, lambda: PCT(lbc('A', 'above 100 ug/L', 'pred')), None),
    ('3.5 C <= 5 held-out: observed (%)', 26, lambda: PCT(scc('C <= 5: all', 'obs')), None),
    ('3.5 C <= 5 held-out: predicted (%)', 41, lambda: PCT(scc('C <= 5: all', 'pred')), None),
    ('3.5 C <= 5 held-out: records', 337, lambda: INT(scc('C <= 5: all', 'records')), None),
    ('3.5 C <= 5 held-out: difference, CI low (pp)', -23, lambda: PCT(scc('C <= 5: all', 'diff_CI95_lo')), None),
    ('3.5 C <= 5 held-out: difference, CI high (pp)', -3, lambda: PCT(scc('C <= 5: all', 'diff_CI95_hi')), None),
    ('S4.4 within-study residual difference, short minus long', 0.04, lambda: R2(scc('within-study difference of mean residuals, C <= 5 minus C >= 6', 'diff')), None),
    ('3.5 C <= 5, laboratory and pH <= 7.5: observed (%)', 24, lambda: PCT(scc('C <= 5: laboratory-made membranes, feed pH 7.5 or below or not single', 'obs')), None),
    ('3.5 C <= 5, laboratory and pH <= 7.5: predicted (%)', 35, lambda: PCT(scc('C <= 5: laboratory-made membranes, feed pH 7.5 or below or not single', 'pred')), None),
    ('3.5 C <= 5, laboratory and pH <= 7.5: difference, CI low (pp)', -21, lambda: PCT(scc('C <= 5: laboratory-made membranes, feed pH 7.5 or below or not single', 'diff_CI95_lo')), None),
    ('3.5 C <= 5, laboratory and pH <= 7.5: difference, CI high (pp)', 4, lambda: PCT(scc('C <= 5: laboratory-made membranes, feed pH 7.5 or below or not single', 'diff_CI95_hi')), None),
    ('S4.4 C <= 5, laboratory and pH <= 7.5: mean residual', 0.00, lambda: abs(R2(scc('C <= 5: laboratory-made membranes, feed pH 7.5 or below or not single', 'mean_residual'))), None),
    ('S4.4 C <= 5, feed pH above 7.5: mean residual', -0.78, lambda: R2(scc('C <= 5: feed pH above 7.5', 'mean_residual')), None),
    ('3.5 C >= 6, feed pH above 7.5: mean residual', -0.76, lambda: R2(scc('C >= 6: feed pH above 7.5', 'mean_residual')), None),
    ('3.5 C >= 6, commercial: mean residual', -0.67, lambda: R2(scc('C >= 6: commercial membranes', 'mean_residual')), None),
    ('3.5 short-chain indicator', -0.22, lambda: R2(cell('short_chain_indicator.csv', {'item': 'indicator coefficient'}, 'value')), None),
    ('3.5 PFBA design MWCO with indicator', 170, lambda: r10(cell('short_chain_indicator.csv', {'item': 'design MWCO, 90%: PFBA'}, 'value')), None),
    ('3.5 PFBS design MWCO with indicator', 220, lambda: r10(cell('short_chain_indicator.csv', {'item': 'design MWCO, 90%: PFBS'}, 'value')), None),
    # Section 3.5, Section S4.4 and Table S14: feed matrix
    ('3.5 LOSO model B, ultrapure water: observed (%)', 64, lambda: PCT(lfm('B', 'Ultrapure water', 'obs')), None),
    ('3.5 LOSO model B, ultrapure water: predicted (%)', 67, lambda: PCT(lfm('B', 'Ultrapure water', 'pred')), None),
    ('3.5 LOSO model B, real water: records', 223, lambda: INT(lfm('B', 'Real water', 'records')), None),
    ('3.5 LOSO model B, real water: studies', 9, lambda: INT(lfm('B', 'Real water', 'studies')), None),
    ('3.5 LOSO model B, real water: observed (%)', 57, lambda: PCT(lfm('B', 'Real water', 'obs')), None),
    ('3.5 LOSO model B, real water: predicted (%)', 72, lambda: PCT(lfm('B', 'Real water', 'pred')), None),
    ('3.5 LOSO model B, real water: difference, CI low (pp)', -30, lambda: PCT(lfm('B', 'Real water', 'diff_CI95_lo')), None),
    ('3.5 LOSO model B, real water: difference, CI high (pp)', -1, lambda: PCT(lfm('B', 'Real water', 'diff_CI95_hi')), None),
    ('3.5 real-water studies with a negative mean residual', 9, lambda: INT(lfm('B', 'Real water: studies with a negative mean residual', 'records')), None),
    ('S4.4 LOSO model B, real water: mean residual', -0.62, lambda: R2(lfm('B', 'Real water', 'mean_residual')), None),
    ('3.5 LOSO model B, synthetic background: observed (%)', 62, lambda: PCT(lfm('B', 'Model water', 'obs')), None),
    ('3.5 LOSO model B, synthetic background: predicted (%)', 53, lambda: PCT(lfm('B', 'Model water', 'pred')), None),
    ('S4.4 real water without the study with the lowest mean residual: mean residual', -0.37, lambda: R2(lfm('B', 'Real water: without the study with the lowest mean residual', 'mean_residual')), None),
    ('S4.4 real water, laboratory and pH <= 7.5: mean residual', -0.36, lambda: R2(lfm('B', 'Real water: laboratory-made membranes, feed pH 7.5 or below or not single', 'mean_residual')), None),
    ('S4.4 LOSO model A, real water: observed (%)', 58, lambda: PCT(lfm('A', 'Real water', 'obs')), None),
    ('S4.4 LOSO model A, real water: predicted (%)', 69, lambda: PCT(lfm('A', 'Real water', 'pred')), None),
    ('3.5 real-water indicator', -0.53, lambda: R2(fmi('indicator coefficient')), None),
    ('3.5 real-water indicator: standard error', 0.12, lambda: R2(fmi('indicator coefficient', 'se')), None),
    ('S4.4 real-water indicator with commercial indicator', -0.53, lambda: R2(fmi('indicator coefficient with commercial indicator')), None),
    ('3.5 PFOA design MWCO in real water', 390, lambda: r10(fmi('design MWCO, 90%: PFOA')), None),
    ('3.5 PFOA design MWCO in the other feeds', 580, lambda: r10(fmi('design MWCO, 90%: PFOA', 'synthetic')), None),
    ('3.5 PFOA design MWCO in real water: CI low', 270, lambda: r10(fmi('design MWCO, 90%: PFOA', 'CI95_boot_lo')), None),
    ('3.5 PFOA design MWCO in real water: CI high', 750, lambda: r10(fmi('design MWCO, 90%: PFOA', 'CI95_boot_hi')), None),
    ('3.5 PFOA design MWCO in the other feeds: CI low', 440, lambda: r10(fmi('design MWCO, 90%: PFOA', 'synthetic_CI95_boot_lo')), None),
    ('3.5 PFOA design MWCO in the other feeds: CI high', 920, lambda: r10(fmi('design MWCO, 90%: PFOA', 'synthetic_CI95_boot_hi')), None),
    ('3.5 bootstrap resamples with a lower design MWCO in real water (%)', 92, lambda: PCT(fmi('indicator coefficient', 'boot_share_negative')), None),
    ('S4.4 real-water indicator: bootstrap CI low', -0.85, lambda: R2(fmi('indicator coefficient', 'CI95_boot_lo')), None),
    ('S4.4 real-water indicator: bootstrap CI high', 0.50, lambda: R2(fmi('indicator coefficient', 'CI95_boot_hi')), None),
    ('S4.4 PFOA design MWCO, real water over other feeds', 0.68, lambda: R2(fmi('design MWCO, 90%: PFOA', 'real_over_synthetic')), None),
    ('S4.4 PFOA design MWCO, real water over other feeds: CI low', 0.50, lambda: R2(fmi('design MWCO, 90%: PFOA', 'real_over_synthetic_CI95_boot_lo')), None),
    ('S4.4 PFOA design MWCO, real water over other feeds: CI high', 1.37, lambda: R2(fmi('design MWCO, 90%: PFOA', 'real_over_synthetic_CI95_boot_hi')), None),
    ('S4.4 PFBA design MWCO in real water: CI low', 90, lambda: r10(fmi('design MWCO, 90%: PFBA', 'CI95_boot_lo')), None),
    ('S4.4 PFBA design MWCO in real water: CI high', 300, lambda: r10(fmi('design MWCO, 90%: PFBA', 'CI95_boot_hi')), None),
    ('S4.4 PFOS design MWCO in real water: CI low', 290, lambda: r10(fmi('design MWCO, 90%: PFOS', 'CI95_boot_lo')), None),
    ('S4.4 PFOS design MWCO in real water: CI high', 850, lambda: r10(fmi('design MWCO, 90%: PFOS', 'CI95_boot_hi')), None),
    ('S4.4 PFBA design MWCO in real water', 140, lambda: r10(fmi('design MWCO, 90%: PFBA')), None),
    ('S4.4 PFOS design MWCO in real water', 450, lambda: r10(fmi('design MWCO, 90%: PFOS')), None),
    ('3.5 real water within the same membrane and PFAS', -0.55, lambda: R2(fmi('real water within the same membrane and PFAS')), None),
    ('3.5 real water within the same membrane and PFAS: standard error', 0.16, lambda: R2(fmi('real water within the same membrane and PFAS', 'se')), None),
    ('3.5 real water within the same membrane and PFAS: studies', 8, lambda: INT(fmi('real water within the same membrane and PFAS', 'studies')), None),
    ('3.5 real water without the study with the lowest mean residual: difference (pp)', -7, lambda: PCT(lfm('B', 'Real water: without the study with the lowest mean residual', 'diff')), None),
    ('3.5 real water without that study: difference, CI low (pp)', -16, lambda: PCT(lfm('B', 'Real water: without the study with the lowest mean residual', 'diff_CI95_lo')), None),
    ('3.5 real water without that study: difference, CI high (pp)', 0, lambda: PCT(lfm('B', 'Real water: without the study with the lowest mean residual', 'diff_CI95_hi')), None),
    # Sections 2.1 and 3.5: approximate values (nearly all digitized from figures)
    ('2.1 approximate values in model B (%)', 89, lambda: PCT(cell('model_B_value_types.csv', {'rejection_type': 'Approximate'}, 'share')), None),
    ('3.5 records left without approximate values', 137, lambda: INT(rob('B', 'Approximate values (nearly all digitized from figures) excluded', 'records')), None),
    ('3.5 size slope without approximate values', 1.49, lambda: R2(rob('B', 'Approximate values (nearly all digitized from figures) excluded', 'slope')), None),
    ('3.5 size slope without approximate values: standard error', 0.99, lambda: R2(rob('B', 'Approximate values (nearly all digitized from figures) excluded', 'slope_se')), None),
    ('3.5 PFOA design MWCO without approximate values (rounded to 100 Da)', 1300, lambda: int(round(rob('B', 'Approximate values (nearly all digitized from figures) excluded', 'PFOA median') / 100.0) * 100), None),
    # Section 3.4, Section S7 and Table S15: rejection and permeance
    ('3.4 NF and RO membranes with permeance', 180, lambda: INT(prs('NF and RO', 'membranes')), None),
    ('3.4 rejection on permeance, NF and RO: slope', -1.65, lambda: R2(prs('NF and RO')), None),
    ('3.4 rejection on permeance, NF and RO: CI low', -2.59, lambda: R2(prs('NF and RO', 'CI95_lo')), None),
    ('3.4 rejection on permeance, NF and RO: CI high', -0.71, lambda: R2(prs('NF and RO', 'CI95_hi')), None),
    ('3.4 rejection on permeance, commercial NF: slope', -2.59, lambda: R2(prs('NF, commercial')), None),
    ('3.4 rejection on permeance, commercial NF: CI low', -4.55, lambda: R2(prs('NF, commercial', 'CI95_lo')), None),
    ('3.4 rejection on permeance, commercial NF: CI high', -0.63, lambda: R2(prs('NF, commercial', 'CI95_hi')), None),
    ('3.4 rejection on permeance, laboratory-made NF: slope', 0.10, lambda: R2(prs('NF, laboratory-made')), None),
    ('3.4 rejection on permeance, laboratory-made NF: CI low', -0.94, lambda: R2(prs('NF, laboratory-made', 'CI95_lo')), None),
    ('3.4 rejection on permeance, laboratory-made NF: CI high', 1.15, lambda: R2(prs('NF, laboratory-made', 'CI95_hi')), None),
    ('3.4 rejection on permeance, model B: slope', 0.28, lambda: R2(prs('NF, model set B')), None),
    ('3.4 rejection on permeance, model B: CI low', -0.64, lambda: R2(prs('NF, model set B', 'CI95_lo')), None),
    ('3.4 rejection on permeance, model B: CI high', 1.20, lambda: R2(prs('NF, model set B', 'CI95_hi')), None),
    ('S7 rejection on permeance, NF: slope', -0.55, lambda: R2(prs('NF')), None),
    ('S7 rejection on permeance, NF outside model B: slope', -1.80, lambda: R2(prs('NF, not in model set B')), None),
    ('S7 rejection on permeance, NF and RO: within-study slope', -1.68, lambda: R2(prs('NF and RO', 'within_study_slope')), None),
    # Section 3.5 and Section S5: pore diameter threshold
    ('S5 C >= 8 at pore diameter >= 0.4 nm: reaching 90% (%)', 86, lambda: PCT(cell('pore_threshold_check.csv', {'item': 'C >= 8, pore diameter at or above 0.4 nm'}, 'share_reaching_90')), None),
    ('S5 C >= 8 at pore diameter >= 0.4 nm: records', 362, lambda: INT(cell('pore_threshold_check.csv', {'item': 'C >= 8, pore diameter at or above 0.4 nm'}, 'records')), None),
    ('3.5 C <= 5 at pore diameter < 0.4 nm: reaching 90% (%)', 29, lambda: PCT(cell('pore_threshold_check.csv', {'item': 'C <= 5, pore diameter below 0.4 nm'}, 'share_reaching_90')), None),
    ('3.5 C <= 5 at pore diameter < 0.4 nm: records', 28, lambda: INT(cell('pore_threshold_check.csv', {'item': 'C <= 5, pore diameter below 0.4 nm'}, 'records')), None),
    ('3.5 C >= 8 at pore diameter >= 0.8 nm: reaching 90% (%)', 80, lambda: PCT(cell('pore_threshold_check.csv', {'item': 'C >= 8, pore diameter at or above 0.8 nm'}, 'share_reaching_90')), None),
    ('S5 C <= 5 at pore diameter < 0.8 nm: reaching 90% (%)', 24, lambda: PCT(cell('pore_threshold_check.csv', {'item': 'C <= 5, pore diameter below 0.8 nm'}, 'share_reaching_90')), None),
    ('S5 PFOA membranes with pore diameter >= 0.4 nm', 57, lambda: INT(cell('pore_threshold_check.csv', {'item': 'PFOA membranes with pore diameter at or above 0.4 nm'}, 'membranes')), None),
    ('S5 of these, median PFOA rejection >= 90%', 38, lambda: INT(cell('pore_threshold_check.csv', {'item': 'PFOA membranes with pore diameter at or above 0.4 nm'}, 'records')), None),
    # Section 3.5 and Table S6
    ('3.5 model A without study N57: slope', 2.55, lambda: R2(cell('diag_modelA_N57.csv', {'analysis': 'A without study N57'}, 'slope')), None),
    ('S4.3 commercial indicator', -0.02, lambda: R2(add_t('Commercial-membrane indicator')), None),
    ('S4.3 commercial indicator, between-study', -0.73, lambda: R2(add_t('Commercial-membrane indicator without the mixed studies (between-study contrast)')), None),
    ('3.5 commercial x ratio interaction', -0.78, lambda: R2(add_t('Commercial x size ratio interaction')), None),
    ('3.5 PFOA, commercial membranes', 550, lambda: r10(add_d('Commercial x size ratio interaction', 'commercial membranes', 'PFOA median')), None),
    ('S4.3 nested model LR', 121.6, lambda: P1(add_t('Random intercepts for study and membrane within study versus study only (ML)')), None),
    ('S4.3 nested model slope', 2.69, lambda: R2(rob('B', 'Random intercepts for study and for membrane within study', 'slope')), None),
    ('Table S6 nested model PFOA', 540, lambda: r10(rob('B', 'Random intercepts for study and for membrane within study', 'PFOA median')), None),
    ('S3 nested model PFOA at P = 0.8', 230, lambda: r10(rob('B', 'Random intercepts for study and for membrane within study', 'PFOA q80')), None),
    ('S4.3 right-censored chain coefficient', 0.163, lambda: R3(add_t('Rejections at 99.5% treated as right-censored')), None),
    ('S4.3 right-censored PFOA', 550, lambda: r10(add_d('Rejections at 99.5% treated as right-censored', 'all', 'PFOA median')), None),
    ('S4.3 right-censored PI lower limit (%)', 42, lambda: INT(add_d('Rejections at 99.5% treated as right-censored', 'all', 'PI95 lower at median MWCO (%)')), None),
    ('Table S6 approximate values excluded: slope', 1.49, lambda: R2(rob('B', 'Approximate values (nearly all digitized from figures) excluded', 'slope')), None),
    ('Table S6 model A with censored at lower bounds: slope', 1.47, lambda: R2(rob('A', 'Censored rejections added at their lower bounds', 'slope')), None),
    ('Table S6 Bayesian PFOA', 530, lambda: r10(cell('bayes_bounds.csv', {'model': 'B'}, 'PFOA median')), None),
    # Section 3.5: held-out studies
    ('3.5 LOSO model B, MWCO <= design: observed (%)', 76, lambda: PCT(loso('B', 'MWCO at or below median-prediction MWCO', 'obs')), None),
    ('3.5 LOSO model B, MWCO <= design: predicted (%)', 77, lambda: PCT(loso('B', 'MWCO at or below median-prediction MWCO', 'pred')), None),
    ('3.5 LOSO model B Brier score', 0.183, lambda: R3(loso('B', 'all held-out records', 'brier')), None),
    ('3.5 LOSO model B calibration slope', 0.73, lambda: R2(loso('B', 'all held-out records', 'cal_slope')), None),
    ('Table S7 LOSO model B commercial: observed (%)', 76, lambda: PCT(loso('B', 'at or below 80% bound, commercial', 'obs')), None),
    ('Table S7 LOSO model C calibration slope', 0.94, lambda: R2(loso('C', 'all held-out records', 'cal_slope')), None),
    ('Table S9 LOSO four carbon atoms: observed (%)', 24, lambda: PCT(cell('loso_by_carbon.csv', {'model': 'B', 'carbon_number': 4.0}, 'obs')), None),
    # Section 3.5: machine learning
    ('3.5 TabPFN random-split R2', 0.91, lambda: R2(ml('TabPFN v3.5', 'Repeated random 80:20 (10 repeats)')), None),
    ('S5 Ridge random-split R2', 0.44, lambda: R2(ml('Ridge (linear)', 'Repeated random 80:20 (10 repeats)')), None),
    ('S5 random forest LOSO R2', 0.26, lambda: R2(ml('Random forest', 'Leave-one-study-out')), None),
    ('3.5 TabPFN LOSO R2', 0.28, lambda: R2(ml('TabPFN v3.5', 'Leave-one-study-out')), None),
    ('3.5 SVR LOSO R2', 0.15, lambda: R2(ml('SVR (RBF kernel)', 'Leave-one-study-out')), None),
    ('3.5 mixed model A LOSO R2 (same records)', 0.20, lambda: R2(cell('ml_vs_mixed.csv', {'Model': 'Mixed model A (fixed part)', 'Validation': 'Leave-one-study-out'}, 'R2 (logit, pooled)')), None),
    ('Table S10 random forest MWCO dependence', 1.94, lambda: R2(cell('agreement_summary.csv', {'ML_model': 'Random forest'}, 'median_ref_dependence')), None),
    ('Table S10 TabPFN MWCO dependence', 1.05, lambda: R2(cell('agreement_summary.csv', {'ML_model': 'TabPFN v3.5'}, 'median_ref_dependence')), None),
    # Sections 3.5, 3.6 and S4.3: polyelectrolyte layers
    ('S4.3 polyelectrolyte x ratio interaction', 5.53, lambda: R2(add_t('Polyelectrolyte x size ratio interaction')), None),
    ('S4.3 polyelectrolyte interaction without the largest study', 4.79, lambda: R2(add_t('Polyelectrolyte x size ratio interaction without study T62')), None),
    ('3.6 polyelectrolyte bootstrap CI low', 3.5, lambda: P1(add_t('Polyelectrolyte x size ratio interaction, cluster bootstrap (300 resamples)', 'lo')), None),
    ('3.6 polyelectrolyte bootstrap CI high', 11.9, lambda: P1(add_t('Polyelectrolyte x size ratio interaction, cluster bootstrap (300 resamples)', 'hi')), None),
    ('3.5 PFOA, polyelectrolyte layers', 380, lambda: r10(add_d('Polyelectrolyte x size ratio interaction', 'polyelectrolyte layers', 'PFOA median')), None),
    # Section S4.3: RO sensitivity (step 14)
    ('S4.3 RO included: model A slope', 2.19, lambda: R2(cell('ro_sensitivity/design_coefficients.csv', {'model': 'A', 'term': 'ratio'}, 'estimate')), None),
    ('S4.3 RO included: model A without nominal slope', 2.79, lambda: R2(cell('ro_sensitivity/design_coefficients.csv', {'model': 'A_excl_nominal', 'term': 'ratio'}, 'estimate')), None),
    ('S4.3 RO included: lowest ML LOSO R2', 0.10, lambda: ro_ml_r2(lambda x: x.min()), None),
    ('S4.3 RO included: highest ML LOSO R2', 0.32, lambda: ro_ml_r2(lambda x: x.max(), all_models=True), None),
]


def main():
    rows = []
    for label, rep, fn, _ in CHECKS:
        try:
            val = fn()
            if isinstance(val, float) and np.isnan(val): raise FileNotFoundError(label)
            status = 'OK' if np.isclose(val, rep) else 'DIFFERENT'
        except FileNotFoundError:
            val, status = np.nan, 'MISSING'
        except Exception as e:  # noqa: BLE001
            val, status = str(e)[:80], 'ERROR'
        rows.append(dict(check=label, reported=rep, computed=val, status=status))
    D = pd.DataFrame(rows); D.to_csv(RESULTS / 'check_reported_values.csv', index=False)
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 500)
    print(D.to_string(index=False))
    print(D.status.value_counts().to_string())
    sys.exit(1 if (D.status.isin(['DIFFERENT', 'ERROR'])).any() else 0)


if __name__ == '__main__':
    main()
