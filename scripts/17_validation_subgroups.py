"""Step 17: held-out predictions by feed concentration and checks of the overprediction for short-chain PFAS.

Uses the leave-one-study-out predictions of step 4 (results/loso_records.csv.gz).
  * Feed concentration: observed and predicted shares of held-out records reaching 90% rejection, and mean residual
    of logit rejection, by class of the feed concentration of the PFAS (models B and A).
  * PFAS with five or fewer carbon atoms (model B): observed and predicted shares and mean residuals overall, by
    feed pH, membrane origin and study; comparison of the mean residuals of short and longer chains within the
    studies that tested both; model B with an indicator for five or fewer carbon atoms (maximum likelihood) and the
    resulting design MWCO.
95% CIs of differences: percentile intervals from 2,000 bootstrap resamples of the held-out studies (seed 0).

Outputs: results/loso_by_concentration.csv, short_chain_checks.csv, short_chain_indicator.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403
from scipy.stats import ttest_1samp  # noqa: E402

rng = np.random.default_rng(0)


def boot(t, fn, nb=2000):
    st = t.study.unique()
    if len(st) < 3:
        return np.nan, np.nan
    grp = {k: v for k, v in t.groupby('study')}
    return tuple(np.percentile([fn(pd.concat([grp[k] for k in rng.choice(st, len(st))])) for _ in range(nb)], [2.5, 97.5]))


def row(label, t, **k):
    lo, hi = boot(t, lambda x: x.obs90.mean() - x.p90.mean())
    return dict(subset=label, records=len(t), studies=t.study.nunique(), obs=t.obs90.mean(), pred=t.p90.mean(), diff=t.obs90.mean() - t.p90.mean(),
                diff_CI95_lo=lo, diff_CI95_hi=hi, mean_residual=t.res.mean(), **k)


def main():
    d = analysis_set(); s, f = model_sets(d)['B']; s = s.reset_index(drop=True)
    L = pd.read_csv(out('loso_records.csv.gz')); x = d.set_index('record_id')
    L['fc'] = L.record_id.map(num(x.feed_conc_ug_L)); r = L.rej.clip(.5, 99.5) / 100; L['res'] = np.log(r / (1 - r)) - L.eta
    # ---- feed concentration ----
    rows = []
    cls = [('1 ug/L or less', lambda c: c <= 1), ('1 to 10 ug/L', lambda c: (c > 1) & (c <= 10)), ('10 to 100 ug/L', lambda c: (c > 10) & (c <= 100)),
           ('above 100 ug/L', lambda c: c > 100), ('not reported', lambda c: c.isna())]
    for mname in ('B', 'A'):
        g = L[L.model == mname]
        for lab, fn in cls:
            rows.append(dict(model=mname, **row(lab, g[fn(g.fc)])))
    pd.DataFrame(rows).rename(columns={'subset': 'feed_concentration'}).to_csv(out('loso_by_concentration.csv'), index=False)
    # ---- short-chain PFAS, model B ----
    g = L[L.model == 'B'].copy(); ph = g.pH.astype(float) if g.pH.dtype != object else num(g.pH)
    g['alk'] = ph > 7.5; g['com'] = g.origin == 'Commercial'
    sh = g[g.carbon_number <= 5]; lg = g[g.carbon_number >= 6]
    top2 = sh.study.value_counts().index[:2]
    rows = [row('C <= 5: all', sh), row('C >= 6: all', lg),
            row('C <= 5: feed pH above 7.5', sh[sh.alk]), row('C >= 6: feed pH above 7.5', lg[lg.alk]),
            row('C <= 5: commercial membranes', sh[sh.com]), row('C >= 6: commercial membranes', lg[lg.com]),
            row('C <= 5: laboratory-made membranes, feed pH 7.5 or below or not single', sh[~sh.alk & ~sh.com]),
            row('C <= 5: two studies with most records', sh[sh.study.isin(top2)], note=' and '.join(top2) + f'; share of C <= 5 records {sh.study.isin(top2).mean():.3f}'),
            row('C <= 5: without these two studies', sh[~sh.study.isin(top2)])]
    j = pd.concat([sh.groupby('study').res.mean().rename('short'), lg.groupby('study').res.mean().rename('long')], axis=1).dropna(); dlt = j.short - j.long
    rows.append(dict(subset='within-study difference of mean residuals, C <= 5 minus C >= 6', studies=len(j), diff=dlt.mean(), note=f't test p = {ttest_1samp(dlt, 0).pvalue:.3f}; negative in {(dlt < 0).sum()} studies'))
    pd.DataFrame(rows).to_csv(out('short_chain_checks.csv'), index=False)
    # ---- indicator for five or fewer carbon atoms ----
    s['short'] = (s.carbon_number <= 5).astype(float)
    m0 = smf.mixedlm(f, s, groups=s.study_id).fit(reml=False); m1 = smf.mixedlm(f + '+short', s, groups=s.study_id).fit(reml=False); fe = m1.fe_params; fe0 = fit(s, f).fe_params
    rows = [dict(item='indicator coefficient', value=fe.short, se=m1.bse.short, LR=2 * (m1.llf - m0.llf))]
    for p, mw, C, pf in PF:
        x0 = fe.Intercept + fe.PFSA * pf + fe.carbon_number * C + fe.short * (C <= 5); x1 = fe0.Intercept + fe0.PFSA * pf + fe0.carbon_number * C
        rows.append(dict(item='design MWCO, 90%: ' + p, value=mw / 10 ** ((np.log(9) - x0) / fe.ratio), main_model=mw / 10 ** ((np.log(9) - x1) / fe0.ratio)))
    pd.DataFrame(rows).to_csv(out('short_chain_indicator.csv'), index=False)
    pd.set_option('display.width', 250)
    for n in ('loso_by_concentration.csv', 'short_chain_checks.csv', 'short_chain_indicator.csv'): print(pd.read_csv(out(n)).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
