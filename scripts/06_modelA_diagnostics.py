"""Step 6: diagnostics of model A (all NF records with an MWCO).

(1) Influence of study N57 and of manufacturer-nominal MWCO values. Model A is refitted (a) as is, (b) without study
    N57, (c) without the N57 records that carry a manufacturer-nominal MWCO (in model set A all N57 records do, so (c)
    equals (b); kept as a check), (d) without all manufacturer-nominal MWCO records, and model B is added for reference.
    For each fit: size slope with its Wald standard error and cluster-bootstrap 95% CI (500 resamples of studies,
    seed 7), and the median-prediction MWCO and 80% plug-in bound for 90% rejection of seven PFAS with bootstrap CIs.
(2) Size slope of model A in subsets defined by the MWCO definition and by one-sided MWCO values.

Usage: python scripts/06_modelA_diagnostics.py [--reps 500] [--jobs 1]
Outputs: results/diag_modelA_N57.csv, results/diag_modelA_subsets.csv
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403

MAIN = [x for x in PF if x[0] in MAIN7]
SEED = 7
_VAR = {}


def variants():
    d = analysis_set(); V = model_sets(d); s, f = V['A']
    nom = s.MWCO_definition == NOMINAL
    return {'A as is': s, 'A without study N57': s[s.study_id != 'N57'],
            'A without N57 records with a manufacturer-nominal MWCO': s[~((s.study_id == 'N57') & nom)],
            'A without all manufacturer-nominal MWCO records': s[~nom], 'B (reference)': V['B'][0]}, s, f


def _init():
    _VAR.update(variants()[0])


def one_rep(job):
    lab, pick = job
    t = _VAR[lab]
    bs = pd.concat([t[t.study_id == k].assign(study_id=f'{k}_{j}') for j, k in enumerate(pick)])
    mb = fit(bs, CORE); fb = mb.fe_params; sb = sds(mb)[2]
    return [fb.ratio] + [v for p, mw, C, pf in MAIN for v in (bound(fb, sb, mw, C, pf, .9, .5), bound(fb, sb, mw, C, pf, .9, .8))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reps', type=int, default=500)
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    VAR, s, f = variants(); _VAR.update(VAR)
    rng = np.random.default_rng(SEED)
    jobs = {lab: [(lab, rng.choice(t.study_id.unique(), t.study_id.nunique())) for _ in range(a.reps)] for lab, t in VAR.items()}
    pool = Pool(a.jobs, initializer=_init) if a.jobs > 1 else None
    rows = []
    for lab, t in VAR.items():
        m = fit(t, f); fe = m.fe_params; st = sds(m)[2]
        r = dict(analysis=lab, records=len(t), studies=t.study_id.nunique(), slope=fe.ratio, slope_se=m.bse.ratio, sd_u=sds(m)[0], sd_e=sds(m)[1])
        for p, mw, C, pf in MAIN:
            r[f'{p} median'] = bound(fe, st, mw, C, pf, .9, .5); r[f'{p} q80'] = bound(fe, st, mw, C, pf, .9, .8)
        B = np.array(pool.map(one_rep, jobs[lab], chunksize=10) if pool else [one_rep(j) for j in jobs[lab]])
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        r['slope_boot_lo'], r['slope_boot_hi'] = lo[0], hi[0]
        for j, (p, *_) in enumerate(MAIN):
            r[f'{p} median lo'], r[f'{p} median hi'] = lo[1 + 2 * j], hi[1 + 2 * j]
            r[f'{p} q80 lo'], r[f'{p} q80 hi'] = lo[2 + 2 * j], hi[2 + 2 * j]
        rows.append(r); print(lab, len(t), round(fe.ratio, 2), round(lo[0], 2), round(hi[0], 2), flush=True)
    if pool:
        pool.close()
    nom = s.MWCO_definition == NOMINAL
    print('N57 records in model set A:', int((s.study_id == 'N57').sum()), 'of which manufacturer-nominal MWCO:', int(((s.study_id == 'N57') & nom).sum()))
    T = pd.DataFrame(rows); T.to_csv(out('diag_modelA_N57.csv'), index=False)
    # (2) subsets by MWCO definition and one-sided MWCO values
    one = s['flags'].astype(str).str.contains('MWCO_lower_bound|MWCO_upper_bound')
    sub = []

    def add(lab, t):
        m = fit(t, f); su, se, st = sds(m)
        sub.append(dict(subset=lab, records=len(t), studies=t.study_id.nunique(), slope=m.fe_params.ratio, slope_se=m.bse.ratio, sd_u=su, sd_e=se,
                        PFOA_median=bound(m.fe_params, st, 414.07, 8, 0, .9, .5), PFOA_q80=bound(m.fe_params, st, 414.07, 8, 0, .9, .8)))
    add('A as is', s)
    add('A without one-sided MWCO values', s[~one])
    for dfn in s.MWCO_definition.dropna().unique():
        if (s.MWCO_definition == dfn).sum() > 50:
            add(f'A without MWCO definition: {dfn}', s[s.MWCO_definition != dfn])
    S = pd.DataFrame(sub); S.to_csv(out('diag_modelA_subsets.csv'), index=False)
    pd.set_option('display.width', 300)
    print(T[['analysis', 'records', 'studies', 'slope', 'slope_se', 'slope_boot_lo', 'slope_boot_hi', 'PFOA median', 'PFOA q80']].round(2).to_string(index=False))
    print(S.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
