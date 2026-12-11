"""Step 8: machine-learning benchmark of five models chosen a priori (Ridge, random forest, XGBoost, SVR, TabPFN v3.5).

Outer validation schemes
  rand  10 repeated random 80:20 splits (ShuffleSplit, seed 0)
  gkf   study-grouped 5-fold cross-validation (GroupKFold)
  loso  leave-one-study-out cross-validation (primary study-level metric)
Nested tuning inside each outer training set: the candidate configurations of ml_common.CFG are compared by inner
3-fold cross-validation (KFold, shuffled, seed 0, for the random outer splits; GroupKFold by study for the grouped outer
splits) and the configuration with the highest pooled inner R2 (logit scale) is refitted on the outer training set.
TabPFN is used with its default settings (not tuned). For TabPFN the 5, 10, 20 and 50% predictive quantiles are also
stored for the grouped schemes.

Same-records comparison (--same-records): on the records of model set A, the fixed part of mixed model A is compared
with the ML models (study-grouped 5-fold and leave-one-study-out); the ML models use the configuration chosen most often
in the nested leave-one-study-out tuning.

Per-fold predictions are cached in results/ml_cache/ so an interrupted run resumes where it stopped.

Usage examples
  python scripts/08_ml_benchmark.py --models ridge,rf,xgb,svr
  python scripts/08_ml_benchmark.py --models tabpfn --tabpfn-model /path/to/tabpfn-v3.5-regressor.safetensors
  python scripts/08_ml_benchmark.py --models tabpfn --skip-tabpfn-loso          # random and grouped 5-fold only
  python scripts/08_ml_benchmark.py --models tabpfn --max-loso-folds 20         # first 20 studies of LOSO only
  python scripts/08_ml_benchmark.py --same-records
  python scripts/08_ml_benchmark.py --summary-only
Runtime (2 CPU cores): classical models about 1.5 h in total including LOSO; TabPFN random and grouped 5-fold about
0.5 h, TabPFN LOSO about 1.7 h. TabPFN memory use grows across fits in one process; by default the TabPFN run is split
into worker processes that are restarted every 8 folds (--restart-every) to stay below 8 GB.

Outputs: results/ml_metrics.csv, ml_random_splits.csv, ml_config_choice.csv, ml_tabpfn_quantile_coverage.csv, ml_vs_mixed.csv
"""
import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import CORE, RESULTS, fit as mixed_fit, model_sets, out  # noqa: E402
import ml_common as mc  # noqa: E402
from ml_common import CFG, MODELS, NAMES, design, fit_predict, load, np, pd  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, ShuffleSplit  # noqa: E402

CACHE = RESULTS / 'ml_cache'
VAL = {'rand': 'Repeated random 80:20 (10 repeats)', 'gkf': 'Study-grouped 5-fold (GroupKFold)', 'loso': 'Leave-one-study-out'}
QS = [0.05, 0.1, 0.2, 0.5]


def splits(X, y, g):
    return {'rand': list(ShuffleSplit(10, test_size=0.2, random_state=0).split(X)), 'gkf': list(GroupKFold(5).split(X, y, g)),
            'loso': list(LeaveOneGroupOut().split(X, y, g))}


def tune(model, X, y, g, tr, scheme):
    """Nested tuning: index of the best candidate configuration and the inner R2 of all candidates."""
    cands = CFG[model]
    if len(cands) == 1:
        return 0, [np.nan]
    Xtr, ytr, gtr = X.iloc[tr], y[tr], g[tr]
    inner = list(KFold(3, shuffle=True, random_state=0).split(Xtr)) if scheme == 'rand' else list(GroupKFold(3).split(Xtr, ytr, gtr))
    sc = []
    for cfg in cands:
        pr = np.full(len(ytr), np.nan)
        for a, b in inner:
            pr[b] = fit_predict(model, cfg, Xtr.iloc[a], ytr[a], Xtr.iloc[b])[0]
        sc.append(r2_score(ytr, pr))
    return int(np.nanargmax(sc)), sc


def run_model(model, schemes, max_loso_folds=0, max_new_folds=0):
    """Run the outer validation for one model; returns 3 if stopped after max_new_folds new folds, else 0."""
    d, y, g = load(); X = design(d, model)
    C = CACHE / model; C.mkdir(parents=True, exist_ok=True)
    SPL = splits(X, y, g); newf = 0
    for sch in schemes:
        for k, (tr, te) in enumerate(SPL[sch]):
            if sch == 'loso' and max_loso_folds and k >= max_loso_folds:
                break
            f = C / f'{sch}_{k}.npz'
            if f.exists():
                continue
            t0 = time.time()
            ci, sc = tune(model, X, y, g, tr, sch)
            pr, q = fit_predict(model, CFG[model][ci], X.iloc[tr], y[tr], X.iloc[te], quantiles=QS if (model == 'tabpfn' and sch != 'rand') else None)
            np.savez(f, te=te, pred=pr, cfg=ci, inner=np.array(sc, dtype=float), q=q if q is not None else np.zeros((0, 0)), sec=time.time() - t0)
            if k % 10 == 0 or sch != 'loso':
                print(model, sch, k, 'config', ci, round(time.time() - t0), 's', flush=True)
            newf += 1
            if max_new_folds and newf >= max_new_folds:
                return 3
    return 0


def loso_config(model):
    """Configuration chosen most often in the nested leave-one-study-out tuning (smallest index on ties; 0 if not run)."""
    cf = [int(np.load(f)['cfg']) for f in glob.glob(str(CACHE / model / 'loso_*.npz'))]
    return int(pd.Series(cf).mode().iloc[0]) if cf else 0


def same_records(models):
    """Fixed part of mixed model A against the ML models on the model A records (study-held-out predictions)."""
    b = model_sets(load()[0])['A'][0].reset_index(drop=True)
    d, _, _ = load(); d = d.set_index('record_id').loc[b.record_id].reset_index()
    y = b.y.values; g = b.study_id.astype(str).values
    C = CACHE / 'same_records'; C.mkdir(parents=True, exist_ok=True)
    for model in ['mixed'] + models:
        if model != 'mixed':
            X = design(d, model); cfg = CFG[model][loso_config(model)]
        for sch in ['gkf', 'loso']:
            f = C / f'{model}_{sch}.npy'
            if f.exists():
                continue
            spl = GroupKFold(5).split(b, y, g) if sch == 'gkf' else LeaveOneGroupOut().split(b, y, g)
            pred = np.full(len(y), np.nan)
            for tr, te in spl:
                if model == 'mixed':
                    m = mixed_fit(b.iloc[tr], CORE); fe = m.fe_params; Xt = b.iloc[te].copy(); Xt['Intercept'] = 1.0
                    pred[te] = sum(fe[c] * Xt[c] for c in fe.index)    # fixed part only; an absent charge class falls to the reference
                else:
                    pred[te] = fit_predict(model, cfg, X.iloc[tr], y[tr], X.iloc[te])[0]
            np.save(f, pred); print('same records', model, sch, 'done', flush=True)
    rej = 100 / (1 + np.exp(-y)); rows = []
    for model in ['mixed'] + MODELS:
        for sch, lab in [('gkf', 'Study-grouped 5-fold'), ('loso', 'Leave-one-study-out')]:
            f = C / f'{model}_{sch}.npy'
            if not f.exists():
                continue
            p = np.load(f)
            rows.append({'Model': 'Mixed model A (fixed part)' if model == 'mixed' else NAMES[model], 'Validation': lab, 'Records': len(y),
                         'Studies': b.study_id.nunique(), 'R2 (logit, pooled)': r2_score(y, p), 'MAE (%-points)': mean_absolute_error(rej, 100 / (1 + np.exp(-p)))})
    pd.DataFrame(rows).to_csv(out('ml_vs_mixed.csv'), index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def summary():
    """Collect the cached folds into the metric tables."""
    d, y, g = load(); rej = d.rejection_pct.values
    NF = {'rand': 10, 'gkf': 5, 'loso': len(np.unique(g))}
    rows, rr, cc, qc = [], [], [], []
    bt = lambda p: 100 / (1 + np.exp(-p))
    for model in MODELS:
        for sch in ['rand', 'gkf', 'loso']:
            fs = sorted(glob.glob(str(CACHE / model / f'{sch}_*.npz')))
            if len(fs) < NF[sch]:
                rows.append(dict(model=NAMES[model], validation=VAL[sch], status=f'incomplete: {len(fs)} of {NF[sch]} folds'))
                continue
            J = [np.load(f) for f in fs]; cfgs = [int(j['cfg']) for j in J]
            for c in sorted(set(cfgs)):
                cc.append(dict(model=NAMES[model], validation=VAL[sch], config_index=c, config=str(CFG[model][c]), times_chosen=cfgs.count(c)))
            base = dict(model=NAMES[model], validation=VAL[sch], status='complete', folds=len(J),
                        tuning='none (pretrained, default settings)' if model == 'tabpfn' else f'nested, {len(CFG[model])} candidate configurations, inner 3-fold',
                        seconds_total=float(sum(float(j['sec']) for j in J)))
            if sch == 'rand':
                r2s = [r2_score(y[j['te']], j['pred']) for j in J]; maes = [mean_absolute_error(rej[j['te']], bt(j['pred'])) for j in J]
                for k, (a, b) in enumerate(zip(r2s, maes)):
                    rr.append(dict(model=NAMES[model], repeat=k, R2_logit=a, MAE_pct=b))
                base.update(R2_logit=np.mean(r2s), R2_sd=np.std(r2s, ddof=1), R2_min=min(r2s), R2_max=max(r2s), MAE_pct=np.mean(maes), MAE_sd=np.std(maes, ddof=1))
            else:
                pred = np.full(len(y), np.nan)
                for j in J:
                    pred[j['te']] = j['pred']
                res = y - pred; per = pd.DataFrame({'g': g, 'ae': np.abs(rej - bt(pred))}).groupby('g').ae.mean()
                base.update(R2_logit=r2_score(y, pred), MAE_pct=mean_absolute_error(rej, bt(pred)), RMSE_logit=float(np.sqrt(np.mean(res ** 2))),
                            median_study_MAE_pct=per.median())
                if model == 'tabpfn' and all(j['q'].size for j in J):
                    Q = np.full((len(y), 4), np.nan)
                    for j in J:
                        Q[j['te']] = j['q']
                    qc.append(dict(validation=VAL[sch], share_above_q05=np.mean(y >= Q[:, 0]), share_above_q10=np.mean(y >= Q[:, 1]),
                                   share_above_q20=np.mean(y >= Q[:, 2]), share_above_q50=np.mean(y >= Q[:, 3]), n_q20_ge_90=int((Q[:, 2] >= np.log(9)).sum()),
                                   share_reaching_90_if_q20_ge_90=float(np.mean(y[Q[:, 2] >= np.log(9)] >= np.log(9) - 1e-9))))
            rows.append(base)
    rows.append(dict(model='No model (median of all records)', validation='any', status='complete', R2_logit=0.0, MAE_pct=float(np.mean(np.abs(rej - np.median(rej))))))
    M = pd.DataFrame(rows); M.to_csv(out('ml_metrics.csv'), index=False)
    if rr:
        pd.DataFrame(rr).to_csv(out('ml_random_splits.csv'), index=False)
    pd.DataFrame(cc).to_csv(out('ml_config_choice.csv'), index=False)
    if qc:
        pd.DataFrame(qc).to_csv(out('ml_tabpfn_quantile_coverage.csv'), index=False)
    pd.set_option('display.width', 250)
    print(M[[c for c in ['model', 'validation', 'status', 'R2_logit', 'R2_sd', 'MAE_pct'] if c in M]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default='ridge,rf,xgb,svr,tabpfn')
    ap.add_argument('--schemes', default='rand,gkf,loso')
    ap.add_argument('--tabpfn-model', default=None, help='path of the TabPFN v3.5 checkpoint (or set TABPFN_MODEL_PATH)')
    ap.add_argument('--skip-tabpfn-loso', action='store_true', help='run TabPFN only for the random and grouped 5-fold splits')
    ap.add_argument('--max-loso-folds', type=int, default=0, help='limit LOSO to the first N held-out studies (0 = all)')
    ap.add_argument('--restart-every', type=int, default=8, help='TabPFN: restart the worker process every N new folds (0 = never)')
    ap.add_argument('--same-records', action='store_true', help='run the same-records comparison with mixed model A')
    ap.add_argument('--same-records-models', default='ridge,rf,xgb,svr')
    ap.add_argument('--summary-only', action='store_true')
    ap.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--max-new-folds', type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.tabpfn_model:
        os.environ['TABPFN_MODEL_PATH'] = a.tabpfn_model
        mc.TABPFN_PATH['path'] = a.tabpfn_model
    if a.worker:
        sys.exit(run_model(a.models, a.schemes.split(','), a.max_loso_folds, a.max_new_folds))
    if not a.summary_only and not a.same_records:
        for model in [m for m in a.models.split(',') if m]:
            schemes = [s for s in a.schemes.split(',') if not (model == 'tabpfn' and a.skip_tabpfn_loso and s == 'loso')]
            if model == 'tabpfn' and a.restart_every:
                cmd = [sys.executable, __file__, '--worker', '--models', model, '--schemes', ','.join(schemes),
                       '--max-loso-folds', str(a.max_loso_folds), '--max-new-folds', str(a.restart_every)]
                killed = 0
                while True:
                    rc = subprocess.call(cmd)
                    if rc == 0:
                        break
                    if rc == 3:
                        killed = 0
                    elif rc < 0 and killed < 3:      # terminated by a signal (for example the memory limit): resume from the cache
                        killed += 1
                    else:
                        raise SystemExit(f'TabPFN worker failed with exit code {rc}; rerun to resume from the cache')
                    print('restarting TabPFN worker', flush=True)
            else:
                run_model(model, schemes, a.max_loso_folds)
    if a.same_records:
        same_records([m for m in a.same_records_models.split(',') if m])
    summary()


if __name__ == '__main__':
    main()
