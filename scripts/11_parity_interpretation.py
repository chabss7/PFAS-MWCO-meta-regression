"""Step 11: parity data and model interpretation for the ML benchmark.

Parity: held-out predictions cached by step 8 (random 80:20 split, repeat 0; leave-one-study-out, all folds), back-transformed
to rejection (%).
Permutation importance: study-grouped 5-fold (the GroupKFold splits of step 8); each model uses the configuration chosen most
often in the nested leave-one-study-out tuning; every input is permuted within the held-out fold (10 repeats) and the loss of
R2 (logit scale) is recorded.
SHAP: random forest and XGBoost refitted on the full analysis set with the same configurations; TreeExplainer; SHAP values of
the missing-value indicators are added to their parent input.

Outputs: results/parity_predictions.csv, results/permutation_importance.csv, results/shap_values.csv.gz, results/shap_summary.csv
"""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import RESULTS  # noqa: E402
import ml_common as mc  # noqa: E402
from ml_common import F, NAMES, design, load, make, np, pd  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

d, y, g = load()
inv = lambda e: 100 / (1 + np.exp(-e))
# parity
rows = []
for m in mc.MODELS:
    if not (RESULTS / 'ml_cache' / m / 'rand_0.npz').exists():  # model not run in step 8 (TabPFN without its checkpoint)
        print(f'{m}: no cached predictions, skipped', flush=True)
        continue
    o = np.load(RESULTS / 'ml_cache' / m / 'rand_0.npz', allow_pickle=True)
    rows += [dict(model=NAMES[m], validation='Random 80:20 (repeat 0)', idx=int(i), obs=inv(y[i]), pred=inv(p)) for i, p in zip(o['te'], o['pred'])]
    for f in sorted((RESULTS / 'ml_cache' / m).glob('loso_*.npz')):
        o = np.load(f, allow_pickle=True)
        rows += [dict(model=NAMES[m], validation='Leave-one-study-out', idx=int(i), obs=inv(y[i]), pred=inv(p)) for i, p in zip(o['te'], o['pred'])]
P = pd.DataFrame(rows)
P['study_id'] = g[P.idx]
P['membrane_class'] = d.membrane_class.values[P.idx]
P.to_csv(RESULTS / 'parity_predictions.csv', index=False)
# configurations chosen most often in nested LOSO tuning
ch = pd.read_csv(RESULTS / 'ml_config_choice.csv')
ch = ch[ch.validation == 'Leave-one-study-out'].sort_values('times_chosen').groupby('model').tail(1).set_index('model')
CF = {m: ast.literal_eval(ch.loc[NAMES[m], 'config']) for m in ['ridge', 'rf', 'xgb', 'svr']}
# permutation importance, grouped 5-fold
rng = np.random.default_rng(0)
rows = []
for m in ['ridge', 'rf', 'xgb', 'svr']:
    X = design(d, m)
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, g)):
        est = make(m, CF[m], n_jobs=2).fit(X.iloc[tr], y[tr])
        base = r2_score(y[te], est.predict(X.iloc[te]))
        for c in F:
            for r in range(10):
                Xp = X.iloc[te].copy()
                Xp[c] = rng.permutation(Xp[c].values)
                if m == 'ridge' and c in ('mw', 'MW_g_mol'):
                    Xp['ratio'] = np.log10(Xp.MW_g_mol / Xp.mw)
                rows.append(dict(model=NAMES[m], fold=k, feature=c, repeat=r, dR2=base - r2_score(y[te], est.predict(Xp))))
    print(m, 'done', flush=True)
PI = pd.DataFrame(rows)
PI.to_csv(RESULTS / 'permutation_importance.csv', index=False)
# SHAP for tree models fitted on all records
import shap  # noqa: E402
S = []
for m in ['rf', 'xgb']:
    X = design(d, m)
    est = make(m, CF[m], n_jobs=2).fit(X, y)
    if m == 'rf':
        imp, rf = est.steps[0][1], est.steps[1][1]
        Xt = imp.transform(X)
        sv = shap.TreeExplainer(rf).shap_values(Xt)
        names = list(F) + [F[j] for j in imp.indicator_.features_]
        sv = pd.DataFrame(sv, columns=[f'{n}|{i}' for i, n in enumerate(names)])
        sv = sv.T.groupby([n for n in names]).sum().T[F]
    else:
        sv = pd.DataFrame(shap.TreeExplainer(est).shap_values(X), columns=F)
    sv['model'] = NAMES[m]
    sv['row'] = np.arange(len(sv))
    S.append(sv)
S = pd.concat(S)
S.to_csv(RESULTS / 'shap_values.csv.gz', index=False)
summ = []
for mn, s in S.groupby('model'):
    for c in F:
        x = d[c].values.astype(float)
        ok = ~np.isnan(x)
        rho = pd.Series(x[ok]).rank().corr(pd.Series(s[c].values[ok]).rank())
        summ.append(dict(model=mn, feature=c, mean_abs_shap=np.abs(s[c]).mean(), spearman_value_vs_shap=rho, n_reported=int(ok.sum())))
pd.DataFrame(summ).to_csv(RESULTS / 'shap_summary.csv', index=False)
print(pd.DataFrame(summ).round(3).to_string())
print(PI.groupby(['model', 'feature']).dR2.mean().unstack(0).round(3))
