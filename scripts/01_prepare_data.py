"""Step 1: load the database, build the analysis set and the model sets, and report their sizes.

Input : data/PFAS_membrane_rejection_DB.xlsx (sheet Records)
Output: results/set_sizes.csv            records and studies of the analysis set, the within-membrane set and the model sets
        results/analysis_set_derived.csv record identifiers, model-set membership and the derived model variables
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403


def main():
    R = load_records()
    d = analysis_set(R)
    W = R[R.in_within_membrane_set == 'Yes']
    rows = [('Database records', len(R), R.study_id.nunique()),
            ('Analysis set (in_analysis_set, NF and UF)', len(d), d.study_id.nunique()),
            ('Within-membrane set (in_within_membrane_set)', len(W), W.study_id.nunique())]
    for k in ['A', 'B', 'C', 'A_excl_nominal']:
        s = d[d['set' + k]]
        rows.append((f'Model set {k}', len(s), s.study_id.nunique()))
        rows.append((f'Model set {k}: MWCO range (Da)', f'{s.mw.min():g} to {s.mw.max():g}', np.nan))
        rows.append((f'Model set {k}: feed pH not a single value (pH_miss = 1)', int(s.pH_miss.sum()), s[s.pH_miss == 1].study_id.nunique()))
    s = d[d.setA & (d.MWCO_definition == NOMINAL)]
    rows.append(('Model set A: records with a manufacturer-nominal MWCO', len(s), s.study_id.nunique()))
    rows.append(('Analysis set NF / UF records', f"{(d.membrane_class == 'NF').sum()} / {(d.membrane_class == 'UF').sum()}", np.nan))
    rows.append(('Analysis set membranes / PFAS', f'{d.membrane_id.nunique()} / {d.PFAS.nunique()}', np.nan))
    rows.append(('Analysis set records with pore size only (no MWCO input)', int(d.mw.isna().sum()), d[d.mw.isna()].study_id.nunique()))
    T = pd.DataFrame(rows, columns=['Item', 'Records (or value)', 'Studies'])
    T.to_csv(out('set_sizes.csv'), index=False)
    cols = ['record_id', 'study_id', 'membrane_id', 'PFAS', 'setA', 'setB', 'setC', 'setA_excl_nominal', 'mw', 'mz', 'charge3',
            'y', 'ratio', 'logIS', 'PFSA', 'pos', 'neu', 'pH_c', 'pH_miss']
    d[cols].to_csv(out('analysis_set_derived.csv'), index=False)
    print(T.to_string(index=False))


if __name__ == '__main__':
    main()
