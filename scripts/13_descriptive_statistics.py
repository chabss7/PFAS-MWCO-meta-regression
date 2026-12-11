"""Step 13: descriptive statistics of the database reported in Sections 3.1, 3.2, 3.5 and 3.6.

  * Database: records, studies, publication years, origin of the records (Tomsovic et al. dataset or curated in this
    study), membrane classes and ceramic membranes.
  * Analysis set: charge classes, PFAS classes and compounds, short-chain share, membrane origin, feed pH reporting,
    MWCO basis and feed water type.
  * Model B: non-anionic compounds, feed pH below 3, separation-layer chemistry and the definition of the MWCO.
  * Optional (--tomsovic PATH or environment variable TOMSOVIC_SI): comparison of the 2,503 records taken from the
    Tomsovic et al. dataset with its supporting dataset (es6c02287_si_002.xlsx, sheet PFAS_literature_dataset_2b; CC BY
    4.0, from the supporting information of Tomsovic et al., Environ. Sci. Technol. 2026, 60, 13711-13723). Records are
    matched through the column tomsovic_si_row (row number in that sheet).

  * Fig. S3: share of observed records that reached 90% rejection by bin of MWCO / PFAS molar mass (bins differing by
    a factor of 1.41) for short-chain and long-chain PFAS, in model B and in model A without manufacturer-nominal MWCO
    values, with 95% CIs from 1,000 bootstrap resamples of studies (one random generator, seed 0, in the order of the
    output rows; bins with records from a single study are omitted).

Outputs: results/descriptive_statistics.csv (item, value) and results/obs_ratio_bins.csv (Fig. S3)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import *  # noqa: E402,F401,F403

SHORT = {'PFCA': 7, 'PFECA': 7, 'PFSA': 5}  # short chain: carboxylic acids up to C7, sulfonic acids up to C5 (Buck et al. 2011)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tomsovic', default=os.environ.get('TOMSOVIC_SI'))
    a = ap.parse_args()
    R = load_records(); S = pd.read_excel(DATA_FILE, sheet_name='Studies')
    O = []
    add = lambda item, value: O.append(dict(item=item, value=value))

    # ---------------- database ----------------
    add('Database records', len(R)); add('Database studies', R.study_id.nunique())
    add('Publication years (journal volume)', f'{S.year.min()} to {S.year.max()}')
    add('Studies published since 2020', int((S.year >= 2020).sum()))
    tom = R.data_origin.str.startswith('Tomsovic')
    add('Records from the Tomsovic et al. dataset', int(tom.sum()))
    add('Publications of the Tomsovic et al. dataset (studies with records from it)', R[tom].study_id.nunique())
    cur = R[~tom]
    st_tom = set(S[S.data_origin.str.startswith('Tomsovic')].study_id)
    add('Records curated in this study', len(cur)); add('Publications with curated records', cur.study_id.nunique())
    add('  of which also in the Tomsovic et al. dataset', len(set(cur.study_id) & st_tom))
    add('  of which not in that dataset', len(set(cur.study_id) - st_tom))
    mc = R.membrane_class.astype(str)
    add('NF records', int((mc == 'NF').sum())); add('Adsorptive MF records', int((mc == 'MF (adsorptive)').sum()))
    add('RO records', int((mc == 'RO').sum())); add('UF records', int((mc == 'UF').sum()))
    add('Other records (other adsorptive membranes, MF, membrane distillation)', int((~mc.isin(['NF', 'MF (adsorptive)', 'RO', 'UF'])).sum()))
    cer = R.material_group == 'Ceramic'
    add('Ceramic membrane records', int(cer.sum())); add('Ceramic membrane studies', R[cer].study_id.nunique())
    add('Ceramic membrane records by class', '; '.join(f'{k} {v}' for k, v in R[cer].membrane_class.value_counts().items()))

    # ---------------- analysis set ----------------
    d = analysis_set(R); n = len(d)
    add('Analysis set records', n); add('Analysis set studies', d.study_id.nunique())
    add('Analysis set: negatively charged records (%)', round(100 * (d.charge3 == 'Negative').mean(), 2))
    add('Analysis set: PFCA records', int((d.PFAS_class == 'PFCA').sum())); add('Analysis set: PFSA records', int((d.PFAS_class == 'PFSA').sum()))
    add('Analysis set: PFCA and PFSA share (%)', round(100 * d.PFAS_class.isin(['PFCA', 'PFSA']).mean(), 2))
    for p in ('PFOS', 'PFOA'):
        add(f'Analysis set: {p} records', int((d.PFAS == p).sum()))
    sh = d.apply(lambda r: r.PFAS_class in SHORT and pd.notna(r.carbon_number) and r.carbon_number <= SHORT[r.PFAS_class], axis=1)
    add('Analysis set: short-chain records', int(sh.sum())); add('Analysis set: short-chain share (%)', round(100 * sh.mean(), 2))
    add('Analysis set: commercial membrane records', int(d.membrane_origin.astype(str).str.startswith('Commercial').sum()))
    add('Analysis set: laboratory-made membrane records', int(d.membrane_origin.astype(str).str.startswith('Laboratory').sum()))
    add('Analysis set: feed pH reported as a single value (%)', round(100 * (d.pH_miss == 0).mean(), 2))
    hasm = d.size_basis == 'MWCO'
    add('Analysis set: records with MWCO as size descriptor', int(hasm.sum()))
    add('Analysis set: MWCO at most 1,000 Da', int((hasm & (d.mw <= 1000)).sum()))
    dm = d[hasm].MWCO_definition.astype(str)
    meas = dm.str.startswith('Measured')
    add('Analysis set: MWCO measured in the same study', int(meas.sum()))
    add('Analysis set: MWCO measured in the same study (% of MWCO records)', round(100 * meas.mean(), 2))
    for k, lab in [('Commercial reference value', 'reported for the same commercial membrane in other studies'),
                   ('Value cited from literature', 'cited from earlier work'), ('Manufacturer nominal value', 'manufacturer nominal'),
                   ('Reported in paper', 'without a verifiable definition'), ('Author estimate', 'author estimates from PFAS rejection')]:
        add(f'Analysis set: MWCO {lab}', int(dm.str.startswith(k).sum()))
    add('Analysis set: MWCO other bases (bounds, secondary compilations)', int((~meas & ~dm.str.startswith(('Commercial reference', 'Value cited',
        'Manufacturer nominal', 'Reported in paper', 'Author estimate'))).sum()))
    add('Analysis set: ultrapure or model water (%)', round(100 * d.feed_matrix_type.isin(['Ultrapure water', 'Model water']).mean(), 2))

    # ---------------- model B ----------------
    b = d[d.setB]
    # compounds without a permanently anionic head group at the test pH: perfluoroalkane sulfonamides (FASA) and the
    # amido ammonium (PFOAAmS) and betaine (PFOAB) compounds; OBS and the fluorotelomer sulfonates are anionic
    na = (b.PFAS_class == 'FASA') | b.PFAS.isin(['PFOAAmS', 'PFOAB'])
    add('Model B: records of non-anionic compounds', int(na.sum())); add('Model B: non-anionic compounds', '; '.join(sorted(b[na].PFAS.unique())))
    add('Model B: records with feed pH of 3 or below', int((b.feed_pH <= 3).sum()))
    mat = b.membrane_material.astype(str)
    # thin-film composite polyamide layers, including polypiperazine amide; aramid (PMIA) and hybrid layers not counted
    pa = mat.str.contains('polyamide|piperazine', case=False)
    add('Model B: polyamide separation layers (%)', round(100 * pa.mean(), 2))
    add('Model B: polyamide or aramid separation layers (%)', round(100 * (pa | mat.str.contains('PMIA|isophthalamide', case=False)).mean(), 2))
    defs = b.MWCO_definition.astype(str)
    add('Model B: MWCO by 90% rejection criterion', int(defs.str.contains('90%').sum()))
    add('Model B: MWCO by 90% rejection criterion (%)', round(100 * defs.str.contains('90%').mean(), 2))
    nd = defs == 'Measured: 90% rejection of PEG or neutral solutes'
    add('Model B: probe (polyethylene glycol or other neutral solute) not distinguished', int(nd.sum()))
    add('Model B: probe not distinguished (%)', round(100 * nd.mean(), 2))

    # ---------------- comparison with the Tomsovic et al. supporting dataset ----------------
    if a.tomsovic and Path(a.tomsovic).exists():
        T = pd.read_excel(a.tomsovic, sheet_name='PFAS_literature_dataset_2b')
        x = R[tom].reset_index(drop=True)
        t = T.iloc[(x.tomsovic_si_row.astype(int) - 2).values].reset_index(drop=True)
        rd, rt = num(x.rejection_pct), num(t.Rejection) * 100
        both = rd.notna() & rt.notna(); diff = (rd - rt).abs()
        cen = x.rejection_type.eq('Lower bound (censored)')
        zd, zt = num(x.zeta_mV), num(t.zp_mV)
        z_diff = zd.notna() & zt.notna() & ((zd - zt).abs() > 1); z_add = zd.notna() & zt.isna()
        pd_, pt = num(x.feed_pH), num(t.pH)
        ph_diff = pd_.notna() & pt.notna() & ((pd_ - pt).abs() > 0.01); ph_rm = pd_.isna() & pt.notna()
        cd, ct = num(x.feed_conc_ug_L), num(t['pfas_feed_conc_µg/L'])
        c_diff = cd.notna() & ct.notna() & ((cd - ct).abs() > 0.01 * ct.abs()); c_rm = cd.isna() & ct.notna()
        r05 = both & (diff > 0.5); r5 = both & (diff > 5)
        changed = r05 | cen | z_diff | z_add | ph_diff | ph_rm | c_diff | c_rm
        add('Tomsovic records changed (rejection > 0.5 pp, censoring, zeta, feed pH or concentration)', int(changed.sum()))
        add('Tomsovic records changed (%)', round(100 * changed.mean(), 2))
        add('Rejection differs by more than 0.5 percentage points: records', int(r05.sum())); add('  studies', x[r05].study_id.nunique())
        add('Rejection differs by more than 5 percentage points: records', int(r5.sum())); add('  studies ', x[r5].study_id.nunique())
        add('Recoded as censored lower bounds', int(cen.sum()))
        add('Zeta potential differs by more than 1 mV', int(z_diff.sum())); add('Zeta potential added', int(z_add.sum()))
        add('Feed pH differs (more than 0.01)', int(ph_diff.sum())); add('Feed pH removed', int(ph_rm.sum()))
        add('Feed concentration differs (more than 1%)', int(c_diff.sum())); add('Feed concentration removed', int(c_rm.sum()))
        add('MWCO added (not in the supporting dataset)', int(num(x.MWCO_Da).notna().sum()))
    else:
        print('Tomsovic et al. supporting dataset not given (--tomsovic PATH or TOMSOVIC_SI): comparison skipped')

    # ---------------- Fig. S3: observed share reaching 90% by MWCO / MW ----------------
    def chain(r):
        if r.PFAS_class in ('PFCA', 'PFECA', 'PFSA') and pd.notna(r.carbon_number):
            return 'short' if r.carbon_number <= SHORT[r.PFAS_class] else 'long'
        return 'other'
    d['grp'] = d.apply(chain, axis=1); d['ok'] = d.y >= np.log(9) - 1e-9; d['rr'] = d.mw / d.MW_g_mol
    edges = np.array([0.25, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.5])
    rng = np.random.default_rng(0); B = []
    for st in ('setB', 'setA_excl_nominal'):
        sset = d[d[st] & d.grp.isin(['short', 'long'])]
        for g in ('long', 'short'):
            xg = sset[sset.grp == g]
            for lo, hi in zip(edges[:-1], edges[1:]):
                bb = xg[(xg.rr >= lo) & (xg.rr < hi)]
                if len(bb) == 0:
                    continue
                ids = bb.study_id.unique(); per = {k: v.ok.values for k, v in bb.groupby('study_id')}; bs = []
                for _ in range(1000):
                    pk = rng.choice(ids, len(ids)); bs.append(np.concatenate([per[k] for k in pk]).mean())
                B.append(dict(set=st, grp=g, lo=lo, hi=hi, x=np.sqrt(lo * hi), share=bb.ok.mean(), cl=np.percentile(bs, 2.5),
                              ch=np.percentile(bs, 97.5), n=len(bb), studies=bb.study_id.nunique()))
    B = pd.DataFrame(B); B[B.studies >= 2].to_csv(out('obs_ratio_bins.csv'), index=False)  # bins from a single study omitted

    D = pd.DataFrame(O); D.to_csv(out('descriptive_statistics.csv'), index=False)
    pd.set_option('display.max_colwidth', 120); print(D.to_string(index=False))


if __name__ == '__main__':
    main()
