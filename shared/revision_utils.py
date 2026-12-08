"""
revision_utils.py -- small shared helpers: column-major CSV I/O (used by the
friction extraction), Benjamini-Hochberg correction, rank tests, reliability
statistics, bin-to-trial collapsing and the participant/block outlier exclusion.

`mwu_rbc()` reimplements the one test of the lab-internal `prehension` package
that the analyses use, so nothing outside the friction extraction needs it.
"""
import csv
import os

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# CSV helpers (column-major structures, as in the lab's prehension package)
# ---------------------------------------------------------------------------

def export_csv(filename, column_names, values):
    """Exports a column-major structure into a csv file."""
    with open(filename, 'w', newline='') as f:
        wrr = csv.writer(f)
        wrr.writerow(column_names)
        for itrial in range(len(values[0])):
            wrr.writerow([values[k][itrial] for k in range(len(column_names))])


def export_csv_vertical(filename, column_names, values):
    """Exports a row-major structure into a csv file."""
    with open(filename, 'w', newline='') as f:
        wrr = csv.writer(f)
        wrr.writerow(column_names)
        for vals in values:
            wrr.writerow(vals)


def import_csv_vertical(filename, cast=float):
    """Imports csv into a row-major structure (cast where possible, str otherwise)."""
    with open(filename, 'r') as f:
        rdr = csv.reader(f)
        line = next(rdr)
        column_names = [i.strip() for i in line]
        values = []
        for li in rdr:
            values.append([])
            for vdof in li:
                try:
                    v = cast(vdof)
                except ValueError:
                    v = vdof
                values[-1].append(v)
    return column_names, values


def export_dic_to_csv(filename, dic):
    export_csv(filename, list(dic.keys()), list(dic.values()))


def summary_to_dictionary(summary):
    """List of row dicts -> dict of columns."""
    summary_dic = {}
    for el in summary:
        for k, v in el.items():
            summary_dic.setdefault(k, []).append(v)
    return summary_dic


def get_iqr(x):
    return np.nanpercentile(x, [25, 75])


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def bh_adjust(pvals):
    """Benjamini-Hochberg step-up adjusted p-values (finite input)."""
    p = np.asarray(pvals, float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank on two subject-indexed Series -> (p, n pairs)."""
    d = pd.concat([a, b], axis=1).dropna()
    return float(stats.wilcoxon(d.iloc[:, 0], d.iloc[:, 1]).pvalue), len(d)


def mwu_rbc(a, b, alternative='two-sided'):
    """
    Mann-Whitney U with rank-biserial correlation r = 1 - 2U / (n_a n_b), as
    prehension.tools.stats.format_nonparam_mwu_rbc (lab-internal) reports it.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {'U': np.nan, 'p': np.nan, 'r': np.nan, 'n_a': a.size, 'n_b': b.size}
    u, p = stats.mannwhitneyu(a, b, alternative=alternative)
    return {'U': float(u), 'p': float(p), 'r': 1.0 - 2.0 * u / (a.size * b.size),
            'n_a': a.size, 'n_b': b.size, 'median_a': np.median(a), 'median_b': np.median(b)}


def icc_3_1(matrix):
    """
    ICC(3,1): two-way mixed effects, consistency, single measurement.

    Parameters
    ----------
    matrix : array (n_targets, k_raters)
        Rows are the rated objects (here: textures), columns are the repeated
        measurements (here: the 1st/2nd/3rd presentation of each texture).
        Rows containing any NaN are dropped.

    Returns
    -------
    dict with icc, n_targets, k_raters, ms_rows, ms_error.
        icc = (MS_rows - MS_error) / (MS_rows + (k - 1) * MS_error)
    """
    m = np.asarray(matrix, float)
    m = m[~np.isnan(m).any(axis=1)]
    n, k = m.shape
    if n < 2 or k < 2:
        return {'icc': np.nan, 'n_targets': n, 'k_raters': k,
                'ms_rows': np.nan, 'ms_error': np.nan}

    grand = m.mean()
    row_means = m.mean(axis=1)
    col_means = m.mean(axis=0)

    ss_rows = k * ((row_means - grand) ** 2).sum()
    ss_cols = n * ((col_means - grand) ** 2).sum()
    ss_total = ((m - grand) ** 2).sum()
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denom = ms_rows + (k - 1) * ms_error
    icc = (ms_rows - ms_error) / denom if denom != 0 else np.nan
    return {'icc': icc, 'n_targets': n, 'k_raters': k,
            'ms_rows': ms_rows, 'ms_error': ms_error}


def mean_pairwise_spearman(matrix):
    """Mean Spearman rho over all pairs of columns of `matrix` (targets x repeats)."""
    m = np.asarray(matrix, float)
    k = m.shape[1]
    rhos = []
    for i in range(k):
        for j in range(i + 1, k):
            ok = np.isfinite(m[:, i]) & np.isfinite(m[:, j])
            if ok.sum() < 3:
                continue
            if np.std(m[ok, i]) == 0 or np.std(m[ok, j]) == 0:
                continue
            rhos.append(stats.spearmanr(m[ok, i], m[ok, j]).statistic)
    return float(np.mean(rhos)) if rhos else np.nan


# ---------------------------------------------------------------------------
# Trial tables and outlier exclusion
# ---------------------------------------------------------------------------

def collapse_bins_to_trials(df, value_cols, session_col='Session'):
    """
    Collapse the bin-level master CSVs to one row per (Subject, Trial, Texture,
    Block Type), as Figure_3/Data_Generation_Figure_3.py does.

    Trial-level features are stored only on the first row of each
    (Session, Trial) group with NaN elsewhere, so the mean over the group
    recovers the single non-NaN value.
    """
    df = df.copy()
    df[session_col] = (df[session_col].astype(str)
                       .str.replace('_preprocessed$', '', regex=True))
    df['Subject'] = df[session_col].str.extract(r'(Subject\d+)')
    keys = ['Subject', 'Trial', 'Texture', 'Block Type']
    cols = keys + [c for c in value_cols if c in df.columns]
    missing = [c for c in value_cols if c not in df.columns]
    if missing:
        print(f'  collapse_bins_to_trials: columns absent from input: {missing}')
    return (df[cols]
            .groupby(keys, as_index=False)
            .mean(numeric_only=True))


def session_order_table(df, session_col='Session'):
    """
    Recover each participant's block order empirically from session numbering.

    Each session contains exactly one block, so sorting a subject's sessions by
    number gives the order in which that subject performed Hardness /
    Slipperiness / Roughness (block orders reported in Methods).
    """
    d = df.copy()
    d[session_col] = (d[session_col].astype(str)
                      .str.replace('_preprocessed$', '', regex=True))
    d['Subject'] = d[session_col].str.extract(r'(Subject\d+)')
    d['SessionNum'] = d[session_col].str.extract(r'Session(\d+)').astype(float)
    per = (d.dropna(subset=['Subject', 'SessionNum', 'Block Type'])
             .groupby(['Subject', 'SessionNum'])['Block Type']
             .agg(lambda s: s.iloc[0])
             .reset_index()
             .sort_values(['Subject', 'SessionNum']))
    rows = []
    for subj, sdf in per.groupby('Subject'):
        order = ''.join(sdf['Block Type'].tolist())
        rows.append({'Subject': subj, 'Block order': order,
                     'N blocks': len(sdf)})
    return rows


# Participant-block reliability outliers, detected by
# Supplementary_Figure_1/Data_Generation_Reliability.py (below the per-block
# Tukey lower fence AND below an ICC of 0.5). Excluded from all rating-based
# analyses; force-only analyses (Figure 2, Supplementary Figure 2) keep every
# participant.
OUTLIER_PAIRS = [('Subject7', 'H'), ('Subject6', 'S')]


def drop_outlier_pairs(df, pairs=None, subject_col='Subject',
                       block_col='Block Type'):
    """
    Drop rows whose (subject, block) is in `pairs`. `pairs=None` uses
    OUTLIER_PAIRS (the default exclusion); `pairs=[]` keeps every row.
    """
    pairs = OUTLIER_PAIRS if pairs is None else pairs
    if not pairs:
        return df
    skip = {(str(s), str(b)) for s, b in pairs}
    keep = np.array([(str(s), str(b)) not in skip
                     for s, b in zip(df[subject_col], df[block_col])])
    return df[keep]
