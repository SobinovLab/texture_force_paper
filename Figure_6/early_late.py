"""
early_late.py -- statistics of Figure 6 (and Supplementary Figures 3-4): is the
force-rating relationship already present at the start of exploration, or does
it emerge only towards the decision?

Compares the first and the last 1 s of contact (the Figure 4 window,
band_analysis.WINDOW_SEC; trials with < 2 s contact excluded) for
    1. the three Figure 3 variables (mean fingertip speed, max normal and max
       tangential force): Figure 3 texture-level pipeline per window, plus a
       paired first-vs-last test on per-subject Spearman rho;
    2. the first vs the last press of hardness trials (same tests);
    3. the Figure 4 vibration-band correlations.
Force and image bins carry their own (camera vs force-sensor) clocks but both
span the contact period, so each window is taken relative to that modality's
own first/last bin.

Writes the statistics CSVs to OUTPUT_DIR/Figure_6/ (plotted by
figure_early_late.py and Supplementary_Figure_3/4).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import common as C  # noqa: E402
from shared import band_analysis as ba  # noqa: E402
from shared.regression_utils import (zscore_per_subject, texture_level_mean_sem,  # noqa: E402
                                     cv_r2_and_permutation_p, pearson_r)
from shared.revision_utils import bh_adjust, paired_wilcoxon  # noqa: E402

FOLDER = 'Figure_6'
WINDOWS = ['first', 'last']
WIN_LABELS = {'first': 'First 1 s', 'last': 'Last 1 s'}
WIN_COLORS = {'first': '#56B4E9', 'last': 'k'}
FORCES = {'Max_Force_Fz': 'normal', 'Max_Force_2D_Tangential_Vector': 'tangential'}
VARS = {'Mean_Speed_Keypoint_8': 'Speed', 'Max_Force_Fz': 'Max $F_n$',  # Figure 3 rows
        'Max_Force_2D_Tangential_Vector': 'Max $F_t$'}
PRESS_PROMINENCE = 0.25  # fraction of the trial's normal-force range
PRESS_MIN_SEP_S = 0.3


# ── statistics helpers ───────────────────────────────────────────────────────

def texture_level(df, var):
    """Figure 3 pipeline (z-scored variable, 0-1 normalized rating) -> (texture table, stats)."""
    d = zscore_per_subject(df.assign(_y=df[C.RATING]), 'Subject', var,
                           out_col='_x').dropna(subset=['_x'])
    tex = texture_level_mean_sem(d, 'Texture', 'Subject', '_x').join(
        texture_level_mean_sem(d, 'Texture', 'Subject', '_y'),
        lsuffix='_x', rsuffix='_y').dropna(subset=['mean_x', 'mean_y'])
    cv_r2, p = cv_r2_and_permutation_p(tex['mean_y'].values, tex['mean_x'].values,
                                       n_perm=1000, seed=0)
    return tex, {'r': pearson_r(tex['mean_y'], tex['mean_x']), 'cv_r2': cv_r2,
                 'p_perm': p, 'n_textures': len(tex),
                 'n_subjects': d['Subject'].nunique(), 'n_trials': len(d)}


def subject_rhos(df, var):
    """Per-subject Spearman rho between texture-averaged variable and rating."""
    tex = df.groupby(['Subject', 'Texture'])[[var, C.RATING]].mean()
    return tex.groupby('Subject').apply(
        lambda t: ba.spearman_stats(t[var], t[C.RATING])[0])


def compare_windows(tables, block, variables):
    """
    Texture-level stats per window and a paired first-vs-last Wilcoxon on the
    per-subject rho (BH across `variables`). Rating outliers are excluded.
    Returns (wide stats, texture-level points).
    """
    stats, tex_rows = [], []
    for var in variables:
        row, rhos = {'Block': block, 'Variable': var}, {}
        for w in WINDOWS:
            df = C.drop_outlier_pairs(tables[w][tables[w]['Block Type'] == block])
            tex, st = texture_level(df, var)
            rhos[w] = subject_rhos(df, var)
            row.update({f'{k}_{w}': v for k, v in st.items()})
            row[f'median_rho_{w}'] = rhos[w].median()
            tex_rows.append(tex.reset_index().assign(Variable=var, Window=w))
        row['p_paired'], row['n_paired'] = paired_wilcoxon(rhos['first'], rhos['last'])
        stats.append(row)
    stats = pd.DataFrame(stats)
    stats['q_paired'] = bh_adjust(stats['p_paired'].values)
    return stats, pd.concat(tex_rows).assign(Block=block)


# ── behaviour in the first / last second ─────────────────────────────────────

def load_bins():
    """Contact-period force and fingertip-speed bins of trials with >= 2 s contact."""
    force = C.load_force_bins(['Session', 'Trial', 'Texture', 'Block Type', C.RATING,
                               'Bin Start Times', C.FN, C.FT, 'Total_Time_Trial'])
    force = force[force['Total_Time_Trial'] >= ba.MIN_CONTACT_SEC]
    image = C.load_image_bins(['Session', 'Trial', 'Texture', 'Block Type',
                               'Bin Start Times', C.SPEED])
    return force, image.merge(force[C.KEYS].drop_duplicates(), on=C.KEYS)


def window_features(force, image, which, k=0):
    """Per-trial Figure 3 variables computed within one (k-th) contact window."""
    def forces(g):
        w = C.contact_window(g, which, k=k)
        return pd.Series({'Max_Force_Fz': w[C.FN].max(),
                          'Max_Force_2D_Tangential_Vector': w[C.FT].max()})

    by = force.groupby(C.KEYS)
    out = by.apply(forces, include_groups=False)
    out[C.RATING] = by[C.RATING].first()
    out['Mean_Speed_Keypoint_8'] = image.groupby(C.KEYS).apply(
        lambda g: C.contact_window(g, which, k=k)[C.SPEED].mean(), include_groups=False)
    return out.reset_index()


# ── hardness presses ─────────────────────────────────────────────────────────

def trial_presses(g):
    """Normal/tangential force of one trial, press peaks, first/last press bins."""
    g = g.sort_values('Bin Start Times')
    fn, ft = (g[c].interpolate(limit_direction='both').values for c in (C.FN, C.FT))
    peaks, _ = find_peaks(fn, prominence=PRESS_PROMINENCE * np.ptp(fn),
                          distance=round(PRESS_MIN_SEP_S / C.BIN_S))
    segs = None
    if len(peaks) >= 2:  # presses are split at the force minimum between peaks
        cut = lambda a, b: a + int(np.argmin(fn[a:b]))  # noqa: E731
        segs = {'first': slice(0, cut(peaks[0], peaks[1])),
                'last': slice(cut(peaks[-2], peaks[-1]), len(fn))}
    return fn, ft, peaks, segs


def press_table(force):
    """One row per hardness trial: press count and first/last press peak forces."""
    rows = []
    for key, g in force[force['Block Type'] == 'H'].groupby(C.KEYS):
        fn, ft, peaks, segs = trial_presses(g)
        row = {**dict(zip(C.KEYS, key)), C.RATING: g[C.RATING].iloc[0],
               'n_presses': len(peaks)}
        for w, s in (segs or {}).items():
            row[f'Max_Force_Fz_{w}'] = fn[s].max()
            row[f'Max_Force_2D_Tangential_Vector_{w}'] = ft[s].max()
        rows.append(row)
    presses = pd.DataFrame(rows)
    for var in FORCES:
        presses[f'ratio_{var}'] = presses[f'{var}_last'] / presses[f'{var}_first']
    return presses


def press_summary(presses):
    """Press counts and last/first peak ratios (force only: all participants)."""
    n = presses['n_presses']
    out = {'n_trials': len(n), 'n_subjects': presses['Subject'].nunique(),
           'presses_median': n.median(), 'presses_q1': n.quantile(.25),
           'presses_q3': n.quantile(.75), 'frac_trials_2plus': (n >= 2).mean()}
    for var in FORCES:
        ratio = presses[f'ratio_{var}'].dropna()
        subj = ratio.groupby(presses['Subject']).median()
        out.update({f'{var}_ratio_median_trials': ratio.median(),
                    f'{var}_ratio_median_of_subjects': subj.median(),
                    f'{var}_n_subjects_ratio_gt1': int((subj > 1).sum()),
                    f'{var}_p_subjects_vs1': wilcoxon(np.log(subj)).pvalue,
                    f'{var}_p_trials_vs1': wilcoxon(np.log(ratio)).pvalue})
    return pd.DataFrame([out])


def press_windows(presses):
    """First/last press tables in the window_features layout (trials with >= 2 presses)."""
    two = presses[presses['n_presses'] >= 2]
    return {w: two[C.KEYS + [C.RATING]].assign(**{v: two[f'{v}_{w}'] for v in FORCES})
            for w in WINDOWS}


def press_analysis(force):
    """Hardness presses: (first vs last press stats, texture points, trial table, summary)."""
    presses = press_table(force)
    stats, tex = compare_windows(press_windows(presses), 'H', FORCES)
    return stats, tex, presses, press_summary(presses)


# ── vibrations ───────────────────────────────────────────────────────────────

def first_window_bands(condition, last, retries=5):
    """
    Band RMS of the first 1 s, session by session (cached per session in
    CACHE_DIR/first_bands, so the network pass is resumable). Contact detection
    does not depend on the window, so every session must give the trials of the
    'last' table; sessions that do not (incomplete reads from the network
    share) are read again.
    """
    keys, parts = ['Subject', 'Texture'], []
    cache = C.ensure_dir(os.path.join(C.CACHE_DIR, 'first_bands'))
    for sf in ba.session_folders(C.SESSION_DIR):
        part = os.path.join(cache, f'{condition}_{sf}.csv')
        if not os.path.exists(part):
            if ba.session_block(C.SESSION_DIR, sf) != condition[0]:
                continue
            ref = last.loc[last['Subject'] == sf.split('_Session')[0], keys].values
            for _ in range(retries):
                try:
                    df = ba.load_trials([sf], C.SESSION_DIR, condition, 'first')
                except (ValueError, TypeError):  # garbled read
                    continue
                if np.array_equal(df[keys].values if len(df) else ref[:0], ref):
                    break
            else:
                raise RuntimeError(f'{sf}: first-window trials do not match the last window')
            df.to_csv(part, index=False)
            print(f'cached {part}')
        parts.append(pd.read_csv(part))
    return pd.concat(parts, ignore_index=True)


def band_trials(condition, window):
    """
    Per-trial band RMS, rating outliers excluded. The last 1 s is the Figure 4
    table (Figure_4/Data_Generation_Figure_4.py); the first 1 s is computed with
    band_analysis.load_trials (cached in CACHE_DIR).
    """
    df = C.load_band_trials(condition)
    if window == 'first':
        path = os.path.join(C.CACHE_DIR, f'band_trials_{condition}_first.csv')
        if not os.path.exists(path):
            first_window_bands(condition, df).to_csv(path, index=False)
        df = pd.read_csv(path)
    return C.drop_outlier_pairs(df.assign(**{'Block Type': condition[0]}))


def vibration_stats():
    """Figure 4 pooled test per window, plus paired first vs last; BH across bands."""
    stats, rhos = [], []
    for cond in ba.CONDITIONS:
        rho = {w: ba.per_subject_regressions(band_trials(cond, w))
               .pivot(index='Subject', columns='Band', values='rho')[ba.BAND_LABELS]
               for w in WINDOWS}
        st = pd.DataFrame({'Condition': cond, 'Band': ba.BAND_LABELS})
        for w in WINDOWS:
            st[f'median_rho_{w}'] = rho[w].median().values
            st[f'p_{w}'] = [ba.pooled_wilcoxon_p(rho[w][b]) for b in ba.BAND_LABELS]
            st[f'q_{w}'] = bh_adjust(st[f'p_{w}'].values)
            rhos.append(rho[w].melt(ignore_index=False, value_name='rho')
                        .reset_index().assign(Condition=cond, Window=w))
        st['p_paired'], st['n_subjects'] = zip(*[
            paired_wilcoxon(rho['first'][b], rho['last'][b]) for b in ba.BAND_LABELS])
        st['q_paired'] = bh_adjust(st['p_paired'].values)
        stats.append(st)
    return pd.concat(stats, ignore_index=True), pd.concat(rhos, ignore_index=True)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    force, image = load_bins()
    feats = {w: window_features(force, image, w) for w in WINDOWS}
    beh = pd.concat([compare_windows(feats, b, VARS)[0] for b in C.BLOCKS],
                    ignore_index=True)
    C.save_csv(beh, 'early_late_behaviour_stats', FOLDER)
    print(beh.round(3))

    p_stats, _, _, summary = press_analysis(force)
    C.save_csv(p_stats, 'hardness_presses_stats', FOLDER)
    C.save_csv(summary, 'hardness_presses_summary', FOLDER)
    print(p_stats.round(3), summary.T, sep='\n')

    v_stats, v_rhos = vibration_stats()
    C.save_csv(v_stats, 'early_late_vibration_stats', FOLDER)
    C.save_csv(v_rhos, 'early_late_vibration_rhos', FOLDER)
    print(v_stats.round(3))


if __name__ == '__main__':
    main()
