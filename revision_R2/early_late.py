"""
early_late.py -- R1/R2: is the force-rating relationship already present at the
start of exploration, or does it emerge only towards the decision?

Compares the first and the last 1 s of contact (the Figure 4 windows,
band_analysis_cd WINDOW_SEC; trials with < 2 s contact excluded) for
    1. the three Figure 3 variables (mean fingertip speed, max normal and max
       tangential force): Figure 3 texture-level pipeline per window, plus a
       paired first-vs-last test on per-subject Spearman rho;
    2. the first vs the last press of hardness trials (same tests);
    3. the Figure 4 vibration-band correlations.
Force and image bins carry their own (camera vs force-sensor) clocks but both
span the contact period, so each window is taken relative to that modality's
own first/last bin.

Writes vector PDFs and small stats CSVs to FIG_ROOT/early_late/.
"""
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import wilcoxon

import common as C
import band_analysis_cd as bac
from regression_utils import (zscore_per_subject, texture_level_mean_sem,
                              cv_r2_and_permutation_p, pearson_r)
from revision_utils import bh_adjust

ANALYSIS = 'early_late'
WINDOWS = ['first', 'last']
WIN_LABELS = {'first': 'First 1 s', 'last': 'Last 1 s'}
WIN_COLORS = {'first': '#56B4E9', 'last': 'k'}
FORCES = {'Max_Force_Fz': 'normal', 'Max_Force_2D_Tangential_Vector': 'tangential'}
VARS = {'Mean_Speed_Keypoint_8': 'Speed', 'Max_Force_Fz': 'Max $F_n$',  # Figure 3 rows
        'Max_Force_2D_Tangential_Vector': 'Max $F_t$'}
PRESS_PROMINENCE = 0.25  # fraction of the trial's normal-force range
PRESS_MIN_SEP_S = 0.3
ARS_DIR = os.environ.get('TEXTURE_FORCE_ARS', os.path.join(
    os.path.dirname(C.REPO), 'texture_force', 'fft_analysis_2', 'ars_output'))


# ── statistics helpers ───────────────────────────────────────────────────────

def p_label(p, name='p'):
    return f'{name}<0.001' if p < 0.001 else f'{name}={p:.3f}'


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank on two subject-indexed Series."""
    d = pd.concat([a, b], axis=1).dropna()
    return float(wilcoxon(d.iloc[:, 0], d.iloc[:, 1]).pvalue), len(d)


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
        lambda t: bac.spearman_stats(t[var], t[C.RATING])[0])


def compare_windows(tables, block, variables):
    """
    Texture-level stats per window and a paired first-vs-last Wilcoxon on the
    per-subject rho (BH across `variables`). Rating outliers are excluded.
    Returns (wide stats, texture-level points, per-subject rho).
    """
    stats, tex_rows, rho_rows = [], [], []
    for var in variables:
        row, rhos = {'Block': block, 'Variable': var}, {}
        for w in WINDOWS:
            df = C.drop_outlier_pairs(tables[w][tables[w]['Block Type'] == block])
            tex, st = texture_level(df, var)
            rhos[w] = subject_rhos(df, var)
            row.update({f'{k}_{w}': v for k, v in st.items()})
            row[f'median_rho_{w}'] = rhos[w].median()
            tex_rows.append(tex.reset_index().assign(Variable=var, Window=w))
            rho_rows.append(rhos[w].rename('rho').reset_index()
                            .assign(Block=block, Variable=var, Window=w))
        row['p_paired'], row['n_paired'] = paired_wilcoxon(rhos['first'], rhos['last'])
        stats.append(row)
    stats = pd.DataFrame(stats)
    stats['q_paired'] = bh_adjust(stats['p_paired'].values)
    return (stats, pd.concat(tex_rows).assign(Block=block),
            pd.concat(rho_rows, ignore_index=True))


# ── behaviour in the first / last second ─────────────────────────────────────

def load_bins():
    """Contact-period force and fingertip-speed bins of trials with >= 2 s contact."""
    force = C.load_force_bins(['Session', 'Trial', 'Texture', 'Block Type', C.RATING,
                               'Bin Start Times', C.FN, C.FT, 'Total_Time_Trial'])
    force = force[force['Total_Time_Trial'] >= bac.MIN_CONTACT_SEC]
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


def force_level(feats):
    """Window max force as a fraction of the trial max (force only: all participants)."""
    trial = C.load_force_trials().set_index(C.KEYS)[list(FORCES)]
    frac = {w: feats[w].set_index(C.KEYS)[list(FORCES)] / trial for w in WINDOWS}
    rows = []
    for block in C.BLOCKS:
        for var in FORCES:
            per = {w: frac[w].xs(block, level='Block Type')[var] for w in WINDOWS}
            subj = {w: per[w].groupby('Subject').median() for w in WINDOWS}
            p, n = paired_wilcoxon(subj['first'], subj['last'])
            rows.append({'Block': block, 'Variable': var,
                         'median_frac_first': per['first'].median(),
                         'median_frac_last': per['last'].median(),
                         'n_trials': per['first'].notna().sum(), 'n_subjects': n,
                         'p_paired_subject_medians': p})
    return pd.DataFrame(rows)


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


# ── vibrations ───────────────────────────────────────────────────────────────

def session_folders():
    return sorted(f for f in os.listdir(C.SESSION_DIR)
                  if re.match(r'^Subject\d+_Session\d+$', f)
                  and os.path.isdir(os.path.join(C.SESSION_DIR, f, 'Force')))


def first_window_bands(condition, last, retries=5, sessions=None):
    """
    Band RMS of the first 1 s, session by session. Contact detection does not
    depend on the window, so every session must give the trials of the 'last'
    table; sessions that do not (incomplete reads from the network share) are
    read again. `sessions` restricts the run to some session folders.
    """
    keys, parts = ['Subject', 'Texture'], []
    for sf in sessions or session_folders():
        reports = pd.read_csv(os.path.join(C.SESSION_DIR, sf, 'reports.csv'))
        if reports['block type'].iloc[0] != condition[0]:
            continue
        ref = last.loc[last['Subject'] == sf.split('_Session')[0], keys].values
        for _ in range(retries):
            try:
                df = bac.load_trials([sf], C.SESSION_DIR, condition, 'first')
            except (ValueError, TypeError):  # garbled read
                continue
            if np.array_equal(df[keys].values if len(df) else ref[:0], ref):
                break
        else:
            raise RuntimeError(f'{sf}: first-window trials do not match the last window')
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def band_trials(condition, window):
    """
    Per-trial band RMS (Figure 4 pipeline), rating outliers excluded. The 'last'
    tables in ARS_DIR reproduce the published Figure 4 exactly and are read
    as-is; the 'first' tables there used a 2-s window, so the first 1 s is
    recomputed with band_analysis_cd.load_trials (cached in CACHE_DIR).
    """
    df = pd.read_csv(os.path.join(ARS_DIR, f'trials_{condition}_last.csv'))
    if window == 'first':
        path = os.path.join(C.CACHE_DIR, f'band_trials_{condition}_first.csv')
        if not os.path.exists(path):
            first_window_bands(condition, df).to_csv(path, index=False)
        df = pd.read_csv(path)
    return C.drop_outlier_pairs(df.assign(**{'Block Type': condition[0]}))


def vibration_stats():
    """Figure 4 pooled test per window, plus paired first vs last; BH across bands."""
    stats, rhos = [], []
    for cond in bac.CONDITIONS:
        rho = {w: bac.per_subject_regressions(band_trials(cond, w))
               .pivot(index='Subject', columns='Band', values='rho')[bac.BAND_LABELS]
               for w in WINDOWS}
        st = pd.DataFrame({'Condition': cond, 'Band': bac.BAND_LABELS})
        for w in WINDOWS:
            st[f'median_rho_{w}'] = rho[w].median().values
            st[f'p_{w}'] = [bac._pooled_wilcoxon_p(rho[w][b]) for b in bac.BAND_LABELS]
            st[f'q_{w}'] = bh_adjust(st[f'p_{w}'].values)
            rhos.append(rho[w].melt(ignore_index=False, value_name='rho')
                        .reset_index().assign(Condition=cond, Window=w))
        st['p_paired'], st['n_subjects'] = zip(*[
            paired_wilcoxon(rho['first'][b], rho['last'][b]) for b in bac.BAND_LABELS])
        st['q_paired'] = bh_adjust(st['p_paired'].values)
        stats.append(st)
    return pd.concat(stats, ignore_index=True), pd.concat(rhos, ignore_index=True)


# ── figures ──────────────────────────────────────────────────────────────────

def _paired_dots(ax, x, piv, offset=0.18):
    """Per-subject first-vs-last values joined by lines, with median bars."""
    for _, r in piv.iterrows():
        ax.plot([x - offset, x + offset], [r['first'], r['last']], color='0.8', lw=0.4)
    for k, w in enumerate(WINDOWS):
        xi = x + (2 * k - 1) * offset
        ax.scatter(np.full(len(piv), xi), piv[w], s=6, color=WIN_COLORS[w],
                   linewidths=0, zorder=3)
        ax.plot([xi - 0.1, xi + 0.1], [piv[w].median()] * 2, color='#d62728', lw=1.5,
                zorder=4)


def _sig_bracket(ax, x0, x1, y, q):
    ax.plot([x0, x0, x1, x1], [y - 0.03, y, y, y - 0.03], color='k', lw=0.6)
    ax.text((x0 + x1) / 2, y, p_label(q, 'q'), ha='center', va='bottom', fontsize=6)


def _r_bars(ax, s, labels=WIN_LABELS):
    """Texture-level r, first vs last window, one bar pair per row of s; * p<0.05."""
    x = np.arange(len(s))
    for k, w in enumerate(WINDOWS):
        xs = x + (k - 0.5) * 0.36
        ax.bar(xs, s[f'r_{w}'], 0.34, color=WIN_COLORS[w], label=labels[w])
        for xi, r, p in zip(xs, s[f'r_{w}'], s[f'p_perm_{w}']):
            if p < 0.05:
                ax.text(xi, r + 0.03 * np.sign(r), '*', ha='center',
                        va='bottom' if r > 0 else 'top', fontsize=9)
    ax.axhline(0, color='0.5', lw=0.6)


def plot_behaviour(stats, rhos):
    fig, axs = plt.subplots(2, 3, figsize=(7, 4.2), sharey='row')
    x = np.arange(len(VARS))
    for c, block in enumerate(C.BLOCKS):
        s = stats[stats['Block'] == block].set_index('Variable').loc[list(VARS)]
        ax = axs[0, c]
        _r_bars(ax, s)
        ax.set_title(C.BLOCK_NAMES[block])
        ax = axs[1, c]
        for i, var in enumerate(VARS):
            sub = rhos[(rhos['Block'] == block) & (rhos['Variable'] == var)]
            _paired_dots(ax, i, sub.pivot(index='Subject', columns='Window', values='rho'))
            if s.loc[var, 'q_paired'] < 0.05:
                _sig_bracket(ax, i - 0.18, i + 0.18, 1.05, s.loc[var, 'q_paired'])
        ax.axhline(0, color='0.5', lw=0.6, ls='--')
        for a in axs[:, c]:
            a.set_xticks(x)
            a.set_xticklabels([])
        axs[1, c].set_xticklabels(VARS.values())
    axs[0, 0].set_ylim(-1.1, 1.1)
    axs[1, 0].set_ylim(-1.1, 1.2)
    axs[0, 0].set_ylabel('Texture-level r')
    axs[1, 0].set_ylabel('Per-subject Spearman $\\rho$')
    axs[0, 2].legend(frameon=False, fontsize=6, loc='lower right')
    fig.tight_layout()
    return C.savefig(fig, 'early_late_behaviour', ANALYSIS)


def plot_presses(stats, tex, presses, summary):
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.4))
    s = stats.set_index('Variable')
    for ax, var in zip(axs[:2], ['Max_Force_2D_Tangential_Vector', 'Max_Force_Fz']):
        for k, w in enumerate(WINDOWS):
            t = tex[(tex['Variable'] == var) & (tex['Window'] == w)]
            ax.errorbar(t['mean_y'], t['mean_x'], xerr=t['sem_y'], yerr=t['sem_x'],
                        fmt='o', ms=3, color=WIN_COLORS[w], ecolor=WIN_COLORS[w],
                        elinewidth=0.4, label=f'{w.capitalize()} press')
            b = np.polyfit(t['mean_y'], t['mean_x'], 1)
            xr = np.array([t['mean_y'].min(), t['mean_y'].max()])
            ax.plot(xr, np.polyval(b, xr), color=WIN_COLORS[w], lw=0.8)
            ax.text(0.02, 0.98 - 0.1 * k,
                    f"r={s.loc[var, f'r_{w}']:.2f}, $r^2$={s.loc[var, f'cv_r2_{w}']:.2f}, "
                    f"{p_label(s.loc[var, f'p_perm_{w}'])}", transform=ax.transAxes,
                    va='top', fontsize=6, color=WIN_COLORS[w])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.3 * (hi - lo))  # room for the annotation
        ax.set_xlabel('Normalized hardness rating')
        ax.set_ylabel(f'Normalized peak {FORCES[var]} force')
    axs[0].legend(frameon=False, fontsize=6, loc='lower right')
    ax = axs[2]
    for i, var in enumerate(FORCES):
        ratio = np.log2(presses[f'ratio_{var}'].dropna())
        parts = ax.violinplot(ratio, [i], widths=0.7, showextrema=False)
        parts['bodies'][0].set(facecolor='0.6', alpha=0.4, edgecolor='none')
        subj = ratio.groupby(presses['Subject']).median()
        ax.scatter(i + np.random.default_rng(0).uniform(-0.08, 0.08, len(subj)), subj,
                   s=8, color='k', linewidths=0, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [subj.median()] * 2, color='#d62728', lw=1.5)
        ax.text(i, ratio.max(), p_label(summary[f'{var}_p_subjects_vs1'].iloc[0]),
                ha='center', va='bottom', fontsize=6)
    ax.axhline(0, color='0.5', lw=0.6, ls='--')
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f.capitalize() for f in FORCES.values()])
    ax.set_ylabel('log$_2$ (last / first press peak)')
    fig.tight_layout()
    return C.savefig(fig, 'hardness_presses', ANALYSIS)


def plot_vibration(stats, rhos):
    fig, axs = plt.subplots(3, 1, figsize=(4.5, 6), sharex=True, sharey=True)
    for ax, cond in zip(axs, bac.CONDITIONS):
        s = stats[stats['Condition'] == cond].set_index('Band')
        for i, band in enumerate(bac.BAND_LABELS):
            for k, w in enumerate(WINDOWS):
                xi = i + (2 * k - 1) * 0.2
                vals = rhos[(rhos['Condition'] == cond) & (rhos['Band'] == band)
                            & (rhos['Window'] == w)]['rho'].dropna()
                parts = ax.violinplot(vals, [xi], widths=0.36, showextrema=False)
                parts['bodies'][0].set(facecolor=WIN_COLORS[w], alpha=0.3, edgecolor='none')
                ax.scatter(xi + np.random.default_rng(k).uniform(-0.05, 0.05, len(vals)),
                           vals, s=4, color=WIN_COLORS[w], linewidths=0, zorder=3)
                sig = s.loc[band, f'q_{w}'] < 0.05
                ax.plot([xi - 0.14, xi + 0.14], [vals.median()] * 2, lw=1.8, zorder=4,
                        color='#d62728' if sig else '0.4')
            if s.loc[band, 'q_paired'] < 0.05:
                _sig_bracket(ax, i - 0.2, i + 0.2, 1.02, s.loc[band, 'q_paired'])
        ax.axhline(0, color='0.55', lw=0.6, ls='--')
        ax.set_ylabel(f'{cond} Spearman $\\rho$')
        ax.set_ylim(-1.05, 1.2)
    axs[-1].set_xticks(range(len(bac.BAND_LABELS)))
    axs[-1].set_xticklabels(bac.BAND_LABELS, fontsize=7)
    axs[-1].set_xlabel('Frequency band')
    axs[0].legend(handles=[plt.Line2D([], [], color=WIN_COLORS[w], marker='o', lw=0, ms=3,
                                      label=WIN_LABELS[w]) for w in WINDOWS],
                  frameon=False, fontsize=6, ncol=2, loc='lower right')
    fig.tight_layout()
    return C.savefig(fig, 'early_late_vibration', ANALYSIS)


def plot_press_examples(force, n=6, seed=1):
    """Diagnostic: normal/tangential force of random hardness trials with detected presses."""
    h = force[force['Block Type'] == 'H']
    keys = (h[C.KEYS].drop_duplicates().groupby('Subject').sample(1, random_state=seed)
            .sample(n, random_state=seed))
    trials = h.groupby(C.KEYS)
    fig, axs = plt.subplots(2, 3, figsize=(7, 3.6))
    for ax, key in zip(axs.flat, keys.to_dict('records')):
        g = trials.get_group(tuple(key.values()))
        fn, ft, peaks, segs = trial_presses(g)
        t = np.sort(g['Bin Start Times'].values)
        t -= t[0]
        for w, s in (segs or {}).items():
            ax.axvspan(t[s][0], t[s][-1], color=WIN_COLORS[w], alpha=0.15, lw=0,
                       label=f'{w.capitalize()} press')
        ax.plot(t, fn, color='k', lw=0.6, label='Normal force')
        ax.plot(t, ft, color='0.6', lw=0.6, label='Tangential force')
        ax.plot(t[peaks], fn[peaks], 'v', color='#d62728', ms=3, label='Detected press')
        ax.set_title(f"{key['Subject']}, {C.TEXTURE_NAMES[key['Texture']]}: "
                     f'{len(peaks)} presses', fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel('Time from contact (s)')
    for ax in axs[:, 0]:
        ax.set_ylabel('Force (N)')
    fig.tight_layout()
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', ncol=5,
               frameon=False, fontsize=6, bbox_to_anchor=(0.5, 1.0))
    return C.savefig(fig, 'hardness_press_detection', ANALYSIS)


# ── main ─────────────────────────────────────────────────────────────────────

def save_csv(df, name):
    path = os.path.join(C.fig_dir(ANALYSIS), f'{name}.csv')
    df.to_csv(path, index=False)
    print(f'saved {path}')


def main():
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    force, image = load_bins()
    feats = {w: window_features(force, image, w) for w in WINDOWS}
    out = [compare_windows(feats, b, VARS) for b in C.BLOCKS]
    beh = pd.concat([o[0] for o in out], ignore_index=True)
    level = force_level(feats)
    save_csv(beh, 'early_late_behaviour_stats')
    save_csv(level, 'early_late_force_level')
    print(beh.round(3), level.round(3), sep='\n')
    plot_behaviour(beh, pd.concat([o[2] for o in out], ignore_index=True))

    presses = press_table(force)
    p_stats, p_tex, _ = compare_windows(press_windows(presses), 'H', FORCES)
    summary = press_summary(presses)
    save_csv(p_stats, 'hardness_presses_stats')
    save_csv(summary, 'hardness_presses_summary')
    print(p_stats.round(3), summary.T, sep='\n')
    plot_presses(p_stats, p_tex, presses, summary)
    plot_press_examples(force)

    v_stats, v_rhos = vibration_stats()
    save_csv(v_stats, 'early_late_vibration_stats')
    print(v_stats.round(3))
    plot_vibration(v_stats, v_rhos)


if __name__ == '__main__':
    main()
