"""
vibration_speed.py -- R1: do the Figure 4 vibration-rating relationships hold
when fingertip speed is held roughly constant, and does faster movement shift
the vibrations to higher frequencies?

Signal and trials as in Figure 4 (band_analysis_cd.load_trials): raw normal
force Fz minus the median of the first 0.33 s, contact from the first to the
last sample above 10 SD of that baseline, trials with >= 2 s of contact. The
contact period is cut into non-overlapping 0.5-s windows; per window we take
the band RMS (band_rms), the spectral centroid of Fz power in 5-400 Hz and
the median fingertip speed. Windows are split into three speed bins with
edges common to all blocks (terciles of the S and R windows, rounded).
    1. Figure 4 statistic per block x speed bin (and over all windows):
       per-subject Spearman rho between texture-mean band RMS and rating
       (>= 8 textures), Wilcoxon vs 0, BH across bands. Rating outliers excluded.
    2. Within subject x texture: Spearman rho of window speed with the
       centroid and with 5-25 Hz RMS; Wilcoxon vs 0 across pairs (all subjects).
Only subjects with video (not Subject12, Subject13) have a fingertip speed.

Time alignment (check_alignment). Raw 'Exact Times' are the clock of the
binned force table: its 'Bin Start Times' are raw time stamps, and 20-ms
medians of the raw trace match 'Bin Median Force Fz' best at zero lag. Image
bins carry the camera clock and run IMAGE_LAG_S ahead: force time = image
'Bin Start Times' + 0.25 s, the lag at which the fingertip velocity vector
best fits the tangential force vector (the per-trial sync offset, first force
bin - first image bin, has the same median but fits worse trial by trial).
Bin_Speed_Keypoint_8 (cm/s) is the mean speed over the 0.2 s before the row it
is stored in.

Writes vector PDFs and small stats CSVs to FIG_ROOT/vibration_speed/.
"""
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.stats import wilcoxon

import common as C
import band_analysis_cd as bac
import early_late as EL
from revision_utils import bh_adjust

ANALYSIS = 'vibration_speed'
WORK_DIR = os.path.join(C.CACHE_DIR, 'vib_speed')
WIN_S = 0.5
IMAGE_LAG_S = 0.25          # force time = image 'Bin Start Times' + IMAGE_LAG_S
SPEED_SPAN_S = 0.2          # Bin_Speed_Keypoint_8 summarises the preceding 0.2 s
CENTROID_HZ = (5, 400)
MIN_TEXTURES = 8            # per subject and speed bin, for the rating correlation
MIN_PAIR_WINDOWS = 10       # per subject x texture, for speed-frequency correlations
SPEED_BINS = ['slow', 'medium', 'fast']
GROUPS = ['all'] + SPEED_BINS
COLORS = {'all': '0.3', 'slow': '#9ecae1', 'medium': '#4292c6', 'fast': '#08306b'}
BAND_SHORT = [b.replace(' Hz', '') for b in bac.BAND_LABELS]


# ── raw force windows ───────────────────────────────────────────────────────

def read_force(path):
    """Raw time and Fz of one trial; read again once (after 10 s) if the read looks incomplete."""
    for attempt in range(2):
        time.sleep(10 * attempt)
        try:
            fd = pd.read_csv(path, usecols=['Exact Times', 'Fz']).astype(float)
        except (ValueError, pd.errors.ParserError) as e:
            problem = repr(e)[:80]
            continue
        t, fz = fd['Exact Times'].values, fd['Fz'].values
        if len(t) > 1000 and np.all(np.diff(t) >= 0) and np.isfinite(fz).all():
            return t, fz
        problem = f'{len(t)} rows, time monotonic {np.all(np.diff(t) >= 0)}'
    raise IOError(f'incomplete read ({problem}): {path}')


def contact(t, fz):
    """Figure 4 contact detection -> baseline-corrected Fz, sample rate, start, end."""
    fn = fz - np.median(fz[t < 0.33])
    above = np.abs(fn) > 10 * np.std(np.abs(fn[t < 0.33]))
    return fn, len(t) / (t[-1] - t[0]), bac._find_first(above), bac._find_last(above)


def centroid(sig, sr):
    """Power-weighted mean frequency in CENTROID_HZ (Welch PSD, as in band_rms)."""
    f, p = welch(sig - sig.mean(), fs=sr, scaling='density')
    m = (f >= CENTROID_HZ[0]) & (f < CENTROID_HZ[1])
    return float((f[m] * p[m]).sum() / p[m].sum())


def trial_windows(path):
    """
    0.5-s windows of one trial's contact period and the 5-25 Hz RMS of its
    last 1 s (the Figure 4 value); ([], None) if contact < 2 s.
    """
    t, fz = read_force(path)
    fn, sr, st, en = contact(t, fz)
    if st < 0 or en < 0 or (en - st) / sr < bac.MIN_CONTACT_SEC:
        return [], None
    n = int(WIN_S * sr)
    rows = [{'t0': t[a], 't1': t[a + n - 1], **bac.band_rms(fn[a:a + n], sr),
             'Centroid': centroid(fn[a:a + n], sr)} for a in range(st, en - n + 1, n)]
    return rows, bac.band_rms(fn[st:en][-int(bac.WINDOW_SEC * sr):], sr)[bac.BAND_LABELS[0]]


def read_session(sf):
    """Window rows of every trial of one session, and the trials' last-1-s values."""
    d = os.path.join(C.SESSION_DIR, sf)
    reports = pd.read_csv(os.path.join(d, 'reports.csv'))
    ratings = pd.read_csv(os.path.join(d, 'normalized_ratings.csv'))['normalized rating']
    rows, last = [], []
    for _, tr in reports.iterrows():
        k = int(tr['trial number'])
        path = os.path.join(d, 'Force', f'trial_{k}.csv')
        if not os.path.exists(path):
            continue
        wins, v = trial_windows(path)
        rows += [{'Subject': sf.split('_Session')[0], 'Session': sf, 'Trial': k,
                  'Texture': tr['texture used'], 'Block Type': tr['block type'],
                  C.RATING: ratings[k - 1], **w} for w in wins]
        last += [] if v is None else [v]
    return pd.DataFrame(rows), np.sort(last)


def published_last(sf):
    """Published Figure 4 last-1-s 5-25 Hz RMS of the session's trials (sorted)."""
    block = pd.read_csv(os.path.join(C.SESSION_DIR, sf, 'reports.csv'))['block type'].iloc[0]
    pub = pd.read_csv(os.path.join(EL.ARS_DIR, f'trials_{C.BLOCK_NAMES[block]}_last.csv'))
    return np.sort(pub.loc[pub['Subject'] == sf.split('_Session')[0], bac.BAND_LABELS[0]].values)


def session_windows(sf):
    """
    Window table of one session, cached in WORK_DIR so the raw pass is
    resumable. The session's trials must reproduce the published Figure 4
    values exactly, otherwise (incomplete server read) it is read once more.
    """
    cache = os.path.join(WORK_DIR, f'{sf}.parquet')
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    for attempt in range(2):
        try:
            df, last = read_session(sf)
        except IOError:
            if attempt:
                raise
            continue
        ref = published_last(sf)
        ok = len(last) == len(ref) and np.allclose(last, ref, rtol=1e-6)
        if ok:
            break
    df['validated'] = ok
    df.to_parquet(cache + '.tmp')
    os.replace(cache + '.tmp', cache)
    print(f'{sf}: {df["Trial"].nunique()} trials, {len(df)} windows, validated {ok}', flush=True)
    return df


def window_table():
    """All 0.5-s contact windows (2 worker processes)."""
    os.makedirs(WORK_DIR, exist_ok=True)
    with mp.Pool(2) as pool:
        win = pd.concat(pool.map(session_windows, EL.session_folders(), chunksize=1),
                        ignore_index=True)
    bad = win.loc[~win['validated'], 'Session'].unique()
    print(f'sessions not reproducing the published Figure 4 values: {list(bad)}')
    return win


def add_speed(win):
    """Median fingertip speed (cm/s) of the speed samples falling in each window."""
    img = C.load_image_bins(['Session', 'Trial', 'Bin Start Times', C.SPEED]).dropna()
    img['t'] = img['Bin Start Times'] - SPEED_SPAN_S / 2 + IMAGE_LAG_S
    speed = {k: g.sort_values('t')[['t', C.SPEED]].values
             for k, g in img.groupby(['Session', 'Trial'])}
    out = np.full(len(win), np.nan)
    for key, idx in win.groupby(['Session', 'Trial']).indices.items():
        if key not in speed:
            continue
        ts, v = speed[key].T
        lo, hi = (np.searchsorted(ts, win[c].values[idx]) for c in ('t0', 't1'))
        out[idx] = [np.median(v[a:b]) if b > a else np.nan for a, b in zip(lo, hi)]
    return win.assign(Speed=out).dropna(subset=['Speed'])


def speed_edges(win):
    """Speed-bin edges common to all blocks: terciles of S and R windows, rounded (cm/s)."""
    return np.round(win.loc[win['Block Type'] != 'H', 'Speed'].quantile([1 / 3, 2 / 3])).values


# ── statistics ──────────────────────────────────────────────────────────────

def groups(win):
    """(block, speed group, windows) with 'all' = every window of the block."""
    for block in C.BLOCKS:
        b = win[win['Block Type'] == block]
        yield block, 'all', b
        for sb in SPEED_BINS:
            yield block, sb, b[b['Speed bin'] == sb]


def window_counts(win):
    """Windows, trials, subjects and median speed per block x speed group."""
    rows = [{'Block': b, 'Speed': g, 'n_windows': len(d), 'n_trials': len(d.groupby(['Session', 'Trial'])),
             'n_subjects': d['Subject'].nunique(), 'median_speed': d['Speed'].median()}
            for b, g, d in groups(win)]
    return pd.DataFrame(rows)


def rating_rhos(win):
    """Figure 4 per-subject Spearman rho (texture means), subjects with >= 8 textures."""
    out = []
    for block, sb, d in groups(C.drop_outlier_pairs(win)):
        n_tex = d.groupby('Subject')['Texture'].nunique()
        d = d[d['Subject'].isin(n_tex[n_tex >= MIN_TEXTURES].index)]
        if len(d):
            out.append(bac.per_subject_regressions(d).assign(Block=block, Speed=sb))
    return pd.concat(out, ignore_index=True)


def bh_finite(p):
    """BH across the finite p-values only (NaN where a test was not possible)."""
    p, q = np.asarray(p, float), np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q[ok] = bh_adjust(p[ok])
    return q


def pooled_stats(rhos):
    """Wilcoxon of per-subject rho against 0, BH across bands within block x speed group."""
    rows = []
    for (block, sb), d in rhos.groupby(['Block', 'Speed'], sort=False):
        st = pd.DataFrame({'Block': block, 'Speed': sb, 'Band': bac.BAND_LABELS})
        vals = [d.loc[d['Band'] == b, 'rho'].dropna() for b in bac.BAND_LABELS]
        st['n_subjects'] = [len(v) for v in vals]
        st['median_rho'] = [v.median() for v in vals]
        st['q1'], st['q3'] = zip(*[v.quantile([.25, .75]) for v in vals])
        st['p'] = [bac._pooled_wilcoxon_p(v) for v in vals]
        st['q'] = bh_finite(st['p'])
        rows.append(st)
    return pd.concat(rows, ignore_index=True)


def speed_frequency(win):
    """Within subject x texture: Spearman rho of window speed with centroid and 5-25 Hz RMS."""
    rows = []
    for (s, block, tex), d in win.groupby(['Subject', 'Block Type', 'Texture']):
        if len(d) >= MIN_PAIR_WINDOWS:
            rows.append({'Subject': s, 'Block': block, 'Texture': tex, 'n_windows': len(d),
                         'rho_centroid': bac.spearman_stats(d['Speed'], d['Centroid'])[0],
                         'rho_5_25': bac.spearman_stats(d['Speed'], d[bac.BAND_LABELS[0]])[0]})
    return pd.DataFrame(rows)


def speed_frequency_stats(pairs):
    """Median rho and Wilcoxon vs 0 across pairs, and across per-subject medians."""
    rows = []
    for block, d in pairs.groupby('Block', sort=False):
        for var in ('rho_centroid', 'rho_5_25'):
            subj = d.groupby('Subject')[var].median()
            rows.append({'Block': block, 'Variable': var, 'n_pairs': d[var].notna().sum(),
                         'median_rho': d[var].median(), 'q1': d[var].quantile(.25),
                         'q3': d[var].quantile(.75), 'p_pairs': wilcoxon(d[var].dropna()).pvalue,
                         'n_subjects': len(subj), 'median_subject_rho': subj.median(),
                         'p_subjects': wilcoxon(subj.dropna()).pvalue})
    return pd.DataFrame(rows)


# ── time alignment ──────────────────────────────────────────────────────────

def bin_medians(t, x, starts, width=C.BIN_S):
    idx = np.searchsorted(t, np.r_[starts, starts[-1] + width])
    return np.array([np.median(x[a:b]) if b > a else np.nan for a, b in zip(idx[:-1], idx[1:])])


def raw_force_lag(force, n=6, lags=np.arange(-12, 13) * 0.005):
    """Lag of raw Exact Times vs binned-force 'Bin Start Times' for n trials (best Pearson r)."""
    keys = force[['Subject', 'Session', 'Trial']].drop_duplicates().groupby('Subject').head(1)
    rows = []
    for sess, trial in keys.sample(n, random_state=0)[['Session', 'Trial']].values:
        b = force[(force['Session'] == sess) & (force['Trial'] == trial)]
        t, fz = read_force(os.path.join(C.SESSION_DIR, sess, 'Force', f'trial_{trial}.csv'))
        fn = -contact(t, fz)[0].clip(None, 0)   # raw Fz falls with pressing; binned Fz >= 0
        r = [pd.Series(bin_medians(t, fn, b['Bin Start Times'].values + L)).corr(
            pd.Series(b[C.FN].values)) for L in lags]
        rows.append({'Session': sess, 'Trial': trial, 'best_lag_s': lags[int(np.nanargmax(r))],
                     'r_best': np.nanmax(r)})
    return pd.DataFrame(rows)


def image_lag(force, lags=np.arange(0, 0.501, 0.01)):
    """
    Per trial, the shift of the image clock (s) at which the fingertip velocity
    vector best fits (mean R^2 of Fx and Fy) the tangential force vector, and the
    sync-based offset between the first force and first image bin.
    """
    xy_cols = ['Bin Median X coord keypoint_8', 'Bin Median Y coord keypoint_8']
    img = C.load_image_bins(['Session', 'Trial', 'Bin Start Times'] + xy_cols)
    fb = dict(tuple(force.groupby(['Session', 'Trial'])))
    rows = []
    for key, g in img.sort_values('Bin Start Times').groupby(['Session', 'Trial']):
        xy = g[xy_cols].interpolate(limit_direction='both').values
        if key not in fb or len(g) < 100 or np.isnan(xy).any():
            continue
        h = fb[key]
        ti, tf = g['Bin Start Times'].values, h['Bin Start Times'].values
        vel = np.gradient(xy, ti, axis=0)
        F = h[[C.FX, C.FY]].values
        r2 = []
        for L in lags:
            V = np.column_stack([np.interp(tf, ti + L, v, left=np.nan, right=np.nan) for v in vel.T])
            ok = np.isfinite(V).all(1) & np.isfinite(F).all(1)
            X = np.column_stack([V[ok], np.ones(ok.sum())])
            res = np.linalg.lstsq(X, F[ok], rcond=None)[1]
            r2.append(1 - np.mean(res / (F[ok].var(0) * ok.sum())))
        rows.append({'Session': key[0], 'Trial': key[1], 'Block': h['Block Type'].iloc[0],
                     'lag_s': lags[int(np.nanargmax(r2))], 'r2': np.nanmax(r2),
                     'sync_offset_s': tf[0] - ti[0]})
    return pd.DataFrame(rows)


def check_alignment():
    """Raw-vs-binned force lag and image-vs-force lag; per-subject summary CSV."""
    force = C.load_force_bins(['Session', 'Trial', 'Block Type', 'Bin Start Times', C.FN, C.FX, C.FY])
    force = force.sort_values(['Session', 'Trial', 'Bin Start Times'])
    print('raw vs binned force:\n', raw_force_lag(force).round(4).to_string(index=False))
    lag = image_lag(force)
    good = lag[lag['r2'] > 0.3].assign(Subject=lambda d: d['Session'].str.extract(r'(Subject\d+)', expand=False))
    summ = good.groupby('Subject').agg(n_trials=('lag_s', 'size'), median_lag_s=('lag_s', 'median'),
                                       median_sync_offset_s=('sync_offset_s', 'median'))
    for name, ref in (('fixed', IMAGE_LAG_S), ('sync', good['sync_offset_s'])):
        err = (good['lag_s'] - ref).abs()
        print(f'image lag vs {name} offset: |error| <= 50 ms in {(err <= .05).mean():.0%}, '
              f'<= 100 ms in {(err <= .1).mean():.0%} of {len(good)} trials (R^2 > 0.3)')
    print(f"pooled median lag {good['lag_s'].median():.2f} s, IQR "
          f"{good['lag_s'].quantile(.25):.2f}-{good['lag_s'].quantile(.75):.2f} s")
    save_csv(summ.reset_index(), 'alignment_check')


# ── figures ─────────────────────────────────────────────────────────────────

def group_label(g, edges):
    return {'all': 'All speeds', 'slow': f'< {edges[0]:.0f} cm/s',
            'medium': f'{edges[0]:.0f}-{edges[1]:.0f} cm/s', 'fast': f'> {edges[1]:.0f} cm/s'}[g]


def plot_by_speed(stats, rhos, edges):
    fig, axs = plt.subplots(3, 1, figsize=(5, 5.6), sharex=True, sharey=True)
    dx = np.linspace(-0.3, 0.3, len(GROUPS))
    rng = np.random.default_rng(0)
    for ax, block in zip(axs, C.BLOCKS):
        st = stats[stats['Block'] == block].set_index(['Speed', 'Band'])
        for i, band in enumerate(bac.BAND_LABELS):
            for x, g in zip(i + dx, GROUPS):
                v = rhos.loc[(rhos['Block'] == block) & (rhos['Speed'] == g)
                             & (rhos['Band'] == band), 'rho'].dropna()
                if len(v) < 3:
                    continue
                body = ax.violinplot(v, [x], widths=0.18, showextrema=False)['bodies'][0]
                body.set(facecolor=COLORS[g], alpha=0.35, edgecolor='none')
                ax.scatter(x + rng.uniform(-0.03, 0.03, len(v)), v, s=2, color=COLORS[g],
                           linewidths=0, zorder=3)
                ax.plot([x - 0.07, x + 0.07], [v.median()] * 2, color='k', lw=1.4, zorder=4)
                if st.loc[(g, band), 'q'] < 0.05:
                    ax.text(x, 1.0, '*', ha='center', va='bottom', color='#d62728', fontsize=9)
        ax.axhline(0, color='0.55', lw=0.6, ls='--')
        ax.set_ylim(-1.05, 1.2)
        ax.set_ylabel(f'{C.BLOCK_NAMES[block]} Spearman $\\rho$')
    axs[-1].set_xticks(range(len(BAND_SHORT)))
    axs[-1].set_xticklabels(BAND_SHORT)
    axs[-1].set_xlabel('Frequency band (Hz)')
    axs[0].legend(handles=[plt.Line2D([], [], color=COLORS[g], marker='s', lw=0, ms=4,
                                      label=group_label(g, edges)) for g in GROUPS],
                  frameon=False, fontsize=6, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    return C.savefig(fig, 'vibration_by_speed', ANALYSIS)


def plot_speed_frequency(pairs, sf_stats, win):
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.3), gridspec_kw={'width_ratios': [1.2, 1]})
    ax = axs[0]
    st = sf_stats[sf_stats['Variable'] == 'rho_centroid'].set_index('Block')
    for i, block in enumerate(C.BLOCKS):
        v = pairs.loc[pairs['Block'] == block, 'rho_centroid'].dropna()
        body = ax.violinplot(v, [i], widths=0.6, showextrema=False)['bodies'][0]
        body.set(facecolor='0.6', alpha=0.4, edgecolor='none')
        ax.scatter(i + np.random.default_rng(i).uniform(-0.1, 0.1, len(v)), v, s=2, color='k',
                   linewidths=0, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.median()] * 2, color='#d62728', lw=1.6, zorder=4)
        ax.text(i, 1.02, EL.p_label(st.loc[block, 'p_pairs']), ha='center', va='bottom', fontsize=6)
    ax.axhline(0, color='0.55', lw=0.6, ls='--')
    ax.set_xticks(range(3))
    ax.set_xticklabels([C.BLOCK_NAMES[b] for b in C.BLOCKS], fontsize=7)
    ax.set_ylim(-1.05, 1.15)
    ax.set_ylabel('$\\rho$(speed, spectral centroid)\nper subject $\\times$ texture')
    # example: the roughness pair with the most windows
    ex = pairs[pairs['Block'] == 'R'].sort_values('n_windows').iloc[-1]
    d = win[(win['Subject'] == ex['Subject']) & (win['Block Type'] == 'R')
            & (win['Texture'] == ex['Texture'])]
    ax = axs[1]
    ax.scatter(d['Speed'], d['Centroid'], s=5, color='k', linewidths=0)
    ax.set_xlabel('Fingertip speed (cm/s)')
    ax.set_ylabel('Spectral centroid, 5-400 Hz (Hz)')
    ax.set_title(f"{ex['Subject']}, {C.TEXTURE_NAMES[ex['Texture']]} (roughness): "
                 f"$\\rho$={ex['rho_centroid']:.2f}", fontsize=6)
    fig.tight_layout()
    return C.savefig(fig, 'speed_frequency', ANALYSIS)


# ── main ────────────────────────────────────────────────────────────────────

def save_csv(df, name):
    path = os.path.join(C.fig_dir(ANALYSIS), f'{name}.csv')
    df.to_csv(path, index=False)
    print(f'saved {path}')


def main():
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    check_alignment()
    win = add_speed(window_table())
    edges = speed_edges(win)
    win['Speed bin'] = pd.cut(win['Speed'], [-np.inf, *edges, np.inf], labels=SPEED_BINS)
    print(f'speed-bin edges (cm/s): {edges}')
    counts = window_counts(win)
    rhos = rating_rhos(win)
    stats = pooled_stats(rhos)
    pairs = speed_frequency(win)
    sf_stats = speed_frequency_stats(pairs)
    for df, name in ((counts, 'window_counts'), (stats, 'vibration_by_speed_stats'),
                     (sf_stats, 'speed_frequency_stats')):
        save_csv(df, name)
        print(df.round(3).to_string(index=False))
    plot_by_speed(stats, rhos, edges)
    plot_speed_frequency(pairs, sf_stats, win)


if __name__ == '__main__':
    main()
