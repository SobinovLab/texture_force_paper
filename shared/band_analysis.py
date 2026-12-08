"""
band_analysis.py -- normal-force vibration bands (Figure 4 pipeline).

Stage 1 (stage1): for every trial, detect the contact period on the raw normal
force, keep trials with >= MIN_CONTACT_SEC of contact, take the last WINDOW_SEC
of contact and compute the RMS amplitude in five frequency bands (Welch PSD).
Per participant, trials are averaged per texture and each band is
Spearman-correlated with the normalized rating. Writes the per-trial band
tables (trials_<Condition>_last.csv, all participants) and the per-participant
correlations (band_stats.csv, rating outliers excluded).

Stage 2 (stage2_pooled): per condition and band, the per-participant rho are
tested against 0 with a two-tailed Wilcoxon signed-rank test (BH across the
five bands) and plotted as violins (Figure 4).

The contact detection and band RMS are reused by the early/late, time-course
and speed analyses (Figure 6, Supplementary Figures 4-6).
"""
import io
import os
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.signal import welch
from scipy.stats import spearmanr, wilcoxon
from tqdm import tqdm

from shared.revision_utils import bh_adjust

# np.trapezoid was added in NumPy 2.0; fall back to np.trapz on older installs
_trapz = getattr(np, 'trapezoid', None) or np.trapz

# ── Configuration ─────────────────────────────────────────────────────────────

BAND_EDGES  = [5, 25, 50, 100, 400, 1000]          # Hz
BAND_LABELS = [f"{BAND_EDGES[i]}-{BAND_EDGES[i+1]} Hz"
               for i in range(len(BAND_EDGES) - 1)]

CONDITIONS  = ['Hardness', 'Slipperiness', 'Roughness']
WINDOWS     = ['last']

MIN_CONTACT_SEC = 2.0       # trials shorter than this are skipped
WINDOW_SEC      = 1.0       # duration of the analysis window (final 1 s of contact)

STATS_FILE = 'band_stats.csv'   # written by Stage 1, read by Stage 2

# ── Sessions and contact detection ────────────────────────────────────────────

def session_folders(session_path):
    """SubjectN_SessionM folders with raw force data and a reports.csv."""
    return sorted(
        f for f in os.listdir(session_path)
        if re.match(r'^Subject\d+_Session\d+$', f)
        and os.path.isdir(os.path.join(session_path, f, 'Force'))
        and os.path.exists(os.path.join(session_path, f, 'reports.csv')))


def session_block(session_path, sf):
    """Block letter (H/S/R) of a session; each session holds one block."""
    return pd.read_csv(os.path.join(session_path, sf, 'reports.csv'))['block type'].iloc[0]


def _find_first(x):
    idx = x.view(bool).argmax() // x.itemsize
    return int(idx) if x[idx] else -1


def _find_last(x):
    ff = _find_first(np.flip(x))
    return -1 if ff == -1 else len(x) - ff - 1


def detect_contact(t, fz):
    """
    Contact detection on the raw normal force: Fz minus the median of the first
    0.33 s; contact runs from the first to the last sample above 10 SD of that
    baseline. Returns (baseline-corrected Fz, sample rate, first, last sample),
    first/last = -1 if there is no contact.
    """
    fn = fz - np.median(fz[t < 0.33])
    above = np.abs(fn) > 10 * np.std(np.abs(fn[t < 0.33]))
    return fn, len(t) / (t[-1] - t[0]), _find_first(above), _find_last(above)


def read_force(path, retries=5, wait_s=2):
    """
    Raw force table of one trial. Reads from the network share are occasionally
    incomplete: a read shorter than the file, with <= 1000 samples or with
    non-monotonic time (every trial file has more samples) is repeated with
    increasing waits, and an IOError is raised if the file cannot be read
    completely. A complete read is parsed as is.
    """
    for attempt in range(retries + 1):
        with open(path, 'rb') as f:
            raw = f.read()
        try:
            fd = pd.read_csv(io.BytesIO(raw))
            t = fd['Exact Times'].values
            if (len(raw) == os.path.getsize(path) and len(t) > 1000
                    and np.all(np.diff(t) >= 0)):
                return fd
        except (ValueError, TypeError, pd.errors.ParserError):
            pass
        if attempt < retries:
            time.sleep(wait_s * 2 ** attempt)
    raise IOError(f'incomplete read: {path}')


def session_contacts(session_path, sf, reports=None):
    """
    Yield (trial number, texture, normalized rating, contact-period normal force,
    sample rate) for every trial of a session with >= MIN_CONTACT_SEC of contact.
    Ratings come from normalized_ratings.csv, or the reports' normalized block
    rating; sessions with neither are skipped.
    """
    path = os.path.join(session_path, sf)
    if reports is None:
        reports = pd.read_csv(os.path.join(path, 'reports.csv'))
    norm_path = os.path.join(path, 'normalized_ratings.csv')
    if os.path.exists(norm_path):
        norm = pd.read_csv(norm_path)['normalized rating']
    elif 'normalized block rating' in reports.columns:
        norm = None
    else:
        print(f'  No rating source for {sf}, skipping.')
        return
    for _, trial in reports.iterrows():
        n = int(trial['trial number'])
        force_path = os.path.join(path, 'Force', f'trial_{n}.csv')
        if not os.path.exists(force_path):
            continue
        fd = read_force(force_path)
        fn, sr, st, en = detect_contact(fd['Exact Times'].values, fd['Fz'].values)
        if st < 0 or en < 0 or (en - st) / sr < MIN_CONTACT_SEC:
            continue
        rating = norm[n - 1] if norm is not None else trial['normalized block rating']
        yield n, trial['texture used'], rating, fn[st:en], sr

# ── Signal processing and statistics ──────────────────────────────────────────

def band_rms(signal, sample_rate):
    """
    Compute RMS amplitude in each frequency band via Welch PSD.
    Returns dict {band_label: float}.
    """
    signal = signal - np.nanmean(signal)
    freqs, psd = welch(signal, fs=sample_rate, scaling='density')
    out = {}
    for i, label in enumerate(BAND_LABELS):
        mask = (freqs >= BAND_EDGES[i]) & (freqs < BAND_EDGES[i + 1])
        out[label] = (
            float(np.sqrt(_trapz(psd[mask], freqs[mask])))
            if np.any(mask) else np.nan
        )
    return out


def spearman_stats(x, y):
    """
    Spearman rank correlation between x and y.
    Returns (rho, p_value), or (nan, nan) if degenerate.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(y) < 3 or x.std() == 0 or y.std() == 0:
        return np.nan, np.nan
    result = spearmanr(x, y)
    # .statistic was added in scipy 1.9; fall back to .correlation on older builds
    rho = float(result.statistic if hasattr(result, 'statistic') else result.correlation)
    return rho, float(result.pvalue)


def pooled_wilcoxon_p(vals):
    """
    Two-tailed Wilcoxon signed-rank test of *vals* against 0.
    Returns p-value, or nan if degenerate (n < 3 or all values identical).
    """
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return np.nan
    try:
        _, p = wilcoxon(vals, alternative='two-sided')
        return float(p)
    except ValueError:
        return np.nan

# ── Stage 1 – data extraction ─────────────────────────────────────────────────

def load_trials(session_folders, session_path, condition, window):
    """
    Band amplitudes of the chosen *window* ('first' or 'last' WINDOW_SEC of
    contact) for every usable trial of the sessions of *condition*.

    Returns a DataFrame with one row per valid trial:
        Subject | Texture | Normalized Rating | <band columns>
    """
    rows = []
    for sf in tqdm(session_folders, desc=f'{condition}/{window}'):
        reports_path = os.path.join(session_path, sf, 'reports.csv')
        if not os.path.exists(reports_path):
            continue
        reports = pd.read_csv(reports_path)
        if reports['block type'].iloc[0] != condition[0]:
            continue
        subject = sf.split('_Session')[0]
        for _, texture, rating, sig, sr in session_contacts(session_path, sf, reports):
            n = int(WINDOW_SEC * sr)
            sig = sig[-n:] if window == 'last' else sig[:n]
            row = {'Subject': subject, 'Texture': texture,
                   'Normalized Rating': rating}
            row.update(band_rms(sig, sr))
            rows.append(row)
    return pd.DataFrame(rows)


def per_subject_regressions(trial_df):
    """
    For each subject, average trials per texture, then compute Spearman ρ
    between each band amplitude and Normalized Rating.

    Returns DataFrame: Subject | Band | rho | p_value
    """
    records = []
    for subj, sdf in trial_df.groupby('Subject'):
        tex = (sdf.groupby('Texture')[BAND_LABELS + ['Normalized Rating']]
               .mean()
               .reset_index())
        y = tex['Normalized Rating'].values
        for band in BAND_LABELS:
            rho, pval = spearman_stats(tex[band].values, y)
            records.append({'Subject': subj, 'Band': band,
                            'rho': rho, 'p_value': pval})
    return pd.DataFrame(records)


def stage1(session_path, output_path, session_folders, skip_pairs=None):
    """
    Per-trial band tables (all participants) and per-subject band statistics
    for all conditions x windows.

    skip_pairs : iterable of (Subject, Block) tuples, optional
         (participant, block) rating outliers excluded from band_stats.csv,
         e.g. [('Subject7', 'H')]; block is the one-letter code (= condition[0]).
    """
    skip_by_block = {}
    for s, b in (skip_pairs or []):
        skip_by_block.setdefault(str(b), set()).add(str(s))
    os.makedirs(output_path, exist_ok=True)
    all_stats = []
    print('Computing per-subject Spearman ρ')

    for condition in CONDITIONS:
        for window in WINDOWS:
            trial_df = load_trials(session_folders, session_path,
                                   condition, window)
            if trial_df.empty:
                print(f'  No usable trials: {condition}/{window}')
                continue

            # Trial-level amplitudes of every participant, read by the
            # early/late, time-course, speed and mixed-model analyses.
            trial_df.to_csv(
                os.path.join(output_path, f'trials_{condition}_{window}.csv'), index=False)

            # Drop (participant, block) rating outliers for this block.
            drop = skip_by_block.get(condition[0], set())
            if drop:
                n0 = len(trial_df)
                trial_df = trial_df[~trial_df['Subject'].isin(drop)]
                print(f'  {condition}: skipped {sorted(drop)} '
                      f'({n0}->{len(trial_df)} trials)')
                if trial_df.empty:
                    print(f'  No usable trials after skip: {condition}/{window}')
                    continue

            stats = per_subject_regressions(trial_df)
            stats['Condition'] = condition
            stats['Window']    = window
            all_stats.append(stats)

    if all_stats:
        combined = pd.concat(all_stats, ignore_index=True)
        out = os.path.join(output_path, STATS_FILE)
        combined.to_csv(out, index=False)
        print(f'\nSaved {out}  ({len(combined)} rows)')
    else:
        print('No data was processed.')

# ── Stage 2 – pooled plot ─────────────────────────────────────────────────────

def stage2_pooled(output_path, alpha=0.05, adjust=False):
    """
    Load band_stats.csv and render the pooled (across-subject) figure.

    Each panel contains one violin per frequency band (rows = conditions,
    columns = time windows): kernel-density estimate of the per-subject
    Spearman ρ, IQR bar and median dot, jittered subject dots, and a group
    median bar coloured by pooled significance (red = significant, grey = n.s.).

    Pooled significance: two-tailed Wilcoxon signed-rank test of the
    per-subject ρ against 0 (scipy.stats.wilcoxon, zero_method='wilcox').
    With adjust=True, Benjamini-Hochberg FDR correction is applied across the
    bands within each condition x window, and the q-values are thresholded
    at *alpha*.
    """
    stats_path = os.path.join(output_path, STATS_FILE)
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f'band_stats.csv not found at {stats_path}. Run stage 1 first.')

    df = pd.read_csv(stats_path)
    df['Band'] = pd.Categorical(df['Band'], categories=BAND_LABELS, ordered=True)

    corr_label = ' (BH-FDR corrected)' if adjust else ''
    fig, axes = plt.subplots(len(CONDITIONS), 2, figsize=(11, 9), sharey='all')
    fig.suptitle(
        f'Frequency-band Spearman $\\rho$ — pooled across subjects{corr_label}',
        fontsize=13)

    col_titles = {'first': 'First ? s', 'last': 'Last ? s'}
    rng = np.random.default_rng(0)

    for r, cond in enumerate(CONDITIONS):
        for c, win in enumerate(WINDOWS):
            ax  = axes[r, c]
            sub = df[(df['Condition'] == cond) & (df['Window'] == win)].copy()

            pooled_pvals = {
                band: pooled_wilcoxon_p(
                    sub.loc[sub['Band'] == band, 'rho'].dropna().values)
                for band in BAND_LABELS
            }

            if adjust:
                finite_bands = [b for b in BAND_LABELS
                                if np.isfinite(pooled_pvals[b])]
                if len(finite_bands) > 1:
                    raw_ps = np.array([pooled_pvals[b] for b in finite_bands])
                    adj_ps = bh_adjust(raw_ps)
                    for b, p in zip(finite_bands, adj_ps):
                        pooled_pvals[b] = float(p)

            for xi, band in enumerate(BAND_LABELS):
                vals = sub.loc[sub['Band'] == band, 'rho'].dropna().values
                if len(vals) < 2:
                    continue

                pp    = pooled_pvals[band]
                sig   = np.isfinite(pp) and pp < alpha
                color = '#d62728' if sig else '#888888'

                # Violin body (needs ≥ 4 points for KDE to be sensible)
                if len(vals) >= 4:
                    parts = ax.violinplot(
                        vals, positions=[xi], widths=0.7,
                        showmeans=False, showmedians=False, showextrema=False)
                    for pc in parts['bodies']:
                        pc.set_facecolor(color)
                        pc.set_alpha(0.40)
                        pc.set_edgecolor('none')

                    # IQR bar + median dot inside the violin
                    q1, med, q3 = np.percentile(vals, [25, 50, 75])
                    ax.plot([xi, xi], [q1, q3], color='0.25',
                            linewidth=3.5, solid_capstyle='round', zorder=4)
                    ax.plot(xi, med, 'o', color='white', markersize=4.5,
                            markeredgecolor='0.25', markeredgewidth=0.8, zorder=5)

                # Individual subject dots (jittered)
                jitter = rng.uniform(-0.12, 0.12, size=len(vals))
                ax.scatter(xi + jitter, vals, color='k', s=18,
                           alpha=0.75, zorder=6, linewidths=0)

                # Group median bar (coloured by significance)
                med_val = float(np.median(vals))
                ax.plot([xi - 0.28, xi + 0.28], [med_val, med_val],
                        color=color, linewidth=2.5, zorder=7,
                        solid_capstyle='round')

                if sig:
                    top   = float(np.max(vals))
                    p_lbl = 'p<0.001' if pp < 0.001 else f'p={pp:.3f}'
                    ax.text(xi, top, p_lbl, ha='center', va='bottom',
                            fontsize=7, color='#d62728', zorder=8)

            ax.axhline(0, color='0.55', linewidth=0.8, linestyle='--')
            ax.spines['bottom'].set_visible(False)
            ax.tick_params(axis='x', length=0)
            ax.set_xticks(range(len(BAND_LABELS)))
            if r == 2:
                ax.set_xticklabels(BAND_LABELS, fontsize=8)
                ax.set_xlabel('Frequency band', fontsize=9)
            else:
                ax.set_xticklabels([])
                ax.set_xlabel('')

            if c == 0:
                ax.set_ylabel(f'{cond} Spearman $\\rho$', fontsize=9)
            else:
                ax.set_ylabel('')
                ax.tick_params(labelleft=False)

            if r == 0:
                ax.set_title(col_titles[win], fontsize=10)

            ax.spines[['top', 'right']].set_visible(False)

    p_label = f'q < {alpha}' if adjust else f'p < {alpha}'
    legend_handles = [
        Patch(facecolor='#d62728', alpha=0.40, edgecolor='none',
              label=f'Pooled Wilcoxon {p_label}'),
        Patch(facecolor='#888888', alpha=0.40, edgecolor='none',
              label='Pooled n.s.'),
        plt.Line2D([0], [0], color='#d62728', linewidth=2.5,
                   label='Median (significant)'),
        plt.Line2D([0], [0], color='#d62728', linewidth=0, marker='',
                   label=f'pooled Wilcoxon {"q" if adjust else "p"} printed above'),
    ]
    fig.legend(handles=legend_handles, loc='lower center',
               ncol=4, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.005))

    plt.tight_layout(rect=[0, 0.055, 1, 1])

    suffix = '_BH' if adjust else ''
    out = os.path.join(output_path, f'pooled_rho{suffix}.pdf')
    fig.savefig(out, bbox_inches='tight')
    print(f'Saved {out}')
    return fig
