"""
roughness_time_course.py -- how the roughness-related behaviour and vibrations
evolve during the first seconds of contact.

For consecutive non-overlapping 1-s windows from contact onset (window k uses
only trials whose contact lasts at least k + 1 s; trials < 2 s excluded, as in
Figure 4):
    texture-level r (Figure 3 pipeline) of mean fingertip speed, max Fn, max Ft;
    per-subject Spearman rho (Figure 4 pipeline) of 5-25 and 100-400 Hz band
    power, subjects with >= MIN_TEXTURES textures in the window.
Significance: q, BH-corrected across the windows within each variable.

Writes Supplementary Figure 5 and its statistics to
OUTPUT_DIR/Supplementary_Figure_5/.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import common as C  # noqa: E402
from shared import band_analysis as ba  # noqa: E402
from shared.revision_utils import bh_adjust  # noqa: E402
from Figure_6 import early_late as el  # noqa: E402

FOLDER = 'Supplementary_Figure_5'
COND = 'Roughness'
N_WINDOWS = 4
MIN_TEXTURES = 8
BANDS = ['5-25 Hz', '100-400 Hz']
VAR_COLORS = {'Mean_Speed_Keypoint_8': '#0072B2', 'Max_Force_Fz': '#D55E00',
              'Max_Force_2D_Tangential_Vector': '#009E73'}
BAND_COLORS = {'5-25 Hz': '#CC79A7', '100-400 Hz': '#E69F00'}
CACHE = os.path.join(C.CACHE_DIR, 'roughness_windows')


# ── vibrations: band RMS of every 1-s window, session by session ─────────────

def session_windows(sf):
    """
    Band RMS of the k-th 1-s window from contact onset ('first') for every trial
    of one session, plus the last 1 s ('last', k = 0) to validate the read.
    Ratings and contact detection are those of band_analysis.load_trials, so
    k = 0 reproduces its 'first'/'last'.
    """
    rows = []
    for n, texture, rating, sig, sr in ba.session_contacts(C.SESSION_DIR, sf):
        w = int(ba.WINDOW_SEC * sr)
        base = {'Subject': sf.split('_Session')[0], 'Session': sf, 'Trial': n,
                'Texture': texture, C.RATING: rating}
        rows.append({**base, 'Direction': 'last', 'Window': 0, **ba.band_rms(sig[-w:], sr)})
        for k in range(min(N_WINDOWS, len(sig) // w)):
            rows.append({**base, 'Direction': 'first', 'Window': k,
                         **ba.band_rms(sig[k * w:(k + 1) * w], sr)})
    return pd.DataFrame(rows)


def window_bands(retries=5):
    """Onset windows of all roughness sessions; each read must reproduce Figure 4."""
    ref = C.load_band_trials(COND)
    C.ensure_dir(CACHE)
    parts = []
    for sf in ba.session_folders(C.SESSION_DIR):
        part = os.path.join(CACHE, f'{sf}.csv')
        if not os.path.exists(part):
            if ba.session_block(C.SESSION_DIR, sf) != COND[0]:
                continue
            want = ref[ref['Subject'] == sf.split('_Session')[0]]
            for _ in range(retries):
                try:
                    df = session_windows(sf)
                except (ValueError, TypeError, KeyError):  # garbled read
                    continue
                got = df[(df['Direction'] == 'last') & (df['Window'] == 0)]
                if (len(got) == len(want) and np.allclose(got[ba.BAND_LABELS].values,
                                                          want[ba.BAND_LABELS].values)):
                    break
            else:
                raise RuntimeError(f'{sf}: last window does not reproduce Figure 4')
            df.to_csv(part, index=False)
            print(f'cached {part}')
        parts.append(pd.read_csv(part))
    bands = pd.concat(parts, ignore_index=True)
    bands = bands[(bands['Direction'] == 'first') & (bands['Window'] < N_WINDOWS)]
    return C.drop_outlier_pairs(bands.assign(**{'Block Type': COND[0]}))


def vibration_course(bands):
    rows = []
    for k, df in bands.groupby('Window'):
        n_tex = df.groupby('Subject')['Texture'].nunique()
        df = df[df['Subject'].isin(n_tex[n_tex >= MIN_TEXTURES].index)]
        rho = ba.per_subject_regressions(df).pivot(index='Subject', columns='Band',
                                                     values='rho')
        for band in BANDS:
            r = rho[band].dropna()
            rows.append({'Window': k, 'Band': band, 'median_rho': r.median(),
                         'q1': r.quantile(.25), 'q3': r.quantile(.75),
                         'p': ba.pooled_wilcoxon_p(r), 'n_subjects': len(r),
                         'n_trials': len(df)})
    return pd.DataFrame(rows)


# ── behaviour: Figure 3 variables in every 1-s window ────────────────────────

def behaviour_course():
    force, image = el.load_bins()
    force = force[force['Block Type'] == COND[0]]
    image = image[image['Block Type'] == COND[0]]
    rows = []
    for k in range(N_WINDOWS):
        long = force.loc[force['Total_Time_Trial'] >= k + 1, C.KEYS].drop_duplicates()
        f, i = (x.merge(long, on=C.KEYS) for x in (force, image))
        feats = C.drop_outlier_pairs(el.window_features(f, i, 'first', k=k))
        for var in el.VARS:
            _, st = el.texture_level(feats, var)
            rows.append({'Window': k, 'Variable': var, **st})
    return pd.DataFrame(rows)


def add_q(df, group, pcol):
    """BH across windows within each variable."""
    df = df.copy()
    df['q'] = df.groupby(group)[pcol].transform(lambda p: bh_adjust(p.values))
    return df


# ── figure ───────────────────────────────────────────────────────────────────

def course_line(ax, s, y, color, label, err=None):
    x = s['Window'].values + 0.5
    ax.plot(x, s[y], color=color, lw=1, label=label)
    if err is not None:
        ax.fill_between(x, s[err[0]], s[err[1]], color=color, alpha=0.15, lw=0)
    sig = (s['q'] < 0.05).values
    ax.scatter(x[sig], s[y].values[sig], s=14, color=color, zorder=3)
    ax.scatter(x[~sig], s[y].values[~sig], s=14, facecolor='white', edgecolor=color,
               zorder=3)


def plot(beh, vib):
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.4), gridspec_kw={'width_ratios': [1, 1, 0.8]})
    for var, lab in el.VARS.items():
        course_line(axs[0], beh[beh['Variable'] == var].sort_values('Window'), 'r',
                    VAR_COLORS[var], lab)
    for band in BANDS:
        course_line(axs[1], vib[vib['Band'] == band].sort_values('Window'), 'median_rho',
                    BAND_COLORS[band], band, err=('q1', 'q3'))
    counts = {'Forces': beh[beh['Variable'] == 'Max_Force_Fz'],
              'Speed': beh[beh['Variable'] == 'Mean_Speed_Keypoint_8'],
              'Vibration': vib[vib['Band'] == BANDS[0]]}
    for j, (lab, s) in enumerate(counts.items()):
        s = s.sort_values('Window')
        axs[2].bar(s['Window'] + 0.5 + (j - 1) * 0.27, s['n_trials'], 0.25,
                   color=str(0.2 + 0.3 * j), label=lab)
    for ax in axs[:2]:
        ax.axhline(0, color='0.5', lw=0.6, ls='--')
    axs[0].set_ylim(-1.05, 1.05)
    axs[1].set_ylim(-0.3, 0.7)
    axs[0].set_ylabel('Texture-level r')
    axs[1].set_ylabel('Per-subject Spearman $\\rho$')
    axs[2].set_ylabel('N trials')
    for ax, letter in zip(axs, 'ABC'):
        ax.set_xticks(np.arange(N_WINDOWS) + 0.5)
        ax.set_xticklabels([f'{k}-{k + 1}' for k in range(N_WINDOWS)])
        ax.set_xlim(0, N_WINDOWS)
        ax.set_xlabel('Time from contact onset (s)')
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontsize=10,
                fontweight='bold', va='bottom')
    axs[0].legend(frameon=False, fontsize=6, loc='center right')
    axs[1].legend(frameon=False, fontsize=6, loc='upper left')
    axs[2].set_ylim(0, 900)
    axs[2].legend(frameon=False, fontsize=6, loc='upper center', ncol=3, columnspacing=0.8)
    fig.tight_layout()
    return C.savefig(fig, 'roughness_time_course', FOLDER)


def main():
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    vib = add_q(vibration_course(window_bands()), 'Band', 'p')
    beh = add_q(behaviour_course(), 'Variable', 'p_perm')
    for df, name in ((beh, 'behaviour'), (vib, 'vibration')):
        C.save_csv(df, f'roughness_time_course_{name}', FOLDER)
    print(beh.round(3).to_string(), vib.round(3).to_string(), sep='\n')
    plot(beh, vib)


if __name__ == '__main__':
    main()
