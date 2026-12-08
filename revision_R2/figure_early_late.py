"""
figure_early_late.py -- main-text figure: relationships with ratings early vs
late in exploration.

    A  Hardness: texture-level r of peak Ft and Fn, first vs last press
    B  Slipperiness, C  Roughness: texture-level r of speed, max Fn and max Ft,
       first vs last 1 s of contact
    D  Hardness, E  Roughness: per-subject Spearman rho between vibration band
       power and rating, first vs last 1 s, bands significant in Figure 4

Panels A-C read the stats written by early_late.py. Panels D-E recompute the
per-subject rho from the band tables (first-window band RMS cached per session,
so the network read is resumable) and take the q-values, BH-corrected across
the five bands, from early_late_vibration_stats.csv.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common as C
import early_late as el
import band_analysis_cd as bac

NAME = 'Figure_early_late'
PRESS_VARS = {'Max_Force_2D_Tangential_Vector': 'Peak $F_t$', 'Max_Force_Fz': 'Peak $F_n$'}
BANDS = {'Hardness': ['25-50 Hz', '50-100 Hz', '100-400 Hz'],
         'Roughness': ['5-25 Hz', '100-400 Hz']}
PRESS_LABELS = {'first': 'First press', 'last': 'Last press'}
BAR_VARS = {'Mean_Speed_Keypoint_8': 'Speed', 'Max_Force_2D_Tangential_Vector': 'Max $F_t$',
            'Max_Force_Fz': 'Max $F_n$'}  # tangential before normal, as in panel A
RHOS_CSV = f'{NAME}_vibration_rhos.csv'


def read_stats(name):
    return pd.read_csv(os.path.join(C.fig_dir(el.ANALYSIS), f'{name}.csv'))


def first_bands(condition):
    """Build the first-1-s band table of one condition session by session."""
    path = os.path.join(C.CACHE_DIR, f'band_trials_{condition}_first.csv')
    if os.path.exists(path):
        return
    last = pd.read_csv(os.path.join(el.ARS_DIR, f'trials_{condition}_last.csv'))
    cache = C.ensure_dir(os.path.join(C.CACHE_DIR, 'first_bands'))
    parts = []
    for sf in el.session_folders():
        part = os.path.join(cache, f'{condition}_{sf}.csv')
        if not os.path.exists(part):
            reports = pd.read_csv(os.path.join(C.SESSION_DIR, sf, 'reports.csv'))
            if reports['block type'].iloc[0] != condition[0]:
                continue
            el.first_window_bands(condition, last, sessions=[sf]).to_csv(part, index=False)
            print(f'cached {part}')
        parts.append(pd.read_csv(part))
    pd.concat(parts, ignore_index=True).to_csv(path, index=False)


def vibration_rhos(condition):
    """Per-subject rho (rows: Subject, Window; columns: band) for one condition."""
    path = os.path.join(C.fig_dir(el.ANALYSIS), RHOS_CSV)
    if os.path.exists(path):  # written by a previous run of main()
        saved = pd.read_csv(path)
        return (saved[saved['Condition'] == condition].drop(columns='Condition')
                .set_index(['Window', 'Subject']).dropna(axis=1, how='all'))
    first_bands(condition)
    return pd.concat({w: bac.per_subject_regressions(el.band_trials(condition, w))
                      .pivot(index='Subject', columns='Band', values='rho')
                      for w in el.WINDOWS}, names=['Window'])


def vibration_panel(ax, rho, stats, bands):
    s = stats.set_index('Band')
    for i, band in enumerate(bands):
        piv = rho[band].unstack('Window')
        el._paired_dots(ax, i, piv)
        for k, w in enumerate(el.WINDOWS):
            if s.loc[band, f'q_{w}'] < 0.05:
                ax.text(i + (2 * k - 1) * 0.18, 0.9, '*', ha='center', fontsize=9)
        if s.loc[band, 'q_paired'] < 0.05:
            el._sig_bracket(ax, i - 0.18, i + 0.18, 1.15, s.loc[band, 'q_paired'])
    ax.axhline(0, color='0.5', lw=0.6, ls='--')
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands)
    ax.set_xlim(-0.6, len(bands) - 0.4)
    ax.set_ylim(-1.05, 1.35)
    ax.set_xlabel('Frequency band')


def label(ax, letter):
    ax.text(-0.12, 1.08, letter, transform=ax.transAxes, fontsize=10,
            fontweight='bold', va='bottom')


def plot(beh, press, vib, rhos):
    fig = plt.figure(figsize=(7, 5))
    gs = fig.add_gridspec(2, 1, hspace=0.45)
    top = gs[0].subgridspec(1, 3, width_ratios=[2, 3, 3], wspace=0.35)
    bot = gs[1].subgridspec(1, 2, width_ratios=[3, 2], wspace=0.3)
    axH, axS, axR = (fig.add_subplot(top[i]) for i in range(3))
    axHv, axRv = (fig.add_subplot(bot[i]) for i in range(2))

    el._r_bars(axH, press.set_index('Variable').loc[list(PRESS_VARS)], PRESS_LABELS)
    axH.set_xticks(range(len(PRESS_VARS)))
    axH.set_xticklabels(PRESS_VARS.values())
    axH.set_title('Hardness')
    axH.legend(frameon=False, fontsize=6, loc='lower left')
    for ax, block in ((axS, 'S'), (axR, 'R')):
        el._r_bars(ax, beh[beh['Block'] == block].set_index('Variable').loc[list(BAR_VARS)])
        ax.set_xticks(range(len(BAR_VARS)))
        ax.set_xticklabels(BAR_VARS.values())
        ax.set_title(C.BLOCK_NAMES[block])
    axS.legend(frameon=False, fontsize=6, loc='upper right')
    for ax in (axH, axS, axR):
        ax.set_ylim(-1.1, 1.1)
    axH.set_ylabel('Texture-level r')

    for ax, cond in ((axHv, 'Hardness'), (axRv, 'Roughness')):
        vibration_panel(ax, rhos[cond], vib[vib['Condition'] == cond], BANDS[cond])
        ax.set_title(cond)
    axHv.set_ylabel('Per-subject Spearman $\\rho$')
    axHv.legend(handles=[plt.Line2D([], [], color=el.WIN_COLORS[w], marker='o', lw=0,
                                    ms=3, label=el.WIN_LABELS[w]) for w in el.WINDOWS],
                frameon=False, fontsize=6, loc='lower left', ncol=2)
    # letters run down the columns: hardness (A, B), slipperiness (C), roughness (D, E)
    for ax, letter in zip((axH, axHv, axS, axR, axRv), 'ABCDE'):
        label(ax, letter)
    return C.savefig(fig, NAME, el.ANALYSIS)


def main():
    beh, press = read_stats('early_late_behaviour_stats'), read_stats('hardness_presses_stats')
    vib = read_stats('early_late_vibration_stats')
    rhos = {cond: vibration_rhos(cond) for cond in BANDS}
    for cond, rho in rhos.items():  # must match the medians written by early_late.py
        med = rho.groupby('Window').median().T
        ref = vib[vib['Condition'] == cond].set_index('Band')
        for w in el.WINDOWS:
            assert np.allclose(med[w].loc[ref.index], ref[f'median_rho_{w}']), (cond, w)
    out = pd.concat(rhos, names=['Condition']).reset_index()
    out.to_csv(os.path.join(C.fig_dir(el.ANALYSIS), RHOS_CSV), index=False)
    plot(beh, press, vib, rhos)


if __name__ == '__main__':
    main()
