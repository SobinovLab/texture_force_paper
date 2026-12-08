"""
figure_early_late.py -- Figure 6: relationships with ratings early vs late in
exploration.

    A  Hardness: texture-level r of peak Ft and Fn, first vs last press
    B  Slipperiness, C  Roughness: texture-level r of speed, max Ft and max Fn,
       first vs last 1 s of contact
    D  Hardness, E  Roughness: per-subject Spearman rho between vibration band
       power and rating, first vs last 1 s, bands significant in Figure 4

Reads the statistics written by early_late.py (OUTPUT_DIR/Figure_6/) and saves
Figure_early_late.pdf next to them.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import common as C  # noqa: E402
from Figure_6 import early_late as el  # noqa: E402

PRESS_VARS = {'Max_Force_2D_Tangential_Vector': 'Peak $F_t$', 'Max_Force_Fz': 'Peak $F_n$'}
BANDS = {'Hardness': ['25-50 Hz', '50-100 Hz', '100-400 Hz'],
         'Roughness': ['5-25 Hz', '100-400 Hz']}
PRESS_LABELS = {'first': 'First press', 'last': 'Last press'}
BAR_VARS = {'Mean_Speed_Keypoint_8': 'Speed', 'Max_Force_2D_Tangential_Vector': 'Max $F_t$',
            'Max_Force_Fz': 'Max $F_n$'}  # tangential before normal, as in panel A


# ── plotting helpers (also used by Supplementary Figure 4) ───────────────────

def paired_dots(ax, x, piv, offset=0.18):
    """Per-subject first-vs-last values joined by lines, with median bars."""
    for _, r in piv.iterrows():
        ax.plot([x - offset, x + offset], [r['first'], r['last']], color='0.8', lw=0.4)
    for k, w in enumerate(el.WINDOWS):
        xi = x + (2 * k - 1) * offset
        ax.scatter(np.full(len(piv), xi), piv[w], s=6, color=el.WIN_COLORS[w],
                   linewidths=0, zorder=3)
        ax.plot([xi - 0.1, xi + 0.1], [piv[w].median()] * 2, color='#d62728', lw=1.5,
                zorder=4)


def sig_bracket(ax, x0, x1, y, q):
    ax.plot([x0, x0, x1, x1], [y - 0.03, y, y, y - 0.03], color='k', lw=0.6)
    ax.text((x0 + x1) / 2, y, C.p_label(q, 'q'), ha='center', va='bottom', fontsize=6)


def r_bars(ax, s, labels=el.WIN_LABELS):
    """Texture-level r, first vs last window, one bar pair per row of s; * p<0.05."""
    x = np.arange(len(s))
    for k, w in enumerate(el.WINDOWS):
        xs = x + (k - 0.5) * 0.36
        ax.bar(xs, s[f'r_{w}'], 0.34, color=el.WIN_COLORS[w], label=labels[w])
        for xi, r, p in zip(xs, s[f'r_{w}'], s[f'p_perm_{w}']):
            if p < 0.05:
                ax.text(xi, r + 0.03 * np.sign(r), '*', ha='center',
                        va='bottom' if r > 0 else 'top', fontsize=9)
    ax.axhline(0, color='0.5', lw=0.6)


# ── figure ───────────────────────────────────────────────────────────────────

def read_stats(name):
    return pd.read_csv(os.path.join(C.out_dir(el.FOLDER), f'{name}.csv'))


def vibration_rhos(rhos, condition):
    """Per-subject rho of one condition (rows: Window, Subject; columns: band)."""
    r = rhos[rhos['Condition'] == condition]
    return r.pivot(index=['Window', 'Subject'], columns='Band', values='rho')


def vibration_panel(ax, rho, stats, bands):
    s = stats.set_index('Band')
    for i, band in enumerate(bands):
        piv = rho[band].unstack('Window')
        paired_dots(ax, i, piv)
        for k, w in enumerate(el.WINDOWS):
            if s.loc[band, f'q_{w}'] < 0.05:
                ax.text(i + (2 * k - 1) * 0.18, 0.9, '*', ha='center', fontsize=9)
        if s.loc[band, 'q_paired'] < 0.05:
            sig_bracket(ax, i - 0.18, i + 0.18, 1.15, s.loc[band, 'q_paired'])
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

    r_bars(axH, press.set_index('Variable').loc[list(PRESS_VARS)], PRESS_LABELS)
    axH.set_xticks(range(len(PRESS_VARS)))
    axH.set_xticklabels(PRESS_VARS.values())
    axH.set_title('Hardness')
    axH.legend(frameon=False, fontsize=6, loc='lower left')
    for ax, block in ((axS, 'S'), (axR, 'R')):
        r_bars(ax, beh[beh['Block'] == block].set_index('Variable').loc[list(BAR_VARS)])
        ax.set_xticks(range(len(BAR_VARS)))
        ax.set_xticklabels(BAR_VARS.values())
        ax.set_title(C.BLOCK_NAMES[block])
    axS.legend(frameon=False, fontsize=6, loc='upper right')
    for ax in (axH, axS, axR):
        ax.set_ylim(-1.1, 1.1)
    axH.set_ylabel('Texture-level r')

    for ax, cond in ((axHv, 'Hardness'), (axRv, 'Roughness')):
        vibration_panel(ax, vibration_rhos(rhos, cond), vib[vib['Condition'] == cond],
                        BANDS[cond])
        ax.set_title(cond)
    axHv.set_ylabel('Per-subject Spearman $\\rho$')
    axHv.legend(handles=[plt.Line2D([], [], color=el.WIN_COLORS[w], marker='o', lw=0,
                                    ms=3, label=el.WIN_LABELS[w]) for w in el.WINDOWS],
                frameon=False, fontsize=6, loc='lower left', ncol=2)
    # letters as in the manuscript: top row A-C, vibration panels D-E
    for ax, letter in zip((axH, axS, axR, axHv, axRv), 'ABCDE'):
        label(ax, letter)
    return C.savefig(fig, 'Figure_early_late', el.FOLDER)


def main():
    plot(read_stats('early_late_behaviour_stats'), read_stats('hardness_presses_stats'),
         read_stats('early_late_vibration_stats'), read_stats('early_late_vibration_rhos'))


if __name__ == '__main__':
    main()
