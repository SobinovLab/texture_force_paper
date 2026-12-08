"""
early_late_vibration.py -- Supplementary Figure 4: per-participant Spearman
correlation between normal-force vibration power and rating in the first and
the last 1 s of contact, hardness (A), slipperiness (B), roughness (C).

Statistics from Figure_6/early_late.py (vibration_stats; saved with Figure 6 as
early_late_vibration_stats.csv): pooled Wilcoxon per window and paired
first-vs-last Wilcoxon, BH across the five bands.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import common as C  # noqa: E402
from shared import band_analysis as ba  # noqa: E402
from Figure_6 import early_late as el  # noqa: E402
from Figure_6.figure_early_late import sig_bracket  # noqa: E402

FOLDER = 'Supplementary_Figure_4'


def plot_vibration(stats, rhos):
    fig, axs = plt.subplots(3, 1, figsize=(4.5, 6), sharex=True, sharey=True)
    for ax, cond in zip(axs, ba.CONDITIONS):
        s = stats[stats['Condition'] == cond].set_index('Band')
        for i, band in enumerate(ba.BAND_LABELS):
            for k, w in enumerate(el.WINDOWS):
                xi = i + (2 * k - 1) * 0.2
                vals = rhos[(rhos['Condition'] == cond) & (rhos['Band'] == band)
                            & (rhos['Window'] == w)]['rho'].dropna()
                parts = ax.violinplot(vals, [xi], widths=0.36, showextrema=False)
                parts['bodies'][0].set(facecolor=el.WIN_COLORS[w], alpha=0.3, edgecolor='none')
                ax.scatter(xi + np.random.default_rng(k).uniform(-0.05, 0.05, len(vals)),
                           vals, s=4, color=el.WIN_COLORS[w], linewidths=0, zorder=3)
                sig = s.loc[band, f'q_{w}'] < 0.05
                ax.plot([xi - 0.14, xi + 0.14], [vals.median()] * 2, lw=1.8, zorder=4,
                        color='#d62728' if sig else '0.4')
            if s.loc[band, 'q_paired'] < 0.05:
                sig_bracket(ax, i - 0.2, i + 0.2, 1.02, s.loc[band, 'q_paired'])
        ax.axhline(0, color='0.55', lw=0.6, ls='--')
        ax.set_ylabel(f'{cond} Spearman $\\rho$')
        ax.set_ylim(-1.05, 1.2)
    axs[-1].set_xticks(range(len(ba.BAND_LABELS)))
    axs[-1].set_xticklabels(ba.BAND_LABELS, fontsize=7)
    axs[-1].set_xlabel('Frequency band')
    axs[0].legend(handles=[plt.Line2D([], [], color=el.WIN_COLORS[w], marker='o', lw=0, ms=3,
                                      label=el.WIN_LABELS[w]) for w in el.WINDOWS],
                  frameon=False, fontsize=6, ncol=2, loc='lower right')
    fig.tight_layout()
    return C.savefig(fig, 'early_late_vibration', FOLDER)


if __name__ == '__main__':
    plot_vibration(*el.vibration_stats())
