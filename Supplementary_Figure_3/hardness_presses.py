"""
hardness_presses.py -- Supplementary Figure 3: first and last press during
hardness exploration.

    A  normal/tangential force of six example hardness trials with the detected
       presses (hardness_press_detection.pdf)
    B-C texture-level peak tangential / normal force of the first and the last
       press vs hardness rating, and D the last/first press peak ratio
       (hardness_presses.pdf)

The presses and statistics are computed by Figure_6/early_late.py; the
statistics are saved with Figure 6 (hardness_presses_stats/summary.csv).
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import common as C  # noqa: E402
from Figure_6 import early_late as el  # noqa: E402

FOLDER = 'Supplementary_Figure_3'


def plot_presses(stats, tex, presses, summary):
    fig, axs = plt.subplots(1, 3, figsize=(7, 2.4))
    s = stats.set_index('Variable')
    for ax, var in zip(axs[:2], ['Max_Force_2D_Tangential_Vector', 'Max_Force_Fz']):
        for k, w in enumerate(el.WINDOWS):
            t = tex[(tex['Variable'] == var) & (tex['Window'] == w)]
            ax.errorbar(t['mean_y'], t['mean_x'], xerr=t['sem_y'], yerr=t['sem_x'],
                        fmt='o', ms=3, color=el.WIN_COLORS[w], ecolor=el.WIN_COLORS[w],
                        elinewidth=0.4, label=f'{w.capitalize()} press')
            b = np.polyfit(t['mean_y'], t['mean_x'], 1)
            xr = np.array([t['mean_y'].min(), t['mean_y'].max()])
            ax.plot(xr, np.polyval(b, xr), color=el.WIN_COLORS[w], lw=0.8)
            ax.text(0.02, 0.98 - 0.1 * k,
                    f"r={s.loc[var, f'r_{w}']:.2f}, $r^2$={s.loc[var, f'cv_r2_{w}']:.2f}, "
                    f"{C.p_label(s.loc[var, f'p_perm_{w}'])}", transform=ax.transAxes,
                    va='top', fontsize=6, color=el.WIN_COLORS[w])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.3 * (hi - lo))  # room for the annotation
        ax.set_xlabel('Normalized hardness rating')
        ax.set_ylabel(f'Normalized peak {el.FORCES[var]} force')
    axs[0].legend(frameon=False, fontsize=6, loc='lower right')
    ax = axs[2]
    for i, var in enumerate(el.FORCES):
        ratio = np.log2(presses[f'ratio_{var}'].dropna())
        parts = ax.violinplot(ratio, [i], widths=0.7, showextrema=False)
        parts['bodies'][0].set(facecolor='0.6', alpha=0.4, edgecolor='none')
        subj = ratio.groupby(presses['Subject']).median()
        ax.scatter(i + np.random.default_rng(0).uniform(-0.08, 0.08, len(subj)), subj,
                   s=8, color='k', linewidths=0, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [subj.median()] * 2, color='#d62728', lw=1.5)
        ax.text(i, ratio.max(), C.p_label(summary[f'{var}_p_subjects_vs1'].iloc[0]),
                ha='center', va='bottom', fontsize=6)
    ax.axhline(0, color='0.5', lw=0.6, ls='--')
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f.capitalize() for f in el.FORCES.values()])
    ax.set_ylabel('log$_2$ (last / first press peak)')
    fig.tight_layout()
    return C.savefig(fig, 'hardness_presses', FOLDER)


def plot_press_examples(force, n=6, seed=1):
    """Normal/tangential force of random hardness trials with detected presses."""
    h = force[force['Block Type'] == 'H']
    keys = (h[C.KEYS].drop_duplicates().groupby('Subject').sample(1, random_state=seed)
            .sample(n, random_state=seed))
    trials = h.groupby(C.KEYS)
    fig, axs = plt.subplots(2, 3, figsize=(7, 3.6))
    for ax, key in zip(axs.flat, keys.to_dict('records')):
        g = trials.get_group(tuple(key.values()))
        fn, ft, peaks, segs = el.trial_presses(g)
        t = np.sort(g['Bin Start Times'].values)
        t -= t[0]
        for w, s in (segs or {}).items():
            ax.axvspan(t[s][0], t[s][-1], color=el.WIN_COLORS[w], alpha=0.15, lw=0,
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
    return C.savefig(fig, 'hardness_press_detection', FOLDER)


def main():
    force, _ = el.load_bins()
    plot_presses(*el.press_analysis(force))
    plot_press_examples(force)


if __name__ == '__main__':
    main()
