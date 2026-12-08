"""
rating_consistency.py -- R2 point 6: inter-subject consistency of the ratings;
R1: are inter-subject force differences explained by finger size?

A. Per block and participant, the mean normalized rating of each texture
   (14 values). Spearman rho between every pair of participants gives one matrix
   per block (same participant order in all three); each block is summarized by
   the median [IQR] of the off-diagonal rho and by a leave-one-out inter-subject
   correlation (LOO-ISC: rho between a participant's texture means and the mean
   of all other participants). Blocks are compared on LOO-ISC with a Friedman
   test (participants with all three blocks) and paired Wilcoxon signed-rank
   tests (participants present in both blocks, BH across the three pairs).
   Within-subject consistency (mean pairwise Spearman across the three
   repetitions, Data_Generation_Reliability) is reported alongside. Rating
   outliers are excluded; the summary is repeated with them included.
B. Spearman between fingerpad area (cm^2) and each participant's median normal
   and tangential force (median of trial medians, all trials and blocks).

Writes vector PDFs and small stats CSVs to FIG_ROOT/rating_consistency/.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, spearmanr

import common as C
from config import DATA_DIR
from Data_Generation_Reliability import build_repeat_matrix
from early_late import p_label, paired_wilcoxon
from revision_utils import bh_adjust, get_iqr, mean_pairwise_spearman

ANALYSIS = 'rating_consistency'
SUBJECTS = [f'Subject{i}' for i in range(1, 18)]
MIN_TEXTURES = 5  # textures two participants must share for a correlation
BLOCK_COLORS = {'H': '#D55E00', 'S': '#0072B2', 'R': '#009E73'}
FORCES = {'Median_Force_Fz': 'normal', 'Median_Force_2D_Tangential_Vector': 'tangential'}
AREA_CSV = os.path.join(DATA_DIR, 'Subjects1_to_17_Fingerpad_Areas.csv')


# ── A. inter-subject correlations ────────────────────────────────────────────

def texture_means(trials, block):
    """Participant x texture mean normalized rating in one block (all 17 rows)."""
    b = trials[trials['Block Type'] == block]
    return b.pivot_table(index='Subject', columns='Texture', values=C.RATING,
                         aggfunc='mean').reindex(SUBJECTS)


def pairwise_rho(means):
    """Spearman rho between every pair of participants (diagonal masked)."""
    rho = means.T.corr(method='spearman', min_periods=MIN_TEXTURES)
    return rho.mask(np.eye(len(rho), dtype=bool))


def loo_isc(means):
    """Spearman rho of each participant's texture means with the mean of all others."""
    return pd.Series({s: means.loc[s].corr(means.drop(s).mean(), method='spearman')
                      for s in means.index if means.loc[s].notna().any()}, dtype=float)


def within_consistency(trials, block):
    """Mean pairwise Spearman across the three repetitions of each participant."""
    out = {}
    for s in SUBJECTS:
        wide = build_repeat_matrix(trials, s, block)
        if wide is not None:
            out[s] = mean_pairwise_spearman(wide.to_numpy(float))
    return pd.Series(out, dtype=float)


def block_tables(trials):
    """Pairwise-rho matrices and a (Block, Subject) table of LOO-ISC and within-subject rho."""
    rho, per = {}, {}
    for b in C.BLOCKS:
        means = texture_means(trials, b)
        rho[b] = pairwise_rho(means)
        per[b] = pd.DataFrame({'loo_isc': loo_isc(means),
                               'within': within_consistency(trials, b)})
    return rho, pd.concat(per, names=['Block', 'Subject'])


def _median_iqr(x, name):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    q1, q3 = get_iqr(x)
    return {f'{name}_median': np.median(x), f'{name}_q1': q1, f'{name}_q3': q3,
            f'{name}_n': len(x)}


def off_diagonal(rho):
    return rho.values[np.triu_indices(len(rho), 1)]


def summarize(rho, per):
    """Median [IQR] of pairwise rho, LOO-ISC and within-subject rho per block."""
    return pd.DataFrame([{'Block': b, **_median_iqr(off_diagonal(rho[b]), 'pairwise_rho'),
                          **_median_iqr(per.loc[b, 'loo_isc'], 'loo_isc'),
                          **_median_iqr(per.loc[b, 'within'], 'within')}
                         for b in C.BLOCKS])


def compare_blocks(per):
    """Friedman (complete participants) and paired Wilcoxon (BH) on LOO-ISC."""
    isc = per['loo_isc'].unstack('Block')[C.BLOCKS]
    complete = isc.dropna()
    rows = [{'comparison': 'Friedman H/S/R', 'n': len(complete),
             'p': friedmanchisquare(*[complete[b] for b in C.BLOCKS]).pvalue}]
    for a, b in [('H', 'S'), ('H', 'R'), ('S', 'R')]:
        p, n = paired_wilcoxon(isc[a], isc[b])
        rows.append({'comparison': f'{a}-{b}', 'n': n, 'p': p,
                     'median_diff': (isc[a] - isc[b]).median()})
    out = pd.DataFrame(rows)
    out.loc[1:, 'q'] = bh_adjust(out['p'].values[1:])
    return out


def consistency_stats(trials):
    """Summary and block comparison with rating outliers excluded and included."""
    tables, summaries, tests = {}, [], []
    for label, pairs in [('excluded', None), ('included', [])]:
        rho, per = block_tables(C.drop_outlier_pairs(trials, pairs))
        tables[label] = rho, per
        summaries.append(summarize(rho, per).assign(outlier_pairs=label))
        tests.append(compare_blocks(per).assign(outlier_pairs=label))
    return tables, pd.concat(summaries), pd.concat(tests)


# ── B. finger size ───────────────────────────────────────────────────────────

def fingerpad_vs_force(trials):
    """Per-participant fingerpad area and median force; Spearman per force component."""
    area = pd.read_csv(AREA_CSV).set_index('Subject')['Area_cm2']
    per = trials.groupby('Subject')[list(FORCES)].median().join(area, how='inner')
    stats = pd.DataFrame([{'force': FORCES[f], 'n': len(per),
                           **dict(zip(['rho', 'p'], spearmanr(per['Area_cm2'], per[f])))}
                          for f in FORCES])
    return per, stats


# ── figures ──────────────────────────────────────────────────────────────────

def _heatmap(ax, rho, title):
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('0.92')
    im = ax.imshow(rho.values, cmap=cmap, vmin=-1, vmax=1)
    labels = [s.replace('Subject', 'S') for s in rho.index]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=5)
    ax.set_yticklabels(labels, fontsize=5)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def _strip(ax, x, vals, color, filled=True, seed=0):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    jit = np.random.default_rng(seed).uniform(-0.07, 0.07, len(vals))
    ax.scatter(x + jit, vals, s=7, linewidths=0.6, zorder=3,
               color=color if filled else 'none', edgecolors=color)
    ax.plot([x - 0.15, x + 0.15], [np.median(vals)] * 2, color='k', lw=1.5, zorder=4)


def plot_consistency(rho, per, tests):
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.1, 1], hspace=0.38, wspace=1.2)
    for i, b in enumerate(C.BLOCKS):
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        med = np.nanmedian(off_diagonal(rho[b]))
        im = _heatmap(ax, rho[b], f'{C.BLOCK_NAMES[b]} (median $\\rho$={med:.2f})')
    cb = fig.colorbar(im, cax=ax.inset_axes([1.04, 0, 0.05, 1]))
    cb.set_label('Spearman $\\rho$', fontsize=7)
    fig.text(0.07, 0.9, 'A', fontsize=10, weight='bold')

    ax = fig.add_subplot(gs[1, :3])
    ax.text(-0.15, 1.0, 'B', transform=ax.transAxes, fontsize=10, weight='bold')
    for i, b in enumerate(C.BLOCKS):
        off = off_diagonal(rho[b])
        off = off[np.isfinite(off)]
        parts = ax.violinplot(off, [i], widths=0.6, showextrema=False)
        parts['bodies'][0].set(facecolor=BLOCK_COLORS[b], alpha=0.35, edgecolor='none')
        _strip(ax, i, off, BLOCK_COLORS[b], seed=i)
    ax.set_xticks(range(3))
    ax.set_xticklabels([C.BLOCK_NAMES[b] for b in C.BLOCKS])
    ax.set_ylabel('Pairwise inter-subject $\\rho$')
    ax.axhline(0, color='0.6', lw=0.6, ls='--')
    ax.set_ylim(-1.05, 1.05)

    ax = fig.add_subplot(gs[1, 3:])
    ax.text(-0.15, 1.0, 'C', transform=ax.transAxes, fontsize=10, weight='bold')
    for i, b in enumerate(C.BLOCKS):
        d = per.loc[b]
        for _, r in d.dropna().iterrows():
            ax.plot([i - 0.18, i + 0.18], [r['loo_isc'], r['within']], color='0.8', lw=0.4)
        _strip(ax, i - 0.18, d['loo_isc'], BLOCK_COLORS[b], seed=i)
        _strip(ax, i + 0.18, d['within'], BLOCK_COLORS[b], filled=False, seed=i + 3)
    t = tests.set_index('comparison')
    brackets = {'H-S': (-0.18, 0.76, 1.03), 'S-R': (0.88, 1.82, 1.03), 'H-R': (-0.18, 1.82, 1.13)}
    for pair, (x0, x1, y) in brackets.items():
        ax.plot([x0, x0, x1, x1], [y - 0.02, y, y, y - 0.02], color='k', lw=0.6)
        ax.text((x0 + x1) / 2, y, p_label(t.loc[pair, 'q'], 'q'), ha='center',
                va='bottom', fontsize=5.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([C.BLOCK_NAMES[b] for b in C.BLOCKS])
    ax.set_ylabel('Spearman $\\rho$')
    ax.set_ylim(0, 1.22)
    ax.legend(handles=[plt.Line2D([], [], marker='o', lw=0, ms=3, color='0.3',
                                  label='Between subjects (LOO-ISC)'),
                       plt.Line2D([], [], marker='o', lw=0, ms=3, mfc='none', color='0.3',
                                  label='Within subject (repetitions)')],
              frameon=False, fontsize=5.5, loc='lower right')
    return C.savefig(fig, 'intersubject_rating_correlations', ANALYSIS)


def plot_fingerpad(per, stats):
    fig, axs = plt.subplots(1, 2, figsize=(3.6, 2.0))
    s = stats.set_index('force')
    for ax, (col, name) in zip(axs, FORCES.items()):
        ax.scatter(per['Area_cm2'], per[col], s=8, color='k', linewidths=0)
        ax.set_xlabel('Fingerpad area (cm$^2$)')
        ax.set_ylabel(f'Median {name} force (N)')
        ax.set_ylim(bottom=0)
        ax.set_title(f"$\\rho$={s.loc[name, 'rho']:.2f}, {p_label(s.loc[name, 'p'])}, "
                     f"N={s.loc[name, 'n']}", fontsize=6)
    fig.tight_layout()
    return C.savefig(fig, 'fingerpad_vs_force', ANALYSIS)


def main():
    trials = C.load_force_trials()
    out = C.fig_dir(ANALYSIS)
    tables, summary, tests = consistency_stats(trials)
    rho, per = tables['excluded']
    summary.to_csv(os.path.join(out, 'isc_summary.csv'), index=False)
    tests.to_csv(os.path.join(out, 'isc_block_tests.csv'), index=False)
    per.reset_index().to_csv(os.path.join(out, 'isc_per_subject.csv'), index=False)
    pd.concat(rho, names=['Block', 'Subject']).to_csv(os.path.join(out, 'isc_matrices.csv'))
    print(summary.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    plot_consistency(rho, per, tests[tests['outlier_pairs'] == 'excluded'])

    fp, fp_stats = fingerpad_vs_force(trials)
    fp_stats.to_csv(os.path.join(out, 'fingerpad_vs_force.csv'), index=False)
    print(fp_stats.round(4).to_string(index=False))
    plot_fingerpad(fp, fp_stats)


if __name__ == '__main__':
    main()
