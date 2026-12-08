"""
friction_texture_level.py -- Figure 5: texture-level relationship between the
friction coefficient and the slipperiness (A) and roughness (B) ratings, and
the statistics reported with it.

A trial's friction is the speed-controlled dynamic friction coefficient of
friction_trials.load_friction_trials, paired with the rating of the same trial.
The trial set excludes the rating outliers and the Tukey friction outliers
within block.

1. Coverage of the friction estimate (share of S and R trials with friction).
2. Texture level (Figure 3 pipeline): friction coefficient and the 0-1
   normalized rating as measured, fingertip speed z-scored within participant;
   averaged per participant x texture, then per texture; Pearson r, LOO cv-R2
   and permutation p. Per-participant Spearman rho on texture means, Wilcoxon
   vs 0.
3. Slipperiness block: r(speed, rating) vs r(speed, -friction) on the same
   texture means (Williams' test for dependent correlations); per participant,
   paired Wilcoxon of the two rho.

Writes Figure 5 (vector PDF) and the statistics CSVs to OUTPUT_DIR/Figure_5/.
"""
import io
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from config import FRICTION_LONG_TABLE  # noqa: E402
from shared import common as C  # noqa: E402
from shared.regression_utils import (zscore_per_subject, texture_level_mean_sem,  # noqa: E402
                                     cv_r2_and_permutation_p, pearson_r)
from Figure_5.friction_trials import (SPEED_COL, TASKS, drop_tukey_outliers,  # noqa: E402
                                      load_friction_trials)

FOLDER = 'Figure_5'
FRICTION, SPEED = 'Friction', SPEED_COL


# ── data ─────────────────────────────────────────────────────────────────────

def _via_csv(df):
    """
    The frame written to and read back from CSV, as the published run passed the
    cached trial tables to the loader. The round trip moves some ratings by one
    ulp, which decides ties in the per-participant Spearman rho; kept so those
    values are reproduced exactly.
    """
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def friction_trials():
    """Every trial with a friction estimate (on the cached trial tables)."""
    keys = ['Session', 'Trial', 'Texture', 'Block Type']
    d = load_friction_trials(FRICTION_LONG_TABLE,
                             _via_csv(C.load_force_trials()[keys + [C.RATING]]),
                             _via_csv(C.load_image_trials()[keys + [SPEED]]))
    return d.rename(columns={'rating': C.RATING})


def figure5_trial_set(fr):
    """Positive friction; rating outliers and Tukey friction outliers (within block) removed."""
    d = fr.dropna(subset=[FRICTION, C.RATING])
    return drop_tukey_outliers(C.drop_outlier_pairs(d[d[FRICTION] > 0]))


def coverage(fr):
    """Trials with a friction estimate, of all S and R trials, per participant and block."""
    trials = C.load_force_trials()
    trials = trials[trials['Block Type'].isin(TASKS)]
    cov = pd.DataFrame({'n_trials': trials.groupby(['Subject', 'Block Type']).size(),
                        'n_friction': fr.groupby(['Subject', 'Block Type']).size()})
    cov = cov.fillna(0).astype(int).reset_index()
    total = cov.groupby('Block Type')[['n_trials', 'n_friction']].sum().reset_index()
    cov = pd.concat([cov, total.assign(Subject='All'),
                     total.sum().to_frame().T.assign(Subject='All', **{'Block Type': 'S+R'})])
    cov['pct'] = 100 * cov['n_friction'] / cov['n_trials']
    return cov


# ── statistics ───────────────────────────────────────────────────────────────

def texture_means(d):
    """
    Figure 3 aggregation: mean per participant x texture, then per texture, of
    friction and rating as measured and of speed z-scored within participant.
    """
    def one(c):
        if c != SPEED:
            return texture_level_mean_sem(d, 'Texture', 'Subject', c)
        return texture_level_mean_sem(zscore_per_subject(d, 'Subject', c, out_col='_z'),
                                      'Texture', 'Subject', '_z')
    return pd.concat({c: one(c) for c in [FRICTION, C.RATING, SPEED]}, axis=1)


def texture_stats(tex, x, y):
    """Pearson r, LOO cv-R2 and permutation p between texture means (x predicts y)."""
    a, b = tex[(x, 'mean')].values, tex[(y, 'mean')].values
    cv_r2, p = cv_r2_and_permutation_p(a, b, n_perm=1000, seed=0)
    return {'x': x, 'y': y, 'r': pearson_r(a, b), 'cv_r2': cv_r2, 'p_perm': p,
            'n_textures': len(tex)}


def subject_rho(d, x, y):
    """Per-participant Spearman rho between texture means of x and y."""
    tex = d.groupby(['Subject', 'Texture'])[[x, y]].mean()
    return tex.groupby('Subject').apply(lambda t: t[x].corr(t[y], method='spearman'))


def williams_test(r12, r13, r23, n):
    """Williams' t (Steiger 1980, eq. 14) for r12 vs r13, which share variable 1."""
    det = 1 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    rbar = (r12 + r13) / 2
    t = (r12 - r13) * np.sqrt((n - 1) * (1 + r23) / (
        2 * det * (n - 1) / (n - 3) + rbar ** 2 * (1 - r23) ** 3))
    return t, 2 * stats.t.sf(abs(t), n - 3)


def friction_rating(d):
    """Texture-level and per-participant friction-rating statistics for S and R."""
    tex, rows, rhos = {}, [], []
    for b in TASKS:
        g = d[d['Block Type'] == b]
        tex[b] = texture_means(g)
        rho = subject_rho(g, FRICTION, C.RATING)
        rows.append({'Block': b, **texture_stats(tex[b], C.RATING, FRICTION),
                     'n_subjects': len(rho), 'median_subject_rho': rho.median(),
                     'p_subject_rho_wilcoxon': stats.wilcoxon(rho.dropna()).pvalue})
        rhos.append(rho.rename('rho').reset_index().assign(Block=b))
    return tex, pd.DataFrame(rows), pd.concat(rhos, ignore_index=True)


def speed_comparison(d, tex):
    """Slipperiness: speed vs rating and speed vs friction, texture level and per participant."""
    st = [texture_stats(tex, C.RATING, SPEED), texture_stats(tex, FRICTION, SPEED)]
    r12, r13 = st[0]['r'], -st[1]['r']  # speed vs rating, speed vs -friction
    r23 = -pearson_r(tex[(C.RATING, 'mean')], tex[(FRICTION, 'mean')])
    t, p = williams_test(r12, r13, r23, len(tex))
    g = d[d['Block Type'] == 'S']
    rho = pd.DataFrame({'rating': subject_rho(g, SPEED, C.RATING),
                        'neg_friction': -subject_rho(g, SPEED, FRICTION)}).dropna()
    summary = pd.DataFrame([{
        'r_speed_rating': r12, 'r_speed_neg_friction': r13, 'r_rating_neg_friction': r23,
        'williams_t': t, 'williams_p': p, 'n_textures': len(tex),
        'median_rho_speed_rating': rho['rating'].median(),
        'median_rho_speed_neg_friction': rho['neg_friction'].median(),
        'p_paired_wilcoxon': stats.wilcoxon(rho['rating'], rho['neg_friction']).pvalue,
        'n_subjects': len(rho)}])
    return pd.DataFrame(st), summary, rho


# ── figure ───────────────────────────────────────────────────────────────────

def _limits(panels, var):
    """Common axis range for `var` over all panels (texture means +/- SEM), 5% margin."""
    lo, hi = [], []
    for t, _, x, y, *_ in panels:
        for v in (x, y):
            if v == var:
                lo.append((t[(v, 'mean')] - t[(v, 'sem')]).min())
                hi.append((t[(v, 'mean')] + t[(v, 'sem')]).max())
    lo, hi = min(lo), max(hi)
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def plot_texture_level(tex, fr_stats):
    """
    Figure 5: texture means +/- SEM across participants of the friction
    coefficient vs the 0-1 rating, OLS line, stats. Friction has the same range
    in both panels, ratings span 0-1.
    """
    fig, axs = plt.subplots(1, 2, figsize=(3.6, 2.3))
    fs = fr_stats.set_index('Block')
    panels = [(tex['S'], fs.loc['S'], C.RATING, FRICTION, 'Slipperiness rating', '#0072B2'),
              (tex['R'], fs.loc['R'], C.RATING, FRICTION, 'Roughness rating', '#2F5D50')]
    lims = {C.RATING: (0, 1), FRICTION: _limits(panels, FRICTION)}
    for ax, letter, (t, st, x, y, rating_name, col) in zip(axs, 'AB', panels):
        xm, ym = t[(x, 'mean')], t[(y, 'mean')]
        ax.errorbar(xm, ym, xerr=t[(x, 'sem')], yerr=t[(y, 'sem')], fmt='o', ms=3,
                    color=col, ecolor='0.6', elinewidth=0.5, capsize=1.5)
        fit = stats.linregress(xm, ym)
        xr = np.array([xm.min(), xm.max()])
        ax.plot(xr, fit.intercept + fit.slope * xr, color='k', lw=0.8)
        ax.set_title(f"r={st['r']:.2f}, $r^2_{{cv}}$={st['cv_r2']:.2f}, "
                     f"{C.p_label(st['p_perm'])}", fontsize=6)
        ax.set_xlabel(rating_name)
        ax.set_ylabel('Friction coefficient')
        ax.set_xlim(lims[x])
        ax.set_ylim(lims[y])
        ax.set_box_aspect(1)
        ax.text(-0.35, 1.08, letter, transform=ax.transAxes, fontsize=10, weight='bold')
    fig.tight_layout()
    return C.savefig(fig, 'friction_texture_level', FOLDER)


def main():
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    fr = friction_trials()
    d = figure5_trial_set(fr)
    tex, fr_stats, fr_rhos = friction_rating(d)
    sp_stats, sp_summary, sp_rhos = speed_comparison(d, tex['S'])
    for name, df in [('friction_coverage', coverage(fr)),
                     ('friction_texture_level', fr_stats),
                     ('friction_subject_rho', fr_rhos),
                     ('speed_texture_level', sp_stats),
                     ('speed_rating_vs_friction', sp_summary),
                     ('speed_subject_rho', sp_rhos.reset_index())]:
        C.save_csv(df, name, FOLDER)
        print(df.round(4).to_string(index=False))
    plot_texture_level(tex, fr_stats)


if __name__ == '__main__':
    main()
