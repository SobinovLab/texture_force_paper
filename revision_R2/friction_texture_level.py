"""
friction_texture_level.py -- R3 Q7, R1, R2 point 4: the friction-rating
relationship of Figure 5 at the texture level, and fingertip speed vs rated and
physical slipperiness.

A trial's friction is the speed-controlled dynamic friction coefficient of
Data_Generation_Figure_5.load_friction_trials (mean of the per-speed-bin median
Ft/Fn over the 0-30 cm/s bins of friction/Multiprocessing.py), paired with the
rating of the same trial. The trial set excludes the rating outliers and the
Tukey friction outliers within block (_drop_tukey_outliers).

1. Coverage of the friction estimate, trial-level Spearman per block, and a
   rebuild of the published Figure 5 points as a check (published_points).
2. Texture level (Figure 3 pipeline): friction, rating and speed z-scored within
   participant, averaged per participant x texture, then per texture; Pearson r,
   LOO cv-R2 and permutation p. Per-participant Spearman rho on texture means,
   Wilcoxon vs 0.
3. Slipperiness block: r(speed, rating) vs r(speed, -friction) on the same
   texture means (Williams' test for dependent correlations); per participant,
   paired Wilcoxon of the two rho.

Writes a vector PDF and small stats CSVs to FIG_ROOT/friction_texture_level/.
"""
import io
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

import common as C
from config import FRICTION_LONG_TABLE
from Data_Generation_Figure_5 import (SPEED_COL, TASKS, _drop_tukey_outliers,
                                      load_friction_trials)
from early_late import p_label
from regression_utils import (zscore_per_subject, texture_level_mean_sem,
                              cv_r2_and_permutation_p, pearson_r)

ANALYSIS = 'friction_texture_level'
FRICTION_TABLE = os.environ.get('TEXTURE_FORCE_FRICTION', FRICTION_LONG_TABLE)
FRICTION, SPEED = 'Friction', SPEED_COL


# ── data ─────────────────────────────────────────────────────────────────────

def _csv_buffer(df):
    """In-memory CSV of a cached frame, for loaders that expect a CSV path."""
    return io.StringIO(df.to_csv(index=False))


def friction_trials():
    """Every trial with a friction estimate (Figure 5 loader on the cached trial tables)."""
    keys = ['Session', 'Trial', 'Texture', 'Block Type']
    force = C.load_force_trials()[keys + [C.RATING]]
    image = C.load_image_trials()[keys + [SPEED]]
    d = load_friction_trials(FRICTION_TABLE, _csv_buffer(force), _csv_buffer(image))
    return d.rename(columns={'rating': C.RATING})


def figure5_trial_set(fr):
    """Positive friction; rating outliers and Tukey friction outliers (within block) removed."""
    d = fr.dropna(subset=[FRICTION, C.RATING])
    return _drop_tukey_outliers(C.drop_outlier_pairs(d[d[FRICTION] > 0]))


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


def published_points(fr):
    """
    Rebuild of the published Figure 5 (friction/Multiprocessing.py,
    mu_rating_at_speed_range): one point per participant x texture, friction
    averaged over the participant's S and R trials of the texture, rating =
    bin-weighted mean within block, Tukey fences on both axes, Pearson r.
    """
    x = fr.groupby(['Subject', 'Texture'])[FRICTION].mean()
    bins = C.load_force_bins(['Session', 'Texture', 'Block Type', C.RATING])
    rows = []
    for b in TASKS:
        y = bins[bins['Block Type'] == b].groupby(['Subject', 'Texture'])[C.RATING].mean()
        d = C.drop_outlier_pairs(pd.concat([x, y], axis=1, join='inner').dropna()
                                 .reset_index().assign(**{'Block Type': b}))
        keep = _drop_tukey_outliers(d, FRICTION).index.intersection(
            _drop_tukey_outliers(d, C.RATING).index)
        r = stats.linregress(d.loc[keep, FRICTION], d.loc[keep, C.RATING])
        rows.append({'Block': b, 'n_points': len(keep),
                     'n_subjects': d.loc[keep, 'Subject'].nunique(),
                     'r': r.rvalue, 'p': r.pvalue})
    return pd.DataFrame(rows)


# ── statistics ───────────────────────────────────────────────────────────────

def trial_level(d):
    """Trial-level Spearman between friction and rating per block."""
    return pd.DataFrame([{'Block': b, 'n_trials': len(g), 'n_subjects': g['Subject'].nunique(),
                          **dict(zip(['rho', 'p'], stats.spearmanr(g[FRICTION], g[C.RATING])))}
                         for b, g in d.groupby('Block Type')])


def texture_means(d, cols, raw=()):
    """
    Figure 3 aggregation: mean per participant x texture, then per texture, of
    each column z-scored within participant (columns in `raw` are not z-scored).
    """
    def one(c):
        if c in raw:
            return texture_level_mean_sem(d, 'Texture', 'Subject', c)
        return texture_level_mean_sem(zscore_per_subject(d, 'Subject', c, out_col='_z'),
                                      'Texture', 'Subject', '_z')
    return pd.concat({c: one(c) for c in cols}, axis=1)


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


def friction_rating(d, raw=()):
    """Texture-level and per-participant friction-rating statistics for S and R."""
    tex, rows, rhos = {}, [], []
    for b in TASKS:
        g = d[d['Block Type'] == b]
        tex[b] = texture_means(g, [FRICTION, C.RATING, SPEED], raw)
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

def _texture_panel(ax, tex, st, x, y, color):
    """Figure 3 style: texture means +/- SEM across participants, OLS line, stats."""
    xm, ym = tex[(x, 'mean')], tex[(y, 'mean')]
    ax.errorbar(xm, ym, xerr=tex[(x, 'sem')], yerr=tex[(y, 'sem')], fmt='o', ms=3,
                color=color, ecolor='0.6', elinewidth=0.5, capsize=1.5)
    fit = stats.linregress(xm, ym)
    xr = np.array([xm.min(), xm.max()])
    ax.plot(xr, fit.intercept + fit.slope * xr, color='k', lw=0.8)
    return f"r={st['r']:.2f}, $r^2_{{cv}}$={st['cv_r2']:.2f}, {p_label(st['p_perm'])}"


LABELS = {False: {C.RATING: '{} (z)', FRICTION: 'Friction (z)', SPEED: 'Speed (z)'},
          True: {C.RATING: '{}', FRICTION: 'Friction coefficient', SPEED: 'Speed (z)'}}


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


def plot_texture_level(tex, fr_stats, sp_stats, sp_summary, name, absolute=False):
    """
    Figure 5. z-scored version: every axis has the same range. Absolute version
    (raw friction, 0-1 ratings as in Figure 3, z-scored speed): each variable
    has the same range in every panel, ratings span 0-1.
    """
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    fs = fr_stats.set_index('Block')
    s_col, r_col = '#0072B2', '#2F5D50'
    panels = [(tex['S'], fs.loc['S'], C.RATING, FRICTION, 'Slipperiness rating', s_col),
              (tex['R'], fs.loc['R'], C.RATING, FRICTION, 'Roughness rating', r_col),
              (tex['S'], sp_stats.iloc[0], C.RATING, SPEED, 'Slipperiness rating', s_col),
              (tex['S'], sp_stats.iloc[1], FRICTION, SPEED, None, s_col)]
    variables = (C.RATING, FRICTION, SPEED)
    if absolute:
        lims = {v: _limits(panels, v) for v in variables}
        lims[C.RATING] = (0, 1)
    else:
        common = _limits([(t, s, x, y) for t, s, x, y, *_ in panels], C.RATING)
        for v in (FRICTION, SPEED):
            lo, hi = _limits(panels, v)
            common = (min(common[0], lo), max(common[1], hi))
        lims = dict.fromkeys(variables, common)
    lab = LABELS[absolute]
    for ax, letter, (t, st, x, y, rating_name, col) in zip(axs, 'ABCD', panels):
        title = _texture_panel(ax, t, st, x, y, col)
        if letter == 'D':
            title += f"\nC vs D (Williams): {p_label(sp_summary['williams_p'].iloc[0])}"
        ax.set_title(title, fontsize=6)
        ax.set_xlabel(lab[x].format(rating_name) if x == C.RATING else lab[x])
        ax.set_ylabel(lab[y])
        ax.set_xlim(lims[x]); ax.set_ylim(lims[y])
        ax.set_box_aspect(1)
        ax.text(-0.35, 1.08, letter, transform=ax.transAxes, fontsize=10, weight='bold')
    fig.tight_layout()
    return C.savefig(fig, name, ANALYSIS)


def main():
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    out = C.fig_dir(ANALYSIS)
    fr = friction_trials()
    d = figure5_trial_set(fr)
    cov, trial, pub = coverage(fr), trial_level(d), published_points(fr)
    tex, fr_stats, fr_rhos = friction_rating(d)
    sp_stats, sp_summary, sp_rhos = speed_comparison(d, tex['S'])
    for name, df in [('friction_coverage', cov), ('friction_trial_level', trial),
                     ('friction_published_check', pub), ('friction_texture_level', fr_stats),
                     ('friction_subject_rho', fr_rhos), ('speed_texture_level', sp_stats),
                     ('speed_rating_vs_friction', sp_summary),
                     ('speed_subject_rho', sp_rhos.reset_index())]:
        df.to_csv(os.path.join(out, f'{name}.csv'), index=False)
        print(name, df.round(4).to_string(index=False), sep='\n')
    plot_texture_level(tex, fr_stats, sp_stats, sp_summary, 'friction_texture_level')

    # copy with absolute friction and 0-1 ratings (speed stays z-scored, as in Figure 3)
    tex_a, fr_stats_a, _ = friction_rating(d, raw=(FRICTION, C.RATING))
    sp_stats_a, sp_summary_a, _ = speed_comparison(d, tex_a['S'])
    for name, df in [('friction_texture_level_absolute', fr_stats_a),
                     ('speed_texture_level_absolute', sp_stats_a),
                     ('speed_rating_vs_friction_absolute', sp_summary_a)]:
        df.to_csv(os.path.join(out, f'{name}.csv'), index=False)
        print(name, df.round(4).to_string(index=False), sep='\n')
    plot_texture_level(tex_a, fr_stats_a, sp_stats_a, sp_summary_a,
                       'friction_texture_level_absolute', absolute=True)


if __name__ == '__main__':
    main()
