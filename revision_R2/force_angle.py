"""
force_angle.py -- R2 points 1-2: elevation angle of the fingertip force vector.

theta = atan2(Fn, Ft) per 20-ms bin (90 deg = pure normal press, 0 deg = purely
tangential). Only loaded bins (Fn >= MIN_FN = 0.2 N) enter, so near-zero
forces with noise-dominated direction are excluded; the threshold is absolute
and identical in every block, so the block comparison is not tied to each
trial's peak force (a relative threshold would discard far more of the
high-force hardness trials). Per trial: the median theta
and theta at the bin of peak Fn (press angle), over the whole contact and over
its first/last 1 s (early_late windows; trials with < 2 s contact excluded).

    1. Figure 2-style block descriptives and paired block comparisons
    2. theta vs normal force, across and within trials
    3. per-texture theta in hardness trials; crossed Subject x Texture model
    4. Figure 3 texture-level pipeline and between/within-texture mixed model
       against ratings (reliability outliers excluded; 1-3 keep everyone)
    5. azimuth of the tangential force at peak Fn relative to the finger axis,
       after calibrating sensor axes to image axes per participant from the
       S/R swipes (kinetic friction is parallel to the sliding direction)

Writes vector PDFs and small stats CSVs to FIG_ROOT/force_angle/.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon, circmean

import common as C
import early_late as el
from regression_utils import wilcoxon_p_and_rank_biserial_r
from revision_utils import bh_adjust, get_iqr
from Data_Generation_MixedModels import (run_rating_models, fit_crossed,
                                         variance_summary, lrt_drop_component)

ANALYSIS = 'force_angle'
MIN_FN = 0.2  # N
WINDOWS = ['all', 'first', 'last']
WIN_LABELS = {'all': 'Whole trial', **el.WIN_LABELS}
WIN_COLORS = {'all': '0.6', **el.WIN_COLORS}
ANGLES = {'theta_median': 'median $\\theta$', 'theta_press': 'press $\\theta$'}
PAIRS = [('H', 'S'), ('S', 'R'), ('H', 'R')]  # Figure 2 brackets
VEL_HALF = 5       # bins: fingertip velocity by centred difference over 0.2 s
MIN_SPEED = 3.0    # image units/s: sliding bins used for the calibration
LAGS = range(-10, 11)  # bins, image vs force lag check
KP = {f'{a}{k}': f'Bin Median {a} coord keypoint_{k}' for a in 'XY' for k in (5, 8)}


def save_csv(df, name):
    path = os.path.join(C.fig_dir(ANALYSIS), f'{name}.csv')
    df.to_csv(path, index=False)
    print(f'saved {path}')


def med_iqr(x):
    """(median, q1, q3), NaN-safe."""
    return (np.nanmedian(x), *get_iqr(x))


# ── angle per bin and per trial ──────────────────────────────────────────────

def load_force():
    """Contact-period force bins with the per-bin elevation angle (deg)."""
    f = C.load_force_bins(['Session', 'Trial', 'Texture', 'Block Type', C.RATING,
                           'Bin Start Times', C.FN, C.FT, C.FX, C.FY, 'Total_Time_Trial'])
    f['theta'] = np.degrees(np.arctan2(f[C.FN], f[C.FT]))
    return f


def trial_angles(g):
    """Median and press theta, median/peak Fn and within-trial rho(theta, Fn)."""
    ld = g[g[C.FN] >= MIN_FN]
    out = dict.fromkeys(['theta_median', 'theta_press', 'max_fn', 'rho_bins'], np.nan)
    out['median_fn'] = g[C.FN].median()
    if len(ld):
        out.update(theta_median=ld['theta'].median(), max_fn=ld[C.FN].max(),
                   theta_press=ld.loc[ld[C.FN].idxmax(), 'theta'])
    if len(ld) >= 10:
        out['rho_bins'] = spearmanr(ld['theta'], ld[C.FN])[0]
    return pd.Series(out)


def angle_table(force, which):
    """One row per trial with trial_angles() over a contact window."""
    if which != 'all':
        force = force[force['Total_Time_Trial'] >= el.bac.MIN_CONTACT_SEC]
    by = force.groupby(C.KEYS)
    out = by.apply(lambda g: trial_angles(C.contact_window(g, which)),
                   include_groups=False)
    out[C.RATING] = by[C.RATING].first()
    return out.reset_index()


# ── 1-2: blocks and normal force (all participants) ──────────────────────────

def block_summary(trials):
    """Median [IQR] of theta per block over trials and over per-subject medians."""
    rows = []
    for var in ANGLES:
        subj = trials.groupby(['Block Type', 'Subject'])[var].median()
        for b in C.BLOCKS:
            t = trials.loc[trials['Block Type'] == b, var]
            rows.append({'Variable': var, 'Block': b, 'n_trials': t.notna().sum(),
                         **dict(zip(['trials_median', 'trials_q1', 'trials_q3'], med_iqr(t))),
                         **dict(zip(['subj_median', 'subj_q1', 'subj_q3'], med_iqr(subj[b])))})
    return pd.DataFrame(rows)


def block_tests(trials):
    """Figure 2 test: Wilcoxon + rank-biserial r on per-subject medians, BH over pairs."""
    rows = []
    for var in ANGLES:
        piv = trials.groupby(['Subject', 'Block Type'])[var].median().unstack()
        res = [(a, b, *wilcoxon_p_and_rank_biserial_r(piv[a], piv[b])) for a, b in PAIRS]
        q = bh_adjust([r[2] for r in res])
        rows += [{'Variable': var, 'Pair': f'{a}-{b}', 'p': p, 'q': qi, 'r_rb': r,
                  'n_subjects': piv[[a, b]].dropna().shape[0]}
                 for (a, b, p, r), qi in zip(res, q)]
    return pd.DataFrame(rows)


def force_relation(trials):
    """
    Per subject and block: Spearman rho(trial median theta, trial median Fn), and
    the median within-trial rho(theta, Fn) over loaded bins; Wilcoxon vs 0, BH.
    """
    rows = []
    for b in C.BLOCKS:
        t = trials[trials['Block Type'] == b]
        per = pd.DataFrame({
            'across_trials': t.groupby('Subject').apply(
                lambda g: spearmanr(g['theta_median'], g['median_fn'], nan_policy='omit')[0],
                include_groups=False),
            'within_trials': t.groupby('Subject')['rho_bins'].median()})
        rows += [{'Block': b, 'Level': lvl, 'median_rho': per[lvl].median(),
                  'q1': per[lvl].quantile(.25), 'q3': per[lvl].quantile(.75),
                  'n_subjects': per[lvl].notna().sum(),
                  'p': wilcoxon(per[lvl].dropna()).pvalue} for lvl in per]
    out = pd.DataFrame(rows)
    out['q'] = bh_adjust(out['p'].values)
    return out


# ── 3: textures in the hardness block (all participants) ─────────────────────

def texture_table(h):
    """Per-texture theta median [IQR] in H trials, sorted by mean hardness rating."""
    rating = C.drop_outlier_pairs(h).groupby('Texture')[C.RATING].mean()
    rows = []
    for tex, g in h.groupby('Texture'):
        row = {'Texture': tex, 'Name': C.TEXTURE_NAMES[tex], 'mean_rating': rating[tex],
               'n_trials': len(g), 'median_max_fn': g['max_fn'].median()}
        for var in ANGLES:
            row.update(zip([f'{var}_median', f'{var}_q1', f'{var}_q3'], med_iqr(g[var])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values('mean_rating', ignore_index=True)


def texture_dependence(h):
    """theta ~ 1 + (1|Subject) + (1|Texture): variance shares and LRT for Texture."""
    rows = []
    for var in ANGLES:
        d = h[['Subject', 'Texture', var]].dropna().rename(columns={var: 'y'})
        res, names = fit_crossed(d, 'y ~ 1')
        vs = variance_summary(res, names, var)
        rows.append({'Variable': var, 'intercept': res.params['Intercept'],
                     **{k: vs[k] for k in ['Var Subject', 'Var Texture', 'Residual var',
                                           'ICC Subject', 'ICC Texture']},
                     **lrt_drop_component(d, 'y ~ 1', drop='Texture')})
    return pd.DataFrame(rows)


# ── 4: ratings (reliability outliers excluded) ───────────────────────────────

def rating_stats(tables):
    """Figure 3 texture-level pipeline per block, window and angle."""
    stats, tex = [], []
    for b in C.BLOCKS:
        for w in WINDOWS:
            df = C.drop_outlier_pairs(tables[w][tables[w]['Block Type'] == b])
            for var in ANGLES:
                t, st = el.texture_level(df, var)
                stats.append({'Block': b, 'Window': w, 'Variable': var, **st})
                tex.append(t.reset_index().assign(Block=b, Window=w, Variable=var))
    stats = pd.DataFrame(stats)
    stats['q_perm'] = bh_adjust(stats['p_perm'].values)
    return stats, pd.concat(tex, ignore_index=True)


# ── 5: azimuth relative to the finger ────────────────────────────────────────

def onset_index(df):
    """Bin index from contact onset: aligns the force and camera clocks of a trial."""
    t0 = df.groupby(C.KEYS)['Bin Start Times'].transform('min')
    return df.assign(k=np.round((df['Bin Start Times'] - t0) / C.BIN_S).astype(int))


def image_kinematics():
    """Fingertip velocity direction/speed and finger-axis direction (MCP -> tip), rad."""
    im = C.load_image_bins(['Session', 'Trial', 'Texture', 'Block Type',
                            'Bin Start Times', *KP.values()])
    im = onset_index(im.sort_values(C.KEYS + ['Bin Start Times'], ignore_index=True))
    g = im.groupby(C.KEYS)
    v = {a: (g[KP[f'{a}8']].shift(-VEL_HALF) - g[KP[f'{a}8']].shift(VEL_HALF))
         / (2 * VEL_HALF * C.BIN_S) for a in 'XY'}
    return im[C.KEYS + ['k']].assign(
        vel_dir=np.arctan2(v['Y'], v['X']), speed=np.hypot(v['X'], v['Y']),
        axis_dir=np.arctan2(im[KP['Y8']] - im[KP['Y5']], im[KP['X8']] - im[KP['X5']]))


def sliding_bins(force, kin, blocks, lag=0):
    """Force bins with Ft, Fn >= MIN_FN paired with sliding image bins (k shifted by lag)."""
    f = force[force['Block Type'].isin(blocks) & (force[C.FT] >= MIN_FN)
              & (force[C.FN] >= MIN_FN)]
    i = kin[kin['Block Type'].isin(blocks) & (kin['speed'] >= MIN_SPEED)]
    m = f[C.KEYS + ['k', C.FX, C.FY]].merge(
        i[C.KEYS + ['k', 'vel_dir']].assign(k=i['k'] - lag), on=C.KEYS + ['k'])
    return m.assign(force_dir=np.arctan2(m[C.FY], m[C.FX]))


def fit_mapping(m, s=None):
    """
    Image azimuth = phi_subject + s * sensor azimuth. The reflection s (+1/-1)
    is common to all participants (chosen by the mean resultant length R);
    phi is fitted per participant. Returns (s, DataFrame[R, phi, n_bins]).
    """
    fits = {}
    for sign in ([s] if s else [1, -1]):
        z = pd.Series(np.exp(1j * (m['vel_dir'] - sign * m['force_dir'])).values)
        mz = z.groupby(m['Subject'].values).mean()
        fits[sign] = pd.DataFrame({'R': np.abs(mz), 'phi': np.angle(mz),
                                   'n_bins': z.groupby(m['Subject'].values).size()})
    s = max(fits, key=lambda k: fits[k]['R'].mean())
    return s, fits[s]


def circ_corr(a, b):
    """Jammalamadaka-SenGupta circular correlation."""
    sa, sb = np.sin(a - circmean(a)), np.sin(b - circmean(b))
    return np.sum(sa * sb) / np.sqrt(np.sum(sa ** 2) * np.sum(sb ** 2))


def wrap(a):
    return np.angle(np.exp(1j * a))


def map_azimuth(df, fit, s):
    """Sensor azimuth of (Fx, Fy) mapped into image coordinates (rad)."""
    return fit['phi'].reindex(df['Subject']).values + s * np.arctan2(df[C.FY], df[C.FX]).values


def calibrate(force, kin):
    """
    Per-participant sensor->image mapping from S/R swipes. Checks: pooled mean R
    over lags of +-10 bins, R with the other reflection, and phi refitted on the
    hardness block's own sliding bins.
    """
    lags = pd.DataFrame({'lag_bins': LAGS, 'mean_R': [
        fit_mapping(sliding_bins(force, kin, ['S', 'R'], lag))[1]['R'].mean()
        for lag in LAGS]})
    m = sliding_bins(force, kin, ['S', 'R'])
    s, fit = fit_mapping(m)
    m['mapped'] = map_azimuth(m, fit, s)
    fit['R_other_reflection'] = fit_mapping(m, -s)[1]['R']
    h_phi = fit_mapping(sliding_bins(force, kin, ['H']), s)[1]['phi']
    fit['dphi_H_deg'] = np.degrees(wrap(h_phi - fit['phi']))
    fit['phi_deg'] = np.degrees(fit['phi'])
    return s, fit, lags, m


def press_azimuth(force, kin, s, fit):
    """
    Azimuth (deg) of the tangential force at peak Fn of each H trial relative to
    the finger axis: 0 = distal (finger pushes the surface away from the hand),
    +-180 = proximal (pulls it towards the palm).
    """
    h = force[force['Block Type'] == 'H']
    peak = h.loc[h.groupby(C.KEYS)[C.FN].idxmax()]
    peak = peak[peak['Subject'].isin(fit.index) & (peak[C.FT] >= MIN_FN)]
    m = peak.merge(kin[C.KEYS + ['k', 'axis_dir']], on=C.KEYS + ['k']).dropna(subset=['axis_dir'])
    m['azimuth'] = np.degrees(wrap(map_azimuth(m, fit, s) - m['axis_dir']))
    return m[C.KEYS + ['azimuth']]


def azimuth_summary(az, s, fit, m):
    """Calibration quality and the distal/lateral/proximal split of the press azimuth."""
    a = az['azimuth'].abs()
    subj = a.groupby(az['Subject']).median()
    return pd.DataFrame([{
        'reflection_s': s, 'calib_R_median': fit['R'].median(), 'calib_R_min': fit['R'].min(),
        'calib_circ_r_pooled': circ_corr(m['mapped'], m['vel_dir']),
        'n_subjects_other_reflection_better': int((fit['R_other_reflection'] > fit['R']).sum()),
        'abs_dphi_H_median': fit['dphi_H_deg'].abs().median(),
        'abs_dphi_H_max': fit['dphi_H_deg'].abs().max(),
        'n_trials': len(a), 'n_subjects': len(subj),
        'frac_distal': (a < 45).mean(), 'frac_lateral': a.between(45, 135).mean(),
        'frac_proximal': (a > 135).mean(),
        **dict(zip(['abs_az_median', 'abs_az_q1', 'abs_az_q3'], med_iqr(a))),
        **dict(zip(['subj_abs_az_median', 'subj_abs_az_q1', 'subj_abs_az_q3'], med_iqr(subj))),
        'n_subjects_mostly_distal': int((subj < 45).sum())}])


# ── figures ──────────────────────────────────────────────────────────────────

def _bracket(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y - 1, y, y, y - 1], color='k', lw=0.6)
    ax.text((x0 + x1) / 2, y, text, ha='center', va='bottom', fontsize=6)


def plot_tasks(trials, tests):
    """Figure 2 layout: trial distribution, per-subject medians, paired block tests."""
    fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, var in zip(axs, ANGLES):
        piv = trials.groupby(['Subject', 'Block Type'])[var].median().unstack()
        for i, b in enumerate(C.BLOCKS):
            vals = trials.loc[trials['Block Type'] == b, var].dropna()
            body = ax.violinplot(vals, [i], widths=0.8, showextrema=False)['bodies'][0]
            body.set(facecolor='0.85', edgecolor='none', alpha=1)
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(piv)), piv[b], s=7, color='k',
                       linewidths=0, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [piv[b].median()] * 2, color='k', lw=2, zorder=4)
        t = tests[tests['Variable'] == var].set_index('Pair')
        for level, (a, b) in enumerate(PAIRS):
            r = t.loc[f'{a}-{b}']
            _bracket(ax, C.BLOCKS.index(a) + 0.05, C.BLOCKS.index(b) - 0.05, 94 + 8 * level,
                     f"{el.p_label(r['q'], 'q')}, r={r['r_rb']:.2f}")
        ax.set_xticks(range(3))
        ax.set_xticklabels([C.BLOCK_NAMES[b] for b in C.BLOCKS])
        ax.set_title(f'Trial {ANGLES[var]}', fontsize=8)
    axs[0].set_ylim(0, 118)
    axs[0].set_yticks(range(0, 91, 15))
    axs[0].set_ylabel('Force elevation angle $\\theta$ (deg)')
    fig.tight_layout()
    return C.savefig(fig, 'force_angle_tasks', ANALYSIS)


def _rating_panel(ax, r_stats, r_tex, var):
    """Figure 3 layout: texture-level z(theta) vs z(hardness rating) per window."""
    st = r_stats[(r_stats['Block'] == 'H') & (r_stats['Variable'] == var)].set_index('Window')
    for k, w in enumerate(WINDOWS):
        t = r_tex[(r_tex['Block'] == 'H') & (r_tex['Variable'] == var) & (r_tex['Window'] == w)]
        ax.errorbar(t['mean_y'], t['mean_x'], xerr=t['sem_y'], yerr=t['sem_x'], fmt='o',
                    ms=2.5, color=WIN_COLORS[w], elinewidth=0.4, label=WIN_LABELS[w])
        b = np.polyfit(t['mean_y'], t['mean_x'], 1)
        xr = np.array([t['mean_y'].min(), t['mean_y'].max()])
        ax.plot(xr, np.polyval(b, xr), color=WIN_COLORS[w], lw=0.8)
        ax.text(0.02, 0.98 - 0.09 * k,
                f"r={st.loc[w, 'r']:.2f}, $r^2$={st.loc[w, 'cv_r2']:.2f}, "
                f"{el.p_label(st.loc[w, 'p_perm'])}", transform=ax.transAxes, va='top',
                fontsize=6, color=WIN_COLORS[w])
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))
    ax.set_xlabel('Normalized hardness rating')
    ax.set_ylabel(f'Normalized {ANGLES[var]}')


def plot_hardness(h, fn_stats, tex, dep, r_stats, r_tex):
    """theta vs Fn, per-texture theta, and texture-level theta vs hardness rating."""
    fig, axs = plt.subplots(2, 2, figsize=(7, 5.6))
    ax = axs[0, 0]
    subjects = sorted(h['Subject'].unique())
    cmap = plt.get_cmap('tab20')
    for i, subj in enumerate(subjects):
        g = h[h['Subject'] == subj]
        ax.scatter(g['median_fn'], g['theta_median'], s=3, color=cmap(i % 20), linewidths=0)
    ax.set_xscale('log')
    ax.set_ylim(15, 90)
    fs = fn_stats[fn_stats['Block'] == 'H'].set_index('Level')
    ax.text(0.02, 0.02, '\n'.join(
        f"{lvl.replace('_', ' ')}: median $\\rho$={fs.loc[lvl, 'median_rho']:.2f}, "
        f"{el.p_label(fs.loc[lvl, 'q'], 'q')}" for lvl in fs.index),
        transform=ax.transAxes, fontsize=6, va='bottom')
    ax.set_xlabel('Trial median normal force (N)')
    ax.set_ylabel('Trial median $\\theta$ (deg)')
    ax.set_title('Hardness trials', fontsize=8)

    ax = axs[0, 1]
    y = np.arange(len(tex))
    for k, (var, col) in enumerate(zip(ANGLES, ['k', '0.55'])):
        yy = y + (k - 0.5) * 0.3
        ax.errorbar(tex[f'{var}_median'], yy, xerr=[tex[f'{var}_median'] - tex[f'{var}_q1'],
                    tex[f'{var}_q3'] - tex[f'{var}_median']], fmt='o', ms=2.5, color=col,
                    elinewidth=0.6, label=ANGLES[var].capitalize())
    ax.set_yticks(y)
    ax.set_yticklabels(tex['Name'], fontsize=6)
    d = dep.set_index('Variable')
    ax.text(0.02, 1.0, 'Texture ICC: ' + ', '.join(
        f"{ANGLES[v]} {d.loc[v, 'ICC Texture']:.2f} ({el.p_label(d.loc[v, 'LRT p'])})"
        for v in ANGLES), transform=ax.transAxes, fontsize=6, va='bottom')
    ax.set_xlabel('$\\theta$ (deg), median [IQR] of trials')
    ax.set_ylabel('Texture (softest to hardest rated)')
    ax.set_xlim(35, 90)
    ax.legend(frameon=False, fontsize=6, loc='lower left')

    for ax, var in zip(axs[1], ANGLES):
        _rating_panel(ax, r_stats, r_tex, var)
    axs[1, 0].legend(frameon=False, fontsize=6, loc='lower right')
    fig.tight_layout()
    return C.savefig(fig, 'force_angle_hardness', ANALYSIS)


def _polar_hist(ax, deg, title):
    edges = np.radians(np.arange(-180, 181, 15))
    n, _ = np.histogram(np.radians(deg), bins=edges)
    ax.bar(edges[:-1], n / n.sum(), width=np.diff(edges), align='edge', color='0.5',
           edgecolor='w', lw=0.3)
    ax.set_theta_zero_location('N')
    ax.set_yticklabels([])
    ax.set_title(title, fontsize=7)


def plot_direction(lags, m, az, summary):
    """Lag check, calibration residual, and press azimuth relative to the finger."""
    fig = plt.figure(figsize=(7, 2.5))
    ax = fig.add_subplot(1, 3, 1)
    ax.plot(lags['lag_bins'] * C.BIN_S * 1e3, lags['mean_R'], 'k.-', lw=0.8, ms=3)
    ax.set_xlabel('Image lag after onset alignment (ms)')
    ax.set_ylabel('Mean resultant length R')
    ax.set_title('Force vs sliding direction (S, R)', fontsize=7)
    sm = summary.iloc[0]
    _polar_hist(fig.add_subplot(1, 3, 2, projection='polar'),
                np.degrees(wrap(m['mapped'] - m['vel_dir'])),
                f"Mapped force - velocity\nR={sm['calib_R_median']:.2f} (median subject), "
                f"circ r={sm['calib_circ_r_pooled']:.2f}")
    ax = fig.add_subplot(1, 3, 3, projection='polar')
    _polar_hist(ax, az['azimuth'], f"H, tangential force at peak $F_n$\n"
                f"distal {sm['frac_distal']:.0%}, lateral {sm['frac_lateral']:.0%}, "
                f"proximal {sm['frac_proximal']:.0%}")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['distal', '', 'proximal', ''], fontsize=6)
    fig.tight_layout()
    return C.savefig(fig, 'force_angle_direction', ANALYSIS)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    force = onset_index(load_force())
    tables = {w: angle_table(force, w) for w in WINDOWS}
    trials = tables['all']
    h = trials[trials['Block Type'] == 'H']

    tests, fn_stats = block_tests(trials), force_relation(trials)
    tex, dep = texture_table(h), texture_dependence(h)
    r_stats, r_tex = rating_stats(tables)
    mixed, _ = run_rating_models(trials, ['theta_median'], ANALYSIS)
    for df, name in [(block_summary(trials), 'blocks'), (tests, 'block_tests'),
                     (fn_stats, 'vs_normal_force'), (tex, 'textures_H'),
                     (dep, 'texture_dependence_H'), (r_stats, 'rating_stats'),
                     (mixed, 'mixed_models')]:
        save_csv(df, f'force_angle_{name}')
        print(df.round(3))
    plot_tasks(trials, tests)
    plot_hardness(h, fn_stats, tex, dep, r_stats, r_tex)

    kin = image_kinematics()
    s, fit, lags, m = calibrate(force, kin)
    az = press_azimuth(force, kin, s, fit)
    summary = azimuth_summary(az, s, fit, m)
    for df, name in [(fit.rename_axis('Subject').reset_index(), 'calibration'),
                     (lags, 'lag_check'), (summary, 'press_azimuth')]:
        save_csv(df, f'force_angle_{name}')
        print(df.round(3).T if name == 'press_azimuth' else df.round(3))
    plot_direction(lags, m, az, summary)


if __name__ == '__main__':
    main()
