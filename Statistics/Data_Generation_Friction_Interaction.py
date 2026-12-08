#!python3.11
"""
Data_Generation_Friction_Interaction.py -- friction x task interaction model
reported in Results (Figure 5 section).

Tests the direct claim that the friction-rating relationship DIFFERS between
slipperiness and roughness with a single mixed-effects model carrying a
Friction x Task interaction:

    rating ~ friction_z * Task + (1 + friction_z || Subject) + (1 | Texture)

Task is coded as the dummy `Slippery` (1 = slipperiness, 0 = roughness), so the
reference slope is roughness and the interaction `friction_z:Slippery` is how
much steeper the friction-rating slope is in slipperiness than in roughness.

Friction is the speed-controlled trial friction coefficient of Figure 5
(Figure_5/friction_trials.py: mean of the per-speed-bin median mu over the
0-30 cm/s bins of dynamic_friction_long_table.csv).

Models (crossed Subject/Texture random effects and an uncorrelated Subject
random slope for friction, the `||`):

    1. Friction x Task                       -- the primary interaction test.
    2. Friction x Task + Speed               -- sensitivity: mean fingertip speed
       added as a covariate.
    3. (friction_between + friction_within) x Task -- robustness: friction split
       into its texture mean and trial deviation, key term
       friction_between:Slippery.

Each row reports the friction slope in roughness (reference), the slope in
slipperiness (linear combination), the interaction with SE/CI/p, the
Subject/Texture/slope variance components, their ICCs, and marginal/conditional
R^2. Pass --drop_outliers to remove Tukey-IQR friction outliers within block
(as in Figure 5).

Inputs:
    dynamic_friction_long_table.csv   config.FRICTION_LONG_TABLE
    binned force CSV                  per-trial Normalized Rating
    binned image CSV                  exploration speed (sensitivity model)

Outputs (into <base_path>/Statistics/):
    Data_Figure_5_interaction.csv   one row per model
    Data_Figure_5_variance.csv      full variance components for each model
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared.mixed_models import (  # noqa: E402
    fit_crossed, variance_summary, nakagawa_r2, pick_variance, term_row, zscore,
)
from shared.revision_utils import ensure_dir, OUTLIER_PAIRS, drop_outlier_pairs  # noqa: E402
from Figure_5.friction_trials import (  # noqa: E402
    SPEED_COL, drop_tukey_outliers, load_friction_trials,
)


# ---------------------------------------------------------------------------
# Model summary
# ---------------------------------------------------------------------------

def _combo(res, spec):
    """Stats for a linear combination of fixed-effect coefficients."""
    if res is None:
        return {'beta': np.nan, 'se': np.nan, 'z': np.nan, 'p': np.nan}
    fe = list(res.fe_params.index)
    if not all(t in fe for t in spec):
        return {'beta': np.nan, 'se': np.nan, 'z': np.nan, 'p': np.nan}
    c = np.zeros((1, len(fe)))
    for t, w in spec.items():
        c[0, fe.index(t)] = w
    test = res.t_test(c)
    return {'beta': float(np.squeeze(test.effect)),
            'se': float(np.squeeze(test.sd)),
            'z': float(np.squeeze(test.statistic)),
            'p': float(np.squeeze(test.pvalue))}


def summarize_interaction(res, vc_names, slope_term, label):
    """
    One summary row for a `rating ~ slope_term * Slippery [...]` model:
    roughness slope (reference), slipperiness slope (combo), the interaction,
    variance components, ICCs and R^2.
    """
    inter = f'{slope_term}:Slippery'
    row = {'Model': label,
           'N trials': int(res.nobs) if res is not None else np.nan}

    r = term_row(res, slope_term)            # slope in roughness (ref)
    row.update({'beta_Roughness': r['beta'], 'se_Roughness': r['se'],
                'p_Roughness': r['p'], 'CI_R_low': r['CI low'],
                'CI_R_high': r['CI high']})

    s = _combo(res, {slope_term: 1.0, inter: 1.0})  # slope in slipperiness
    row.update({'beta_Slipperiness': s['beta'], 'se_Slipperiness': s['se'],
                'p_Slipperiness': s['p']})

    i = term_row(res, inter)                 # the interaction (S - R)
    row.update({'beta_interaction': i['beta'], 'se_interaction': i['se'],
                'z_interaction': i['z'], 'p_interaction': i['p'],
                'CI_int_low': i['CI low'], 'CI_int_high': i['CI high']})

    vs = variance_summary(res, vc_names, label)
    row.update(pick_variance(vs))
    row.update(nakagawa_r2(res))
    return row, vs


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def generate_figure5_control(trial_df, base_path, random_slope=True,
                             drop_outliers=False, outlier_pairs=None):
    d = trial_df.dropna(subset=['Friction', 'rating']).copy()
    d = d[d['Friction'] > 0]
    pairs = OUTLIER_PAIRS if outlier_pairs is None else outlier_pairs
    if pairs:
        n0 = len(d)
        d = drop_outlier_pairs(d, pairs)
        print(f'Excluded reliability outliers {pairs}: {n0}->{len(d)} trials '
              '(only Subject6/S applies to the slipperiness/roughness blocks)')
    if drop_outliers:
        n0 = len(d)
        d = drop_tukey_outliers(d, 'Friction')
        print(f'Dropped {n0 - len(d)} Tukey-IQR friction outliers within block')
    d['friction_z'] = zscore(d['Friction'])
    d['Slippery'] = (d['Block Type'] == 'S').astype(int)
    d = d.dropna(subset=['friction_z'])

    n_s = int((d['Block Type'] == 'S').sum())
    n_r = int((d['Block Type'] == 'R').sum())
    print(f'Friction trials -- Slipperiness: {n_s}, Roughness: {n_r}, '
          f'subjects: {d["Subject"].nunique()}, textures: {d["Texture"].nunique()}')

    rows, var_rows = [], []
    slope = 'friction_z' if random_slope else None

    # 1. Primary interaction.
    print('\n[1] Friction x Task')
    res, vc = fit_crossed(d, 'rating ~ friction_z * Slippery',
                          random_slope_for=slope)
    row, vs = summarize_interaction(res, vc, 'friction_z', 'Friction x Task')
    rows.append(row); var_rows.append(vs)

    # 2. Sensitivity: additionally control for exploration speed.
    ds = d.dropna(subset=[SPEED_COL]).copy()
    if len(ds) >= 30 and ds[SPEED_COL].std() > 0:
        ds['speed_z'] = zscore(ds[SPEED_COL])
        print('\n[2] Friction x Task + Speed')
        res, vc = fit_crossed(ds, 'rating ~ friction_z * Slippery + speed_z',
                              random_slope_for=slope)
        row, vs = summarize_interaction(res, vc, 'friction_z',
                                        'Friction x Task + Speed')
        rows.append(row); var_rows.append(vs)
    else:
        print('\n[2] Speed unavailable; skipping the speed sensitivity model')

    # 3. Robustness: between/within-texture friction.
    d['friction_between'] = d.groupby('Texture')['friction_z'].transform('mean')
    d['friction_within'] = d['friction_z'] - d['friction_between']
    print('\n[3] (friction_between + friction_within) x Task')
    res, vc = fit_crossed(
        d, 'rating ~ (friction_between + friction_within) * Slippery',
        random_slope_for='friction_within' if random_slope else None)
    row, vs = summarize_interaction(res, vc, 'friction_between',
                                    'Between/within friction x Task')
    rows.append(row); var_rows.append(vs)

    out = pd.DataFrame(rows)
    out_dir = ensure_dir(os.path.join(base_path, 'Statistics'))
    out.to_csv(os.path.join(out_dir, 'Data_Figure_5_interaction.csv'),
               index=False)
    pd.DataFrame(var_rows).to_csv(
        os.path.join(out_dir, 'Data_Figure_5_variance.csv'), index=False)
    print(f'\nSaved friction x task interaction models to: {out_dir}')

    show = ['Model', 'beta_Roughness', 'p_Roughness', 'beta_Slipperiness',
            'p_Slipperiness', 'beta_interaction', 'p_interaction']
    print(out[[c for c in show if c in out.columns]].to_string(index=False))
    print('\nKey statistic: p_interaction -- a significant Friction x Task '
          'interaction shows friction is related to slipperiness more than to '
          'roughness (stronger than "one correlation was significant").')
    return out


if __name__ == '__main__':
    from config import FRICTION_LONG_TABLE, BINNED_FORCE_CSV, BINNED_IMAGE_CSV, OUTPUT_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument('--long_table_csv', default=FRICTION_LONG_TABLE,
                    help='dynamic_friction_long_table.csv')
    ap.add_argument('--force_csv', default=BINNED_FORCE_CSV)
    ap.add_argument('--image_csv', default=BINNED_IMAGE_CSV)
    ap.add_argument('--base_path', default=OUTPUT_DIR)
    ap.add_argument('--drop_outliers', action='store_true',
                    help='remove Tukey-IQR friction outliers within block '
                         '(as in Figure 5)')
    ap.add_argument('--no_random_slope', action='store_true')
    ap.add_argument('--keep_outliers', action='store_true',
                    help='keep the reliability outliers (default: exclude '
                         'Subject6/S, the only one in the S/R blocks)')
    args = ap.parse_args()

    trial_df = load_friction_trials(args.long_table_csv, pd.read_csv(args.force_csv),
                                    pd.read_csv(args.image_csv))
    generate_figure5_control(trial_df, args.base_path,
                             random_slope=not args.no_random_slope,
                             drop_outliers=args.drop_outliers,
                             outlier_pairs=[] if args.keep_outliers else None)
