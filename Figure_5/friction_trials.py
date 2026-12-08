"""
friction_trials.py -- trial-level friction coefficient paired with ratings and
fingertip speed (used by Figure 5 and the friction x task interaction model in
Statistics/Data_Generation_Friction_Interaction.py).

A trial's friction is the speed-controlled dynamic friction coefficient: the
mean of the per-speed-bin median Ft/Fn ('Speed mu' of
dynamic_friction_long_table.csv, Data_Generation_Friction_Table.py) over the
speed bins in FRICTION_SPEED_RANGE (0-30 cm/s).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared.revision_utils import collapse_bins_to_trials  # noqa: E402
from Figure_5.Data_Generation_Friction_Table import SPEED_BINS  # noqa: E402

SPEED_COL = 'Mean_Speed_Keypoint_8'
TASKS = {'S': 'Slipperiness', 'R': 'Roughness'}   # blocks with friction
FRICTION_SPEED_RANGE = (0.0, 30.0)                # cm/s


def _speed_controlled_friction(speed_mu_str):
    """Mean mu over the 0-30 cm/s speed bins."""
    vals = np.array([float(v) for v in str(speed_mu_str).split()
                     if v != ''], dtype=float)
    if vals.size != SPEED_BINS.size:
        return np.nan
    sel = ((SPEED_BINS > FRICTION_SPEED_RANGE[0]) &
           (SPEED_BINS <= FRICTION_SPEED_RANGE[1]))
    band = vals[sel]
    return float(np.nanmean(band)) if np.any(np.isfinite(band)) else np.nan


def load_friction_trials(long_table_csv, force_df, image_df):
    """
    Trial-level table: Subject, Texture, Block Type (S/R), Friction
    (speed-controlled, 0-30 cm/s), rating, and Mean_Speed_Keypoint_8.

    force_df : bin- or trial-level force table with Session, Trial, Texture,
               Block Type and Normalized Rating.
    image_df : bin- or trial-level image table with Mean_Speed_Keypoint_8.
    """
    fr = pd.read_csv(long_table_csv)
    fr['Session'] = (fr['Session'].astype(str)
                     .str.replace('_preprocessed$', '', regex=True))
    fr['Subject'] = fr['Session'].str.extract(r'(Subject\d+)')
    fr['Friction'] = fr['Speed mu'].apply(_speed_controlled_friction)
    fr = fr.rename(columns={'Block': 'Block Type'})
    fr = fr[fr['Block Type'].isin(TASKS)].copy()
    fr['Trial'] = fr['Trial'].astype(int)
    fr['Texture'] = fr['Texture'].astype(float).astype(int)

    # Block-specific per-trial ratings.
    force = force_df.copy()
    force['Session'] = (force['Session'].astype(str)
                        .str.replace('_preprocessed$', '', regex=True))
    rating = (force.groupby(['Session', 'Trial', 'Texture', 'Block Type'])
                   ['Normalized Rating'].first().reset_index()
                   .rename(columns={'Normalized Rating': 'rating'}))
    rating['Trial'] = rating['Trial'].astype(int)
    rating['Texture'] = rating['Texture'].astype(float).astype(int)

    d = fr.merge(rating, on=['Session', 'Trial', 'Texture', 'Block Type'],
                 how='inner')
    if d.empty:
        print('WARNING: friction<->rating merge produced 0 rows -- check that '
              'Session naming and the Trial/Texture key dtypes match between the '
              'long table and the binned force table')

    speed = collapse_bins_to_trials(image_df, [SPEED_COL])
    speed['Trial'] = speed['Trial'].astype(int)
    speed['Texture'] = speed['Texture'].astype(float).astype(int)
    d = d.merge(speed, on=['Subject', 'Trial', 'Texture', 'Block Type'],
                how='left')
    return d


def drop_tukey_outliers(d, col='Friction', k=1.5):
    """Drop Tukey-IQR outliers of `col` within each block."""
    keep = pd.Series(True, index=d.index)
    for _, idx in d.groupby('Block Type').groups.items():
        x = pd.to_numeric(d.loc[idx, col], errors='coerce')
        q1, q3 = np.nanpercentile(x, [25, 75])
        iqr = q3 - q1
        keep.loc[idx] = (x >= q1 - k * iqr) & (x <= q3 + k * iqr)
    return d[keep]
