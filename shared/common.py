"""
common.py -- constants, cached data loaders and output helpers shared by the
analyses that start from the binned tables.

The binned master CSVs are large, so the bin loaders first look for the
column-subset parquet cache in CACHE_DIR (shared/build_cache.py) and fall back
to the CSVs named in config.py. Outputs go to OUTPUT_DIR/<folder>/ as vector
PDFs and CSVs, <folder> being the manuscript item (e.g. 'Figure_6').
"""
import os

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from config import BINNED_FORCE_CSV, BINNED_IMAGE_CSV, CACHE_DIR, OUTPUT_DIR, SESSION_DIR  # noqa: F401
from shared.revision_utils import OUTLIER_PAIRS, drop_outlier_pairs, ensure_dir  # noqa: F401

BLOCKS = ['H', 'S', 'R']
BLOCK_NAMES = {'H': 'Hardness', 'S': 'Slipperiness', 'R': 'Roughness'}
RATING = 'Normalized Rating'
KEYS = ['Subject', 'Session', 'Trial', 'Texture', 'Block Type']
BIN_S = 0.02  # binned data use 20-ms bins

TEXTURE_NAMES = {
    1: 'Acrylic', 2: 'Bumpy Polyester', 4: 'Denim', 7: 'Foam',
    9: 'Grid Upholstery', 10: 'Sueded Cuddle', 11: 'Microsuede', 13: 'Rubber',
    15: '240 Grit Sandpaper', 16: '800 Grit Sandpaper', 17: 'Snowflake Fleece',
    18: 'Tan Upholstery', 19: 'Velvet', 20: 'White Foam',
}

FN, FT, FX, FY = ('Bin Median Force Fz', 'Bin Median Force 2D_Tangential_Vector',
                  'Bin Median Force Fx', 'Bin Median Force Fy')
SPEED = 'Bin_Speed_Keypoint_8'  # index fingertip

matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
                            'font.size': 8, 'axes.spines.top': False,
                            'axes.spines.right': False})


# ── data ─────────────────────────────────────────────────────────────────────

def _tidy(df):
    """Unify session names across force/image tables and add Subject."""
    df = df.copy()
    df['Session'] = df['Session'].astype(str).str.replace('_preprocessed$', '', regex=True)
    df['Subject'] = df['Session'].str.extract(r'(Subject\d+)', expand=False)
    return df


def _load(cache_name, csv_path, usecols=None):
    cache = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(cache):
        return _tidy(pd.read_parquet(cache, columns=usecols))
    return _tidy(pd.read_csv(csv_path, usecols=usecols))


def load_force_bins(cols=None):
    """Bin-level (20 ms) forces restricted to the contact period."""
    return _load('force_bins.parquet', BINNED_FORCE_CSV, cols)


def load_image_bins(cols=None):
    """Bin-level (20 ms) fingertip kinematics."""
    return _load('image_bins.parquet', BINNED_IMAGE_CSV, cols)


def load_force_trials():
    """One row per trial with the per-trial force summaries used in Fig 3/Table 2."""
    return _tidy(pd.read_parquet(os.path.join(CACHE_DIR, 'force_trials.parquet')))


def load_image_trials():
    """One row per trial with mean/max fingertip speed."""
    return _tidy(pd.read_parquet(os.path.join(CACHE_DIR, 'image_trials.parquet')))


def load_band_trials(condition):
    """
    Per-trial band RMS of the last 1 s of contact, all participants, as written
    by the Figure 4 pipeline (Figure_4/Data_Generation_Figure_4.py).
    """
    return pd.read_csv(os.path.join(OUTPUT_DIR, 'Figure_4', f'trials_{condition}_last.csv'))


def contact_window(trial_bins, which, seconds=1.0, time_col='Bin Start Times', k=0):
    """
    First or last `seconds` of a trial's contact period (bins are already
    restricted to contact), as the Figure 4 window (shared/band_analysis.py,
    WINDOW_SEC = 1 s). `k` selects the k-th consecutive non-overlapping window
    counted from the start ('first') or the end ('last').
    """
    t = trial_bins[time_col].values
    if which == 'first':
        t0 = t.min() + k * seconds
        return trial_bins[(t >= t0) & (t < t0 + seconds)]
    if which == 'last':
        t1 = t.max() - k * seconds
        return trial_bins[(t > t1 - seconds) & (t <= t1)]
    if which == 'all':
        return trial_bins
    raise ValueError(which)


# ── outputs ──────────────────────────────────────────────────────────────────

def p_label(p, name='p'):
    return f'{name}<0.001' if p < 0.001 else f'{name}={p:.3f}'


def out_dir(folder):
    return ensure_dir(os.path.join(OUTPUT_DIR, folder))


def savefig(fig, name, folder):
    """Save a vector PDF into OUTPUT_DIR/<folder>/."""
    path = os.path.join(out_dir(folder), f'{name}.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {path}')
    return path


def save_csv(df, name, folder, index=False):
    """Save a table as OUTPUT_DIR/<folder>/<name>.csv."""
    path = os.path.join(out_dir(folder), f'{name}.csv')
    df.to_csv(path, index=index)
    print(f'saved {path}')
    return path
