"""
build_cache.py -- column-subset parquet cache of the two binned master CSVs.

Reads each CSV twice and requires both reads to agree (reads from the network
share are occasionally incomplete), then writes bin-level and trial-level
tables to CACHE_DIR, which shared/common.py loads. The CSVs are only read.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
import pandas as pd  # noqa: E402

from shared import common as C  # noqa: E402

KEY = ['Session', 'Trial', 'Texture', 'Block Type', C.RATING]
TABLES = {
    'force': (C.BINNED_FORCE_CSV,
              KEY + ['Bin Start Times', C.FN, C.FX, C.FY, C.FT, 'Total_Time_Trial'],
              ['Median_Force_Fz', 'Max_Force_Fz', 'Absolute_Force_Rate_Fz', 'Force_CV_Fz',
               'Median_Force_2D_Tangential_Vector', 'Max_Force_2D_Tangential_Vector',
               'Absolute_Force_Rate_2D_Tangential_Vector', 'Force_CV_2D_Tangential_Vector']),
    'image': (C.BINNED_IMAGE_CSV,
              KEY + ['Bin Start Times', C.SPEED, 'Bin Median X coord keypoint_5',
                     'Bin Median Y coord keypoint_5', 'Bin Median X coord keypoint_8',
                     'Bin Median Y coord keypoint_8'],
              ['Mean_Speed_Keypoint_8', 'Max_Speed_Keypoint_8']),
}


def build(name, path, bin_cols, trial_cols):
    a, b = (pd.read_csv(path, usecols=bin_cols + trial_cols) for _ in range(2))
    assert a.equals(b), f'{name}: two reads of {path} differ'
    a[bin_cols].to_parquet(os.path.join(C.CACHE_DIR, f'{name}_bins.parquet'))
    (a.groupby(['Session', 'Trial', 'Texture', 'Block Type'], as_index=False)
     [[C.RATING] + trial_cols].mean()
     .to_parquet(os.path.join(C.CACHE_DIR, f'{name}_trials.parquet')))
    print(f'{name}: {a.shape} cached in {C.CACHE_DIR}')


if __name__ == '__main__':
    C.ensure_dir(C.CACHE_DIR)
    for name, spec in TABLES.items():
        build(name, *spec)
