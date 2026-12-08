"""
fingerpad_vs_force.py -- Discussion: are inter-subject force differences
explained by finger size?

Spearman correlation between fingerpad area (cm^2) and each participant's
median normal and tangential force (median of trial medians, all trials and
blocks). Writes fingerpad_vs_force.csv to OUTPUT_DIR/Statistics/.
"""
import os
import sys

import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from config import DATA_DIR  # noqa: E402
from shared import common as C  # noqa: E402

AREA_CSV = os.path.join(DATA_DIR, 'Subjects1_to_17_Fingerpad_Areas.csv')
FORCES = {'Median_Force_Fz': 'normal', 'Median_Force_2D_Tangential_Vector': 'tangential'}


def fingerpad_vs_force(trials):
    """Per-participant fingerpad area and median force; Spearman per force component."""
    area = pd.read_csv(AREA_CSV).set_index('Subject')['Area_cm2']
    per = trials.groupby('Subject')[list(FORCES)].median().join(area, how='inner')
    stats = pd.DataFrame([{'force': FORCES[f], 'n': len(per),
                           **dict(zip(['rho', 'p'], spearmanr(per['Area_cm2'], per[f])))}
                          for f in FORCES])
    return per, stats


if __name__ == '__main__':
    per, stats = fingerpad_vs_force(C.load_force_trials())
    C.save_csv(per.reset_index(), 'fingerpad_vs_force_per_subject', 'Statistics')
    C.save_csv(stats, 'fingerpad_vs_force', 'Statistics')
    print(stats.round(4).to_string(index=False))
