"""
Data_Generation_Figure_4.py

Stage 1 of the Figure 4 pipeline (shared/band_analysis.py): scans the raw
per-trial force data, extracts the RMS vibration amplitude of the normal force
in each of the 5 frequency bands over the final WINDOW_SEC (= 1 s) of contact,
and computes per-subject Spearman correlations between band amplitude and
perceptual rating. Writes to OUTPUT_DIR/Figure_4/:

    trials_<Condition>_last.csv  per-trial band amplitudes, all participants
                                 (also read by Figure 6, Supplementary Figures
                                 4-6 and the Figure 4 mixed models)
    band_stats.csv               per-subject rho, rating outliers excluded,
                                 read by Figure_Generation_Figure_4.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import band_analysis as ba  # noqa: E402


def generate_figure4_data(session_path, output_path, skip_pairs=None):
    """
    Parameters
    ----------
    session_path : str
        Directory containing the SubjectN_SessionM folders (each with a
        'Force' subfolder and 'reports.csv').
    output_path : str
        Directory to write the per-trial tables and band_stats.csv into.
    skip_pairs : iterable of (Subject, Block) tuples, optional
        (participant, block) rating outliers excluded from the correlations,
        e.g. [('Subject7', 'H')]. Block is the one-letter code 'H'/'S'/'R'.
    """
    session_folders = ba.session_folders(session_path)
    print(f"Found {len(session_folders)} sessions in {session_path}")
    ba.stage1(session_path, output_path, session_folders, skip_pairs=skip_pairs)
    print(f"Saved band tables to: {output_path}")


if __name__ == '__main__':
    from config import SESSION_DIR, OUTPUT_DIR
    from shared.revision_utils import OUTLIER_PAIRS

    generate_figure4_data(SESSION_DIR, os.path.join(OUTPUT_DIR, "Figure_4"),
                          skip_pairs=OUTLIER_PAIRS)
