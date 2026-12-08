"""
Figure_Generation_Figure_4.py

Stage 2 of the Figure 4 pipeline (shared/band_analysis.py, stage2_pooled):
renders the pooled-violin figure, one row per condition (Hardness,
Slipperiness, Roughness). Each panel shows one violin per frequency band of
the subject-level Spearman rho, with the group median bar colored red if the
pooled Wilcoxon signed-rank test (vs. rho = 0) is significant, Benjamini-
Hochberg corrected across the 5 frequency bands within each condition.

Reads OUTPUT_DIR/Figure_4/band_stats.csv produced by Data_Generation_Figure_4.py
and writes pooled_rho_BH.pdf next to it.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import band_analysis as ba  # noqa: E402


def plot_figure4(output_path, alpha=0.05, adjust=True):
    """
    output_path : directory containing band_stats.csv.
    alpha       : significance threshold for the pooled Wilcoxon test.
    adjust      : Benjamini-Hochberg correction across the 5 frequency bands
                  within each condition (as in the Figure 4 caption).
    """
    fig = ba.stage2_pooled(output_path, alpha=alpha, adjust=adjust)
    print(f"Saved Figure 4 (pooled violin) to: {output_path}")
    return fig


if __name__ == '__main__':
    from config import OUTPUT_DIR

    plot_figure4(os.path.join(OUTPUT_DIR, "Figure_4"))
