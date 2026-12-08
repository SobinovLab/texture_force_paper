"""
force_direction.py -- Supplementary Figure 8: direction of the tangential force
relative to the finger.

    A  angle between the mapped force and the fingertip velocity during
       slipperiness and roughness exploration (calibration quality)
    B  direction of the tangential force at peak normal force during hardness
       exploration relative to the index finger axis

Calibration and azimuth are computed by Supplementary_Figure_7/force_angle.py
(direction); their statistics are saved there (force_angle_calibration,
force_angle_lag_check, force_angle_press_azimuth).
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import common as C  # noqa: E402
from Supplementary_Figure_7 import force_angle as fa  # noqa: E402

FOLDER = 'Supplementary_Figure_8'


def _polar_hist(ax, deg, title):
    edges = np.radians(np.arange(-180, 181, 15))
    n, _ = np.histogram(np.radians(deg), bins=edges)
    ax.bar(edges[:-1], n / n.sum(), width=np.diff(edges), align='edge', color='0.5',
           edgecolor='w', lw=0.3)
    ax.set_theta_zero_location('N')
    ax.set_yticklabels([])
    ax.set_title(title, fontsize=7)


def plot_direction(m, az, summary):
    """Calibration residual (A) and press azimuth relative to the finger (B)."""
    fig = plt.figure(figsize=(4.7, 2.5))
    sm = summary.iloc[0]
    _polar_hist(fig.add_subplot(1, 2, 1, projection='polar'),
                np.degrees(fa.wrap(m['mapped'] - m['vel_dir'])),
                f"Mapped force - velocity\nR={sm['calib_R_median']:.2f} (median subject), "
                f"circ r={sm['calib_circ_r_pooled']:.2f}")
    ax = fig.add_subplot(1, 2, 2, projection='polar')
    _polar_hist(ax, az['azimuth'], f"H, tangential force at peak $F_n$\n"
                f"distal {sm['frac_distal']:.0%}, lateral {sm['frac_lateral']:.0%}, "
                f"proximal {sm['frac_proximal']:.0%}")
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(['distal', '', 'proximal', ''], fontsize=6)
    fig.tight_layout()
    return C.savefig(fig, 'force_angle_direction', FOLDER)


if __name__ == '__main__':
    _, _, m, az, summary = fa.direction(fa.onset_index(fa.load_force()))
    plot_direction(m, az, summary)
