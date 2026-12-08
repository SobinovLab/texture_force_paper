"""
rating_variability.py -- Supplementary Figure 1B: consistency of the texture
ratings across participants.

Per block, the standard error of the mean of the normalized ratings of each
texture, pooled over all participants ('real'), against the same SEM after the
texture identities were shuffled between the rows of the block ('shuffled').
One-sided Mann-Whitney U test (real < shuffled) with rank-biserial r, N = 14
textures. As in the published analysis, the SEM is taken over the rows of the
bin-level force table (every 20-ms bin of a trial carries its rating) and all
participants are kept.

Writes rating_variability.pdf and rating_variability(_stats).csv to
OUTPUT_DIR/Supplementary_Figure_1/.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats
import seaborn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared import common as C  # noqa: E402
from shared.revision_utils import mwu_rbc  # noqa: E402

FOLDER = 'Supplementary_Figure_1'
PANEL_BLOCKS = ['H', 'R', 'S']  # panel order of the published figure


def rating_sem(bins, seed=0):
    """Per block and texture: SEM of the ratings with real and shuffled texture labels."""
    bins = bins.dropna(subset=[C.RATING])
    textures = bins['Texture'].to_numpy()
    u_textures = sorted(set(textures))
    rng = np.random.default_rng(seed)
    rows = []
    for block in PANEL_BLOCKS:
        sel = bins['Block Type'].to_numpy() == block
        t_bt, r_bt = textures[sel], bins[C.RATING].to_numpy()[sel]
        t_shuffled = rng.permutation(t_bt)
        for texture in u_textures:
            rows.append({'Block': block, 'Texture': texture,
                         'real': scipy.stats.sem(r_bt[t_bt == texture]),
                         'shuffled': scipy.stats.sem(r_bt[t_shuffled == texture])})
    return pd.DataFrame(rows)


def sem_tests(sem):
    """One-sided Mann-Whitney U (real < shuffled) per block."""
    return pd.DataFrame([{'Block': b, **mwu_rbc(g['real'], g['shuffled'], alternative='less')}
                         for b, g in sem.groupby('Block', sort=False)])


def plot_sem(sem, tests):
    fig, axs = plt.subplots(1, 3, figsize=(8, 4), sharey=True)
    t = tests.set_index('Block')
    for ax, block in zip(axs, PANEL_BLOCKS):
        s = sem[sem['Block'] == block]
        plt.sca(ax)
        seaborn.swarmplot({'real': s['real'].dropna().to_numpy(),
                           'shuffled': s['shuffled'].dropna().to_numpy()},
                          orient='v', palette={'shuffled': 'r', 'real': 'k'})
        ax.set_ylim(bottom=0)
        ax.set_ylabel('SEM of texture rating')
        ax.set_title(f"{C.BLOCK_NAMES[block]}\n{C.p_label(t.loc[block, 'p'])}")
    fig.tight_layout()
    return C.savefig(fig, 'rating_variability', FOLDER)


def main():
    sem = rating_sem(C.load_force_bins(['Session', 'Texture', 'Block Type', C.RATING]))
    tests = sem_tests(sem)
    C.save_csv(sem, 'rating_variability', FOLDER)
    C.save_csv(tests, 'rating_variability_stats', FOLDER)
    print(tests.to_string(index=False))
    plot_sem(sem, tests)


if __name__ == '__main__':
    main()
