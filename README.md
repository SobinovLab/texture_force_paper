# Texture force paper

Code to reproduce the figures, tables, and statistics for the paper
"Interaction forces reflect the perception of texture during active
exploration." Seventeen participants explored 14 textures with the index
fingertip while normal/tangential force and fingertip kinematics were recorded,
then rated each texture on hardness, slipperiness, and roughness (H=17, S=16,
R=17 participants). The scripts link interaction forces, movement, force
vibrations, and friction to those ratings.

## Configuration

All input/output locations live in `config.py`; no script hardcodes paths.
Override them with environment variables:

| Variable | `config` name | Default | Contents |
|---|---|---|---|
| `TEXTURE_FORCE_DATA` | `DATA_DIR` | `./data` | inputs (below) |
| `TEXTURE_FORCE_OUTPUT` | `OUTPUT_DIR` | `./output` | all outputs, one sub-folder per script folder |
| `TEXTURE_FORCE_CACHE` | `CACHE_DIR` | `OUTPUT_DIR/cache` | parquet cache and resumable intermediate results |
| `TEXTURE_FORCE_FRICTION` | `FRICTION_LONG_TABLE` | `DATA_DIR/dynamic_friction_long_table.csv` | per-trial friction table |

`DATA_DIR` holds:

- the binned master CSVs `Subjects1_to_17_Binned_complete_added_columns.csv`
  (`BINNED_FORCE_CSV`) and `Subjects1_to_17_Binned_Images_Added_Columns.csv`
  (`BINNED_IMAGE_CSV`);
- the raw per-session folders `SubjectN_SessionM/` (`SESSION_DIR`; `Force/`,
  `Images/`, `reports.csv`), needed for the vibration analyses (Figures 4, 6,
  Supplementary Figures 4-6) and the friction extraction;
- `dynamic_friction_long_table.csv` (output of
  `Figure_5/Data_Generation_Friction_Table.py`, or provided);
- `Subjects1_to_17_Fingerpad_Areas.csv` (Discussion, fingerpad area).

Every script prepends the repo root to `sys.path`, so it can be run from
anywhere, e.g. `python Figure_6/early_late.py`.

## Layout

```
config.py       central path configuration
shared/         helpers used by several folders
    build_cache.py      parquet cache of the binned CSVs (run first)
    common.py           constants, cached loaders, output helpers
    band_analysis.py    contact detection and normal-force vibration bands
    mixed_models.py     crossed Subject x Texture mixed models
    regression_utils.py texture-level regressions, cv pseudo-R2, permutation tests
    revision_utils.py   BH correction, reliability statistics, outlier exclusion
Figure_N/, Table_N/, Supplementary_Figure_N/
                one folder per manuscript item (see mapping below)
Statistics/     statistics reported in the text without a figure of their own
```

## Manuscript item -> script

| Item | Script(s) |
|---|---|
| Figure 1 | not produced by code (setup and protocol schematic) |
| Figure 2 | `Figure_2/Data_Generation_Figure_2.py` -> `Figure_2/Figure_Generation_Figure_2.py` |
| Figure 3 | `Figure_3/Data_Generation_Figure_3.py` -> `Figure_3/Figure_Generation_Figure_3.py` |
| Figure 4 | `Figure_4/Data_Generation_Figure_4.py` -> `Figure_4/Figure_Generation_Figure_4.py` |
| Figure 5 | `Figure_5/friction_texture_level.py` (friction coverage, Williams' test); trial table from `Figure_5/Data_Generation_Friction_Table.py` |
| Figure 6 | `Figure_6/early_late.py` (statistics) -> `Figure_6/figure_early_late.py` |
| Table 1 | `Table_1/Data_Generation_Table_1.py` -> `Table_1/Table_Generation_Table_1.py` |
| Table 2 | `Table_2/Data_Generation_Table_2.py` -> `Table_2/Table_Generation_Table_2.py` |
| Supp. Fig. 1A | photograph, not produced by code |
| Supp. Fig. 1B | `Supplementary_Figure_1/rating_variability.py` |
| Supp. Fig. 1C | `Supplementary_Figure_1/Data_Generation_Reliability.py` (also block orders, Methods) |
| Supp. Fig. 1D-F | `Supplementary_Figure_1/rating_consistency.py` |
| Supp. Fig. 2 | `Supplementary_Figure_2/Data_Generation_SuppFig2.py` (also participant variance component) |
| Supp. Fig. 3 | `Supplementary_Figure_3/hardness_presses.py` |
| Supp. Fig. 4 | `Supplementary_Figure_4/early_late_vibration.py` |
| Supp. Fig. 5 | `Supplementary_Figure_5/roughness_time_course.py` |
| Supp. Fig. 6 | `Supplementary_Figure_6/vibration_speed.py` (also speed-centroid statistics) |
| Supp. Fig. 7 | `Supplementary_Figure_7/force_angle.py` (also force-angle statistics) |
| Supp. Fig. 8 | `Supplementary_Figure_8/force_direction.py` |
| Mixed-effects models | `Statistics/Data_Generation_MixedModels.py` |
| Friction x task interaction | `Statistics/Data_Generation_Friction_Interaction.py` |
| Fingerpad area vs force | `Statistics/fingerpad_vs_force.py` |

## Run order

1. `shared/build_cache.py` (parquet cache used by Figures 5, 6, Supplementary
   Figures 1B, 1D-F, 3-8, and `Statistics/fingerpad_vs_force.py`).
2. `Figure_4/Data_Generation_Figure_4.py` (writes
   `OUTPUT_DIR/Figure_4/trials_<Condition>_last.csv`, used by Figure 6,
   Supplementary Figure 4 and `Statistics/Data_Generation_MixedModels.py`).
3. `Figure_6/early_late.py` before `Figure_6/figure_early_late.py` and
   Supplementary Figures 3, 4.
4. `Figure_5/Data_Generation_Friction_Table.py` only if
   `dynamic_friction_long_table.csv` is not provided; it is needed by Figure 5
   and `Statistics/Data_Generation_Friction_Interaction.py`.
5. Everything else in any order; within a folder run `Data_Generation_*` before
   `Figure_Generation_*` / `Table_Generation_*`.

Rating analyses exclude two reliability-outlier participant/block pairs
(`Subject7`/H, `Subject6`/S) by default (`shared/revision_utils.OUTLIER_PAIRS`);
the mixed-model scripts take `--keep_outliers` to keep them. Ratings are
max-normalized per session (0-1); behavioural variables are z-scored within
participant before texture averaging.

## Dependencies

Python 3.11 with `numpy`, `pandas`, `pyarrow`, `scipy`, `statsmodels>=0.14`,
`matplotlib`, `seaborn`, `tqdm`. `Figure_5/Data_Generation_Friction_Table.py`
additionally needs the lab-internal `reporting_pool` package; the friction table
it produces can otherwise be treated as a provided input, so all other scripts
run without it.

## Authors

- **Neema Darabi**
- [**Anton Sobinov**](https://github.com/nishbo)

## License

MIT License - see [LICENSE](LICENSE).
