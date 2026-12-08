#!python3.11
"""
Data_Generation_Friction_Table.py -- per-trial dynamic friction, the input of
Figure 5 (dynamic_friction_long_table.csv).

For every slipperiness and roughness trial: fingertip speed from the frame-to-
frame displacement of the index fingertip keypoint (speeds above
DN_SPEED_PHYSICS_THRESHOLD discarded); the raw normal force (baseline = median
of the first 0.5 s, negative values set to 0) and tangential force resampled
(median) at the speed samples; at samples with Fn and Ft above 40% and 20% of
their trial means, mu = Ft / Fn. The trial's median mu and the median mu
within each of the DN_SPEED_NUMBINS speed bins ('Speed mu', with IQR-based
error bars) are written to the long table; Figure_5/friction_trials.py averages
the 0-30 cm/s bins into the trial's friction coefficient.

Two steps: a jobs table (one row per trial, from the binned tables and the
raw session folders), then a process pool over the jobs. The pool is the
lab-internal `reporting_pool` package; without it the rest of the repository
treats dynamic_friction_long_table.csv as a provided input (config.py,
FRICTION_LONG_TABLE).

Outputs (OUTPUT_DIR/Figure_5/): jobs_list.csv, dynamic_friction_long_table.csv
"""
import os
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from shared.revision_utils import (  # noqa: E402
    export_csv_vertical, import_csv_vertical, export_dic_to_csv,
    summary_to_dictionary, get_iqr)

try:
    from reporting_pool import ReportingPool
except ImportError:
    ReportingPool = None  # lab-internal; only needed to build the long table


DN_SPEED_THRESHOLD = 0
DN_SPEED_MIN_BORDER = DN_SPEED_THRESHOLD
DN_SPEED_MAX_BORDER = 100
DN_SPEED_NUMBINS = 50
DN_SPEED_PHYSICS_THRESHOLD = 50   # cm/s, faster samples are tracking errors
SPEED_BINS = np.linspace(DN_SPEED_MIN_BORDER, DN_SPEED_MAX_BORDER, DN_SPEED_NUMBINS)

DN_PROP_FN_THRESHOLD = .4
DN_PROP_FT_THRESHOLD = .2


def downsample_at_timeseries(times, data, times_new):
    '''Downsamples data to a different set of times (median within each interval).

    times_new has to have a much lower frequency. Neither have to be uniform.
    times_new cannot be wider than times'''
    times = np.array(times)
    data = np.array(data)
    times_new = np.array(times_new)

    data_new = []
    diff_times_new_hvd = np.diff(times_new) / 2
    t_froms = np.insert(times_new[1:] - diff_times_new_hvd, 0, times_new[0])
    t_tos = np.insert(times_new[:-1] + diff_times_new_hvd, len(diff_times_new_hvd), times_new[-1])
    for t_from, t_to in zip(t_froms, t_tos):
        slc = np.logical_and(times >= t_from, times < t_to)
        if sum(slc) == 0:
            data_new.append(np.zeros(np.shape(data)[1:]))
        else:
            data_new.append(np.median(data[slc], axis=0))
    return np.array(data_new)


def process_single_trial(
    session,
    trial,
    image_csv,
    time_csv,
    force_csv,
    image_bin_start,
    image_bin_end,
    force_bin_start,
    force_bin_end,
    texture,
    block,
):
    """Long-table rows of one trial (one row; none if the inputs are missing)."""
    if not all(os.path.exists(p) for p in [image_csv, time_csv, force_csv]):
        return []

    image_df = pd.read_csv(image_csv)
    time_df = pd.read_csv(time_csv)
    force_df = pd.read_csv(force_csv)

    (event_vals, fn_percents, ft_percents, speed_mus, speed_mu_errs
     ) = compute_dynamic_friction_for_trial_all_points(
        image_df,
        time_df,
        force_df,
        image_bin_start,
        force_bin_start,
        session=session,
        trial=trial,
    )

    rows = []

    for event_idx, (mu, fn_pct, ft_pct, speed_mu, speed_mu_err) in enumerate(
        zip(event_vals, fn_percents, ft_percents, speed_mus, speed_mu_errs)
    ):
        if np.isnan(mu):
            continue

        rows.append({
            "Session": session,
            "Trial": trial,
            "Event": event_idx,
            "Texture": texture,
            "Block": block,
            "Dynamic Friction Coefficient": mu,
            "Fn Stability Percentage": fn_pct,
            "Ft Stability Percentage": ft_pct,
            "Speed mu": ' '.join(f'{v:.4f}' for v in speed_mu),
            "Speed mu err b": ' '.join(f'{v:.4f}' for v in speed_mu_err[0]),
            "Speed mu err a": ' '.join(f'{v:.4f}' for v in speed_mu_err[1]),
        })

    return rows


def compute_dynamic_friction_for_trial_all_points(
    image_df,
    time_df,
    force_df,
    image_bin_start,
    force_bin_start,
    session=None,
    trial=None,
):
    """
    Friction mu = Ft / Fn at every speed sample of the trial with sufficient
    forces: the trial median and the median within each speed bin.
    """
    image_df = image_df.reset_index(drop=True)
    if len(image_df) < 3:
        return [], [], [], [], []

    # image frames must index into time_df
    if image_df["frame"].max() >= len(time_df):
        raise ValueError(
            f"Frame/time mismatch: max frame={image_df['frame'].max()}, "
            f"time_df length={len(time_df)} "
            f"(session={session}, trial={trial})"
        )

    # Speed. image_df holds a subset of the frames ('frame' column); time_df
    # has the capture times ('Exact Times') of all frames, so speed samples
    # follow the image_df rows.
    dx = np.diff(image_df["keypoint_8_x"].to_numpy())
    dy = np.diff(image_df["keypoint_8_y"].to_numpy())

    image_frames = image_df["frame"].values
    image_times = time_df["Exact Times"].values
    xy_times = image_times[image_frames]

    dt = np.diff(xy_times)

    speed = np.sqrt(dx**2 + dy**2) / dt
    speed[speed > DN_SPEED_PHYSICS_THRESHOLD] = np.nan

    # Forces on the image clock
    force_times = force_df["Exact Times"].values
    time_offset = force_bin_start - image_bin_start

    Fx = force_df["Fx"].values
    Fy = force_df["Fy"].values
    Fz = force_df["Fz"].values

    # There should not be negative normal force values:
    # remove the first 500 ms median to reset to 0
    Fn = Fz
    Fn -= np.median(Fn[force_times < 0.5])
    Fn[Fn < 0] = 0

    Ft = np.sqrt(Fx**2 + Fy**2)

    # resample everything to speed
    speed_times = xy_times[:-1]
    Fn_rs = downsample_at_timeseries(force_times - time_offset, Fn, speed_times)
    Ft_rs = downsample_at_timeseries(force_times - time_offset, Ft, speed_times)

    Fn_mean = np.mean(Fn_rs)
    Ft_mean = np.mean(Ft_rs)

    # over the whole trial
    fn_threshold = DN_PROP_FN_THRESHOLD * Fn_mean
    ft_threshold = DN_PROP_FT_THRESHOLD * Ft_mean

    def get_mus(speed_bottom, speed_top):
        sel_filter = np.logical_and(speed > speed_bottom, speed <= speed_top)
        sel_filter = np.logical_and(sel_filter, Fn_rs > fn_threshold)
        sel_filter = np.logical_and(sel_filter, Ft_rs > ft_threshold)
        return Ft_rs[sel_filter] / Fn_rs[sel_filter]

    def get_flagged_estimate(speed_bottom, speed_top):
        mus = get_mus(speed_bottom, speed_top)
        return np.nanmedian(mus), get_iqr(mus)

    # All-time friction
    event_friction_values = [get_flagged_estimate(DN_SPEED_THRESHOLD, np.inf)[0]]
    above_threshold_values = [0.8]  # filler
    above_ft_threshold_values = [0.8]

    speed_mus, speed_mu_iqrs = zip(*[
        get_flagged_estimate(sb, st)
        for sb, st in zip(SPEED_BINS, np.append(SPEED_BINS[1:], np.inf))])
    speed_mu_errs = [
        [m-a[0], a[1]-m] if not np.any(np.isnan(a)) else [np.nan, np.nan]
        for a, m in zip(speed_mu_iqrs, speed_mus)]
    speed_mu_errs = np.array(speed_mu_errs).T

    return (event_friction_values, above_threshold_values, above_ft_threshold_values,
            [speed_mus], [speed_mu_errs])


def generate_jobs_long_table(
    binned_image_data,
    binned_force_df,
    data_folder,
    jobs_csv,
    subject_min=1,
    subject_max=17
):
    """
    Jobs table for the friction extraction: one row per trial of the R and S
    sessions of subjects [subject_min, subject_max] that have video.
    """
    # Sessions in the subject range with an R or S block
    all_sessions = (
        binned_force_df["Session"]
        .dropna()
        .str.replace("_preprocessed", "", regex=True)
        .unique()
    )

    sessions = []

    for session in all_sessions:
        match = re.search(r"Subject(\d+)", session)
        if match is None:
            continue

        subject_id = int(match.group(1))
        if not (subject_min <= subject_id <= subject_max):
            continue

        # Since each session has ONE block type, we can check it directly
        session_block = (
            binned_force_df
            .loc[
                binned_force_df["Session"].str.replace("_preprocessed", "", regex=True) == session,
                "Block Type"
            ]
            .dropna()
            .iloc[0]
        )

        if session_block not in {"R", "S"}:
            continue

        sessions.append(session)

    sessions = sorted(set(sessions))

    print(f"Including subjects {subject_min}–{subject_max}: {len(sessions)} sessions")

    jobs = []

    image_sessions = set(binned_image_data["Session"].unique())

    for session in tqdm(sessions, desc="Sessions"):

        if session not in image_sessions:
            continue

        session_path = os.path.join(data_folder, session)
        preproc_session = session + "_preprocessed"
        preproc_path = os.path.join(data_folder, preproc_session)

        reports_path = os.path.join(session_path, "reports.csv")
        if not os.path.exists(reports_path):
            continue

        reports_df = pd.read_csv(reports_path)

        for trial in reports_df["trial number"].unique():
            image_csv = os.path.join(
                session_path, "Images", f"trial_{trial}",
                "prediction", "processed_keypoint_data_real_coords.csv"
            )
            time_csv = os.path.join(
                session_path, "Images", f"trial_{trial}",
                f"trial_{trial}_times.csv"
            )
            force_csv = os.path.join(
                preproc_path, "Force", f"trial_{trial}.csv"
            )

            image_bins = binned_image_data.query(
                "Session == @session and Trial == @trial"
            )["Bin Start Times"]
            force_trial = binned_force_df.query(
                "Session.str.contains(@preproc_session) and Trial == @trial",
                engine="python"
            )

            texture = reports_df.loc[
                reports_df["trial number"] == trial,
                "texture used"
            ].values[0]

            jobs.append((
                session,
                trial,
                image_csv,
                time_csv,
                force_csv,
                image_bins.min(),
                image_bins.max(),
                force_trial["Bin Start Times"].min(),
                force_trial["Bin Start Times"].max(),
                texture,
                force_trial["Block Type"].iloc[0],
            ))

    column_names = ['session',
                    'trial',
                    'image_csv',
                    'time_csv',
                    'force_csv',
                    'image_bin_start',
                    'image_bin_end',
                    'force_bin_start',
                    'force_bin_end',
                    'texture',
                    'block']
    export_csv_vertical(jobs_csv, column_names, jobs)

    print(f'Exported job list to {jobs_csv}.')


def generate_dynamic_friction_long_table(
    jobs_csv,
    dynamic_friction_long_table_csv,
    processes=13,
):
    """Run process_single_trial over the jobs and save the long table."""
    if ReportingPool is None:
        raise ImportError('the friction extraction needs the lab-internal reporting_pool package')
    _, jobs = import_csv_vertical(jobs_csv)

    pool = ReportingPool(process_single_trial, jobs, processes=processes,
                         report_on_change=True, track_failures=True)
    results = pool.start()

    if len(pool.failed_i_jobs) > 0:
        print()
        print(f'Failed to transform rows: {pool.failed_i_jobs}')

    results = sum(results, [])
    long_dic = summary_to_dictionary(results)

    export_dic_to_csv(dynamic_friction_long_table_csv, long_dic)

    print(f"Long-form friction table saved with {len(results)} rows to"
          f" {dynamic_friction_long_table_csv}.")

    return long_dic


if __name__ == "__main__":
    from config import SESSION_DIR, OUTPUT_DIR, BINNED_FORCE_CSV, BINNED_IMAGE_CSV
    from shared.revision_utils import ensure_dir

    out_dir = ensure_dir(os.path.join(OUTPUT_DIR, 'Figure_5'))
    jobs_csv = os.path.join(out_dir, 'jobs_list.csv')

    generate_jobs_long_table(
        pd.read_csv(BINNED_IMAGE_CSV),
        pd.read_csv(BINNED_FORCE_CSV),
        SESSION_DIR,
        jobs_csv)

    generate_dynamic_friction_long_table(
        jobs_csv, os.path.join(out_dir, 'dynamic_friction_long_table.csv'))
