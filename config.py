"""
Central configuration for the texture_force_paper analysis code.

Every script reads its input/output locations from here. Override without
editing this file by setting environment variables:

    TEXTURE_FORCE_DATA      -> DATA_DIR    binned master CSVs, raw SubjectN_SessionM/
                                           folders, fingerpad areas
    TEXTURE_FORCE_OUTPUT    -> OUTPUT_DIR  generated figures (vector PDF) and tables /
                                           statistics (CSV), one subfolder per
                                           manuscript item (Figure_3/, Statistics/, ...)
    TEXTURE_FORCE_CACHE     -> CACHE_DIR   parquet cache of the binned CSVs
                                           (shared/build_cache.py) and the resumable
                                           per-session caches of the raw-data passes
    TEXTURE_FORCE_FRICTION  -> FRICTION_LONG_TABLE  trial-level friction table
                                           (Figure_5/Data_Generation_Friction_Table.py)

Paths are relative to the working directory unless set to absolute paths.
"""
import os

DATA_DIR = os.environ.get("TEXTURE_FORCE_DATA", "./data")
OUTPUT_DIR = os.environ.get("TEXTURE_FORCE_OUTPUT", "./output")
CACHE_DIR = os.environ.get("TEXTURE_FORCE_CACHE", os.path.join(OUTPUT_DIR, "cache"))

# The two bin-level (20 ms) master tables.
BINNED_FORCE_CSV = os.path.join(
    DATA_DIR, "Subjects1_to_17_Binned_complete_added_columns.csv")
BINNED_IMAGE_CSV = os.path.join(
    DATA_DIR, "Subjects1_to_17_Binned_Images_Added_Columns.csv")

# Raw per-session folders (SubjectN_SessionM/{Force,Images,reports.csv,
# normalized_ratings.csv}) live directly under DATA_DIR.
SESSION_DIR = DATA_DIR

# Trial-level dynamic-friction table (input of Figure 5).
FRICTION_LONG_TABLE = os.environ.get(
    "TEXTURE_FORCE_FRICTION", os.path.join(DATA_DIR, "dynamic_friction_long_table.csv"))
