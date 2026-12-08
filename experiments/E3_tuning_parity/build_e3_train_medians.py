from pathlib import Path
import hashlib
import time

import numpy as np
import pandas as pd


# ============================================================
# PATHS / FROZEN INPUTS
# ============================================================

OFFICIAL_ROOT = Path(
    "/home/ndennis/hatpf_rebuild_2016/extracted"
)

NPZ_PATH = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

MANIFEST_PATH = Path(
    "drive_split_manifest.csv"
)

OUT_MEDIANS = Path(
    "E3_train_only_medians.csv"
)

OUT_SUMMARY = Path(
    "E3_train_median_summary.csv"
)

EXPECTED_DAILY_FILES = 366
EXPECTED_TRAIN_DRIVES = 56_821
EXPECTED_FEATURES = 23


print("=" * 76)
print("E3 GATE 4D — TRAIN-ONLY RAW SMART MEDIANS")
print("=" * 76)

t0 = time.time()


# ============================================================
# 1. LOAD FROZEN TRAINING DRIVE SET
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH,
    dtype={
        "drive_id": np.int32,
        "serial_number": str,
        "official_failed": np.uint8,
        "split": str,
    },
)

train_serials = set(
    manifest.loc[
        manifest["split"] == "train",
        "serial_number",
    ].astype(str)
)

val_serials = set(
    manifest.loc[
        manifest["split"] == "val",
        "serial_number",
    ].astype(str)
)

test_serials = set(
    manifest.loc[
        manifest["split"] == "test",
        "serial_number",
    ].astype(str)
)

print(
    "\nTraining drives:",
    f"{len(train_serials):,}",
)

print(
    "Validation drives:",
    f"{len(val_serials):,}",
)

print(
    "Test drives:",
    f"{len(test_serials):,}",
)

assert len(train_serials) == EXPECTED_TRAIN_DRIVES

assert train_serials.isdisjoint(val_serials)
assert train_serials.isdisjoint(test_serials)
assert val_serials.isdisjoint(test_serials)


# ============================================================
# 2. LOAD EXACT FEATURE ORDER FROM FROZEN E1 ARTIFACT
# ============================================================

with np.load(
    NPZ_PATH,
    allow_pickle=False,
) as z:
    feature_names = (
        z["feature_names"]
        .astype(str)
        .tolist()
    )

print(
    "\nFeature count:",
    len(feature_names),
)

for i, name in enumerate(
    feature_names,
    start=1,
):
    print(
        f"  {i:02d}. {name}"
    )

assert len(feature_names) == EXPECTED_FEATURES
assert len(set(feature_names)) == EXPECTED_FEATURES


# ============================================================
# 3. DISCOVER OFFICIAL DAILY FILES
# ============================================================

files = sorted(
    p
    for p in OFFICIAL_ROOT.rglob("*.csv")
    if "__MACOSX" not in str(p)
    and not p.name.startswith("._")
)

print(
    "\nOfficial daily files:",
    len(files),
)

assert len(files) == EXPECTED_DAILY_FILES


# ============================================================
# 4. READ ONLY TRAINING-DRIVE RAW OBSERVATIONS
#
# IMPORTANT:
# - medians are fitted from raw rows of TRAINING DRIVES only;
# - validation and test rows never enter this calculation;
# - no sequence-window duplication is introduced here.
# ============================================================

arrays = []

total_raw_rows = 0
training_raw_rows = 0

for i, path in enumerate(
    files,
    start=1,
):

    df = pd.read_csv(
        path,
        usecols=[
            "serial_number",
            *feature_names,
        ],
        low_memory=False,
    )

    total_raw_rows += len(df)

    df = df.dropna(
        subset=["serial_number"]
    )

    df["serial_number"] = (
        df["serial_number"]
        .astype(str)
    )

    df = df[
        df["serial_number"].isin(
            train_serials
        )
    ]

    training_raw_rows += len(df)

    if len(df):

        numeric = df[
            feature_names
        ].apply(
            pd.to_numeric,
            errors="coerce",
        )

        arrays.append(
            numeric.to_numpy(
                dtype=np.float64,
                copy=True,
            )
        )

    del df

    if i % 25 == 0 or i == len(files):
        print(
            f"  processed {i:3d}/{len(files)} files | "
            f"training rows accumulated="
            f"{training_raw_rows:,}"
        )


assert arrays

print(
    "\nConcatenating training-drive raw observations..."
)

train_values = np.concatenate(
    arrays,
    axis=0,
)

del arrays

print(
    "Training observation matrix:",
    train_values.shape,
)

assert train_values.shape[0] == training_raw_rows
assert train_values.shape[1] == EXPECTED_FEATURES


# ============================================================
# 5. CALCULATE EXACT TRAIN-ONLY MEDIANS
# ============================================================

print(
    "\nCalculating feature medians..."
)

medians = np.nanmedian(
    train_values,
    axis=0,
)

non_null_counts = np.sum(
    ~np.isnan(train_values),
    axis=0,
)

null_counts = (
    training_raw_rows
    - non_null_counts
)

null_rates = (
    null_counts
    / training_raw_rows
)

all_null = (
    non_null_counts == 0
)

# Historical safeguard:
# if a feature is completely missing in the fitting population,
# median falls back to zero.
medians = np.where(
    np.isnan(medians),
    0.0,
    medians,
)

assert np.isfinite(medians).all()


# ============================================================
# 6. SAVE MEDIAN TABLE
# ============================================================

median_table = pd.DataFrame({
    "feature":
        feature_names,

    "train_raw_rows":
        training_raw_rows,

    "non_null_count":
        non_null_counts.astype(
            np.int64
        ),

    "null_count":
        null_counts.astype(
            np.int64
        ),

    "null_rate":
        null_rates.astype(
            np.float64
        ),

    "all_null_in_train":
        all_null,

    "train_only_median":
        medians.astype(
            np.float64
        ),
})

median_table.to_csv(
    OUT_MEDIANS,
    index=False,
)


# ============================================================
# 7. SUMMARY / PROVENANCE
# ============================================================

summary = pd.DataFrame([
    {
        "metric":
            "official_daily_files",
        "value":
            len(files),
    },
    {
        "metric":
            "total_raw_rows_scanned",
        "value":
            total_raw_rows,
    },
    {
        "metric":
            "training_drives",
        "value":
            len(train_serials),
    },
    {
        "metric":
            "training_raw_rows_used_for_medians",
        "value":
            training_raw_rows,
    },
    {
        "metric":
            "feature_count",
        "value":
            len(feature_names),
    },
    {
        "metric":
            "features_all_null_in_training",
        "value":
            int(all_null.sum()),
    },
])

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)


# ============================================================
# 8. HASH OUTPUTS
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


medians_sha = sha256_file(
    OUT_MEDIANS
)

summary_sha = sha256_file(
    OUT_SUMMARY
)


# ============================================================
# 9. REPORT
# ============================================================

print("\nTRAIN-ONLY MEDIANS")
print("-" * 76)

print(
    median_table[
        [
            "feature",
            "null_rate",
            "all_null_in_train",
            "train_only_median",
        ]
    ].to_string(
        index=False
    )
)

print("\nSUMMARY")
print("-" * 76)

print(
    summary.to_string(
        index=False
    )
)

print(
    "\nMedian table SHA256:",
    medians_sha,
)

print(
    "Summary SHA256:",
    summary_sha,
)

print("\nOutputs:")
print(OUT_MEDIANS.resolve())
print(OUT_SUMMARY.resolve())

elapsed = time.time() - t0

print(
    "\nElapsed seconds:",
    f"{elapsed:.2f}",
)

print(
    "\nE3 GATE 4D STATUS: PASS"
)
