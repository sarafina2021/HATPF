from pathlib import Path
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ============================================================
# FROZEN INPUTS
# ============================================================

X_PATH = Path(
    "e3_memmap/X.npy"
)

NPZ_PATH = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

MANIFEST_PATH = Path(
    "drive_split_manifest.csv"
)

MEDIANS_PATH = Path(
    "E3_train_only_medians.csv"
)

X_HASH_PATH = Path(
    "e3_memmap/X_npy_sha256.txt"
)

OUT_SCALER_NPZ = Path(
    "E3_train_only_scaler.npz"
)

OUT_SCALER_CSV = Path(
    "E3_train_only_scaler.csv"
)

OUT_SUMMARY = Path(
    "E3_train_scaler_summary.csv"
)


# ============================================================
# FROZEN ACCEPTANCE VALUES
# ============================================================

EXPECTED_MANIFEST_SHA256 = (
    "e517776af45d70c965043335cee945bb43c45db345f6fe632aa5a4417afcdb89"
)

EXPECTED_MEDIANS_SHA256 = (
    "430ad77c66809e5da827901d785f9dc871454185d55a13276eda100998df9264"
)

EXPECTED_X_SHA256 = (
    "158106e1c77479b3251586bd0327c0bba735f4f6661336902482c0bb7956d705"
)

EXPECTED_TOTAL_SEQUENCES = 23_249_497
EXPECTED_TRAIN_SEQUENCES = 16_290_424
EXPECTED_FEATURES = 23
WINDOW = 14

EXPECTED_SCALER_ROWS = (
    EXPECTED_TRAIN_SEQUENCES
    * WINDOW
)

CHUNK_SEQUENCES = 100_000


print("=" * 76)
print("E3 GATE 4E — TRAIN-ONLY SEQUENCE-WEIGHTED STANDARDSCALER")
print("=" * 76)

t0 = time.time()


# ============================================================
# HELPERS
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


# ============================================================
# 1. VERIFY FROZEN SMALL INPUTS
# ============================================================

manifest_sha = sha256_file(
    MANIFEST_PATH
)

medians_sha = sha256_file(
    MEDIANS_PATH
)

print("\nFrozen-input verification:")
print("  manifest SHA256:", manifest_sha)
print("  medians  SHA256:", medians_sha)

assert (
    manifest_sha
    == EXPECTED_MANIFEST_SHA256
)

assert (
    medians_sha
    == EXPECTED_MEDIANS_SHA256
)


# Do not reread all 27.9 GiB merely to recompute the X hash.
# Gate 4C already performed the full hash.
recorded_x_hash = (
    X_HASH_PATH
    .read_text()
    .strip()
    .split()[0]
)

print("  X.npy recorded SHA256:", recorded_x_hash)

assert (
    recorded_x_hash
    == EXPECTED_X_SHA256
)


# ============================================================
# 2. MEMORY-MAP FROZEN X
# ============================================================

X = np.load(
    X_PATH,
    mmap_mode="r",
    allow_pickle=False,
)

print("\nX metadata:")
print("  shape:", X.shape)
print("  dtype:", X.dtype)
print("  class:", type(X).__name__)

assert isinstance(X, np.memmap)

assert X.shape == (
    EXPECTED_TOTAL_SEQUENCES,
    WINDOW,
    EXPECTED_FEATURES,
)

assert X.dtype == np.float32


# ============================================================
# 3. LOAD DRIVE_ID METADATA + FEATURE NAMES
# ============================================================

with np.load(
    NPZ_PATH,
    allow_pickle=False,
) as z:

    drive_id = z[
        "drive_id"
    ].astype(
        np.int32,
        copy=False,
    )

    feature_names = (
        z["feature_names"]
        .astype(str)
    )


assert len(drive_id) == EXPECTED_TOTAL_SEQUENCES
assert len(feature_names) == EXPECTED_FEATURES


# ============================================================
# 4. BUILD DRIVE -> TRAIN LOOKUP
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

manifest = (
    manifest
    .sort_values("drive_id")
    .reset_index(drop=True)
)

expected_drive_ids = np.arange(
    len(manifest),
    dtype=np.int64,
)

assert np.array_equal(
    manifest["drive_id"]
    .to_numpy(dtype=np.int64),
    expected_drive_ids,
)

is_train_drive = (
    manifest["split"]
    .eq("train")
    .to_numpy()
)

print(
    "\nManifest drives:",
    f"{len(manifest):,}"
)

print(
    "Training drives:",
    f"{int(is_train_drive.sum()):,}"
)

assert int(
    is_train_drive.sum()
) == 56_821


# ============================================================
# 5. LOAD TRAIN-ONLY MEDIANS IN EXACT FEATURE ORDER
# ============================================================

median_df = pd.read_csv(
    MEDIANS_PATH
)

assert (
    median_df["feature"]
    .tolist()
    == feature_names.tolist()
)

medians = (
    median_df[
        "train_only_median"
    ]
    .to_numpy(
        dtype=np.float64
    )
)

assert medians.shape == (
    EXPECTED_FEATURES,
)

assert np.isfinite(
    medians
).all()

print(
    "\nTrain-only medians loaded:",
    len(medians),
)


# ============================================================
# 6. STREAM ALL TRAINING SEQUENCES
#
# Historical definition preserved:
#
# scaler.fit(
#     x[train_mask].reshape(-1, d)
# )
#
# Difference:
# NaNs are first filled using TRAIN-ONLY medians.
# ============================================================

scaler = StandardScaler()

train_sequences_seen = 0
scaler_rows_seen = 0
nan_values_imputed = 0
chunks_with_training_data = 0

n_total = len(X)

print(
    "\nStreaming training sequences..."
)

for start in range(
    0,
    n_total,
    CHUNK_SEQUENCES,
):

    stop = min(
        start + CHUNK_SEQUENCES,
        n_total,
    )

    ids = drive_id[
        start:stop
    ]

    train_mask = (
        is_train_drive[ids]
    )

    n_train = int(
        train_mask.sum()
    )

    if n_train == 0:
        continue

    # Copy only selected training rows from this chunk.
    batch = np.asarray(
        X[start:stop][train_mask],
        dtype=np.float32,
    ).copy()

    nan_mask = np.isnan(
        batch
    )

    n_nan = int(
        nan_mask.sum()
    )

    if n_nan:
        # Broadcast feature medians over
        # sequence and time dimensions.
        batch = np.where(
            nan_mask,
            medians.reshape(
                1,
                1,
                -1,
            ),
            batch,
        )

    assert not np.isnan(
        batch
    ).any()

    flat = batch.reshape(
        -1,
        EXPECTED_FEATURES,
    )

    scaler.partial_fit(
        flat
    )

    train_sequences_seen += n_train
    scaler_rows_seen += len(flat)
    nan_values_imputed += n_nan
    chunks_with_training_data += 1

    if (
        chunks_with_training_data % 25 == 0
        or stop == n_total
    ):
        print(
            f"  source sequences "
            f"{stop:,}/{n_total:,} | "
            f"train sequences seen="
            f"{train_sequences_seen:,} | "
            f"scaler rows="
            f"{scaler_rows_seen:,}"
        )

    del batch
    del flat
    del nan_mask


# ============================================================
# 7. ACCEPTANCE ASSERTIONS
# ============================================================

print("\nStreaming totals:")
print(
    "  training sequences seen:",
    f"{train_sequences_seen:,}"
)
print(
    "  scaler rows seen:",
    f"{scaler_rows_seen:,}"
)
print(
    "  NaN values imputed:",
    f"{nan_values_imputed:,}"
)

assert (
    train_sequences_seen
    == EXPECTED_TRAIN_SEQUENCES
)

assert (
    scaler_rows_seen
    == EXPECTED_SCALER_ROWS
)

assert int(
    scaler.n_samples_seen_
) == EXPECTED_SCALER_ROWS

assert len(
    scaler.mean_
) == EXPECTED_FEATURES

assert len(
    scaler.var_
) == EXPECTED_FEATURES

assert len(
    scaler.scale_
) == EXPECTED_FEATURES

assert np.isfinite(
    scaler.mean_
).all()

assert np.isfinite(
    scaler.var_
).all()

assert np.isfinite(
    scaler.scale_
).all()

assert (
    scaler.scale_ > 0
).all()


# ============================================================
# 8. SAVE NUMERIC SCALER PARAMETERS
# ============================================================

np.savez(
    OUT_SCALER_NPZ,

    feature_names=
        feature_names,

    median=
        medians.astype(
            np.float64
        ),

    mean=
        scaler.mean_.astype(
            np.float64
        ),

    var=
        scaler.var_.astype(
            np.float64
        ),

    scale=
        scaler.scale_.astype(
            np.float64
        ),

    n_samples_seen=np.asarray(
        [
            int(
                scaler.n_samples_seen_
            )
        ],
        dtype=np.int64,
    ),
)


scaler_table = pd.DataFrame({
    "feature":
        feature_names,

    "train_only_median":
        medians,

    "scaler_mean":
        scaler.mean_,

    "scaler_variance":
        scaler.var_,

    "scaler_scale":
        scaler.scale_,
})

scaler_table.to_csv(
    OUT_SCALER_CSV,
    index=False,
)


# ============================================================
# 9. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "metric":
            "total_sequence_population",
        "value":
            EXPECTED_TOTAL_SEQUENCES,
    },
    {
        "metric":
            "training_sequences_used_for_scaler",
        "value":
            train_sequences_seen,
    },
    {
        "metric":
            "window_length",
        "value":
            WINDOW,
    },
    {
        "metric":
            "flattened_training_rows_seen",
        "value":
            scaler_rows_seen,
    },
    {
        "metric":
            "feature_count",
        "value":
            EXPECTED_FEATURES,
    },
    {
        "metric":
            "nan_values_imputed_before_scaling",
        "value":
            nan_values_imputed,
    },
    {
        "metric":
            "scaler_fit_scope",
        "value":
            "training sequences only",
    },
    {
        "metric":
            "imputation_fit_scope",
        "value":
            "raw observations from training drives only",
    },
])

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)


# ============================================================
# 10. HASH OUTPUTS
# ============================================================

scaler_npz_sha = sha256_file(
    OUT_SCALER_NPZ
)

scaler_csv_sha = sha256_file(
    OUT_SCALER_CSV
)

summary_sha = sha256_file(
    OUT_SUMMARY
)


# ============================================================
# 11. REPORT
# ============================================================

print("\nSCALER PARAMETERS")
print("-" * 76)

print(
    scaler_table.to_string(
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

print("\nSHA256")
print(
    "  scaler NPZ:",
    scaler_npz_sha,
)

print(
    "  scaler CSV:",
    scaler_csv_sha,
)

print(
    "  summary:",
    summary_sha,
)

print("\nOutputs:")
print(
    OUT_SCALER_NPZ.resolve()
)
print(
    OUT_SCALER_CSV.resolve()
)
print(
    OUT_SUMMARY.resolve()
)

elapsed = (
    time.time()
    - t0
)

print(
    "\nElapsed seconds:",
    f"{elapsed:.2f}"
)

print(
    "\nE3 GATE 4E STATUS: PASS"
)
