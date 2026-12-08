from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


# ============================================================
# FROZEN INPUTS
# ============================================================

NPZ_PATH = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

MANIFEST_PATH = Path(
    "drive_split_manifest.csv"
)

OUT_PROXY = Path(
    "E3_tuning_proxy_indices.npz"
)

OUT_SUMMARY = Path(
    "E3_tuning_proxy_summary.csv"
)


# ============================================================
# FROZEN PROTOCOL
# ============================================================

PROXY_SAMPLING_SEED = 42
NEGATIVE_TO_POSITIVE_RATIO = 50

EXPECTED_TOTAL_SEQUENCES = 23_249_497
EXPECTED_TRAIN_SEQUENCES = 16_290_424
EXPECTED_TRAIN_POSITIVES = 6_343
EXPECTED_TRAIN_NEGATIVES = 16_284_081

EXPECTED_PROXY_NEGATIVES = (
    EXPECTED_TRAIN_POSITIVES
    * NEGATIVE_TO_POSITIVE_RATIO
)

EXPECTED_PROXY_TOTAL = (
    EXPECTED_TRAIN_POSITIVES
    + EXPECTED_PROXY_NEGATIVES
)

EXPECTED_MANIFEST_SHA256 = (
    "e517776af45d70c965043335cee945bb43c45db345f6fe632aa5a4417afcdb89"
)


print("=" * 76)
print("E3 GATE 5A — FROZEN 1:50 TRAINING PROXY")
print("=" * 76)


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
# 1. VERIFY FROZEN MANIFEST
# ============================================================

manifest_sha = sha256_file(
    MANIFEST_PATH
)

print(
    "\nManifest SHA256:",
    manifest_sha
)

assert (
    manifest_sha
    == EXPECTED_MANIFEST_SHA256
)


# ============================================================
# 2. LOAD DRIVE SPLIT MAP
# ============================================================

manifest = pd.read_csv(
    MANIFEST_PATH
)

manifest = (
    manifest
    .sort_values("drive_id")
    .reset_index(drop=True)
)

assert np.array_equal(
    manifest["drive_id"].to_numpy(),
    np.arange(len(manifest))
)

split_values = (
    manifest["split"]
    .astype(str)
    .to_numpy()
)

is_train_drive = (
    split_values == "train"
)

is_val_drive = (
    split_values == "val"
)

is_test_drive = (
    split_values == "test"
)

assert (
    is_train_drive.sum()
    + is_val_drive.sum()
    + is_test_drive.sum()
    == len(manifest)
)


# ============================================================
# 3. LOAD SMALL NPZ ARRAYS ONLY
# ============================================================

with np.load(
    NPZ_PATH,
    allow_pickle=False,
) as z:

    y = z[
        "y"
    ].astype(
        np.uint8,
        copy=False,
    )

    drive_id = z[
        "drive_id"
    ].astype(
        np.int32,
        copy=False,
    )


assert len(y) == EXPECTED_TOTAL_SEQUENCES
assert len(drive_id) == EXPECTED_TOTAL_SEQUENCES


# ============================================================
# 4. IDENTIFY TRAIN / VAL / TEST SEQUENCES
# ============================================================

sequence_is_train = (
    is_train_drive[
        drive_id
    ]
)

sequence_is_val = (
    is_val_drive[
        drive_id
    ]
)

sequence_is_test = (
    is_test_drive[
        drive_id
    ]
)

assert np.all(
    sequence_is_train.astype(np.uint8)
    + sequence_is_val.astype(np.uint8)
    + sequence_is_test.astype(np.uint8)
    == 1
)

n_train = int(
    sequence_is_train.sum()
)

print(
    "\nTraining sequences:",
    f"{n_train:,}"
)

assert n_train == EXPECTED_TRAIN_SEQUENCES


# ============================================================
# 5. FIND TRAIN POSITIVE / NEGATIVE INDICES
# ============================================================

train_positive_indices = np.flatnonzero(
    sequence_is_train
    & (y == 1)
).astype(np.int64)

train_negative_indices = np.flatnonzero(
    sequence_is_train
    & (y == 0)
).astype(np.int64)


print(
    "Training positives:",
    f"{len(train_positive_indices):,}"
)

print(
    "Training negatives:",
    f"{len(train_negative_indices):,}"
)

assert (
    len(train_positive_indices)
    == EXPECTED_TRAIN_POSITIVES
)

assert (
    len(train_negative_indices)
    == EXPECTED_TRAIN_NEGATIVES
)


# ============================================================
# 6. SAMPLE 50 NEGATIVES PER POSITIVE
#
# Sampling is:
# - training partition only
# - without replacement
# - fixed RNG seed
#
# All training positives are retained.
# ============================================================

rng = np.random.default_rng(
    PROXY_SAMPLING_SEED
)

sampled_negative_indices = rng.choice(
    train_negative_indices,
    size=EXPECTED_PROXY_NEGATIVES,
    replace=False,
).astype(np.int64)


assert (
    len(np.unique(sampled_negative_indices))
    == EXPECTED_PROXY_NEGATIVES
)

assert not np.intersect1d(
    train_positive_indices,
    sampled_negative_indices,
).size


# ============================================================
# 7. BUILD FROZEN PROXY INDEX VECTOR
#
# Shuffle once with the same fixed proxy RNG.
# Model DataLoaders may reshuffle per training seed later.
# ============================================================

proxy_indices = np.concatenate(
    [
        train_positive_indices,
        sampled_negative_indices,
    ]
)

proxy_labels = np.concatenate(
    [
        np.ones(
            len(train_positive_indices),
            dtype=np.uint8,
        ),
        np.zeros(
            len(sampled_negative_indices),
            dtype=np.uint8,
        ),
    ]
)

perm = rng.permutation(
    len(proxy_indices)
)

proxy_indices = (
    proxy_indices[perm]
)

proxy_labels = (
    proxy_labels[perm]
)


# ============================================================
# 8. PROXY ACCEPTANCE CHECKS
# ============================================================

assert len(proxy_indices) == EXPECTED_PROXY_TOTAL

assert int(
    proxy_labels.sum()
) == EXPECTED_TRAIN_POSITIVES

assert int(
    (proxy_labels == 0).sum()
) == EXPECTED_PROXY_NEGATIVES

assert len(
    np.unique(proxy_indices)
) == EXPECTED_PROXY_TOTAL

# Every proxy index must be training-only.
assert np.all(
    sequence_is_train[
        proxy_indices
    ]
)

# Labels must match frozen E1 labels exactly.
assert np.array_equal(
    proxy_labels,
    y[proxy_indices],
)

# Explicit leakage assertions.
assert not np.any(
    sequence_is_val[
        proxy_indices
    ]
)

assert not np.any(
    sequence_is_test[
        proxy_indices
    ]
)


# ============================================================
# 9. DRIVE COVERAGE DIAGNOSTICS
# ============================================================

proxy_drive_ids = drive_id[
    proxy_indices
]

positive_drive_ids = drive_id[
    train_positive_indices
]

negative_proxy_drive_ids = drive_id[
    sampled_negative_indices
]

proxy_unique_drives = int(
    np.unique(
        proxy_drive_ids
    ).size
)

positive_unique_drives = int(
    np.unique(
        positive_drive_ids
    ).size
)

negative_proxy_unique_drives = int(
    np.unique(
        negative_proxy_drive_ids
    ).size
)


# ============================================================
# 10. SAVE PROXY ARTIFACT
# ============================================================

np.savez(
    OUT_PROXY,

    proxy_indices=
        proxy_indices,

    proxy_labels=
        proxy_labels,

    all_train_positive_indices=
        train_positive_indices,

    sampled_train_negative_indices=
        sampled_negative_indices,

    proxy_sampling_seed=np.asarray(
        [PROXY_SAMPLING_SEED],
        dtype=np.int64,
    ),

    negative_to_positive_ratio=np.asarray(
        [NEGATIVE_TO_POSITIVE_RATIO],
        dtype=np.int64,
    ),
)


# ============================================================
# 11. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "metric":
            "proxy_sampling_seed",
        "value":
            PROXY_SAMPLING_SEED,
    },
    {
        "metric":
            "negative_to_positive_ratio",
        "value":
            NEGATIVE_TO_POSITIVE_RATIO,
    },
    {
        "metric":
            "training_population_sequences",
        "value":
            EXPECTED_TRAIN_SEQUENCES,
    },
    {
        "metric":
            "training_population_positives",
        "value":
            EXPECTED_TRAIN_POSITIVES,
    },
    {
        "metric":
            "training_population_negatives",
        "value":
            EXPECTED_TRAIN_NEGATIVES,
    },
    {
        "metric":
            "proxy_total_sequences",
        "value":
            len(proxy_indices),
    },
    {
        "metric":
            "proxy_positive_sequences",
        "value":
            int(proxy_labels.sum()),
    },
    {
        "metric":
            "proxy_negative_sequences",
        "value":
            int((proxy_labels == 0).sum()),
    },
    {
        "metric":
            "proxy_positive_rate",
        "value":
            float(proxy_labels.mean()),
    },
    {
        "metric":
            "proxy_unique_drives",
        "value":
            proxy_unique_drives,
    },
    {
        "metric":
            "positive_proxy_unique_drives",
        "value":
            positive_unique_drives,
    },
    {
        "metric":
            "negative_proxy_unique_drives",
        "value":
            negative_proxy_unique_drives,
    },
    {
        "metric":
            "validation_indices_in_proxy",
        "value":
            int(
                sequence_is_val[
                    proxy_indices
                ].sum()
            ),
    },
    {
        "metric":
            "test_indices_in_proxy",
        "value":
            int(
                sequence_is_test[
                    proxy_indices
                ].sum()
            ),
    },
])

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)


# ============================================================
# 12. HASH / REPORT
# ============================================================

proxy_sha = sha256_file(
    OUT_PROXY
)

summary_sha = sha256_file(
    OUT_SUMMARY
)

print("\nFROZEN PROXY")
print("-" * 76)

print(
    summary.to_string(
        index=False
    )
)

print("\nSHA256")
print(
    "  proxy NPZ:",
    proxy_sha,
)

print(
    "  summary:",
    summary_sha,
)

print("\nOutputs:")
print(
    OUT_PROXY.resolve()
)
print(
    OUT_SUMMARY.resolve()
)

print(
    "\nE3 GATE 5A STATUS: PASS"
)
