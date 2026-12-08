from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS / FROZEN PROTOCOL
# ============================================================

OFFICIAL_ROOT = Path(
    "/home/ndennis/hatpf_rebuild_2016/extracted"
)

NPZ_PATH = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

OUT_MANIFEST = Path("drive_split_manifest.csv")
OUT_SUMMARY = Path("E3_split_summary.csv")

SPLIT_SEED = 42

EXPECTED_DAILY_FILES = 366
EXPECTED_NPZ_DRIVES = 81_173
EXPECTED_FAILED_DRIVES = 1_428
EXPECTED_SEQUENCES = 23_249_497
EXPECTED_POSITIVES = 9_032


print("=" * 76)
print("E3 GATE 3B — OFFICIAL DRIVE-LEVEL SPLIT")
print("=" * 76)


# ============================================================
# 1. DISCOVER OFFICIAL DAILY FILES
# ============================================================

files = sorted(
    p
    for p in OFFICIAL_ROOT.rglob("*.csv")
    if "__MACOSX" not in str(p)
    and not p.name.startswith("._")
)

print(
    f"\nOfficial daily CSV files: "
    f"{len(files):,}"
)

assert len(files) == EXPECTED_DAILY_FILES


# ============================================================
# 2. BUILD OFFICIAL DRIVE-LEVEL FAILURE TABLE
# ============================================================

drive_failure = {}

for i, path in enumerate(files, start=1):

    part = pd.read_csv(
        path,
        usecols=[
            "serial_number",
            "failure",
        ],
        low_memory=False,
    )

    part = part.dropna(
        subset=["serial_number"]
    )

    part["serial_number"] = (
        part["serial_number"]
        .astype(str)
    )

    part["failure"] = (
        pd.to_numeric(
            part["failure"],
            errors="coerce",
        )
        .fillna(0)
        .astype(np.uint8)
    )

    # One row per drive for this day.
    daily = (
        part.groupby(
            "serial_number",
            as_index=False,
        )["failure"]
        .max()
    )

    for serial, failure in zip(
        daily["serial_number"],
        daily["failure"],
    ):
        previous = drive_failure.get(
            serial,
            0,
        )

        if failure > previous:
            drive_failure[serial] = int(failure)
        elif serial not in drive_failure:
            drive_failure[serial] = int(failure)

    if i % 50 == 0:
        print(
            f"  processed "
            f"{i:,}/{len(files):,} files"
        )


official_drives = pd.DataFrame({
    "serial_number":
        list(drive_failure.keys()),
    "official_failed":
        list(drive_failure.values()),
})

official_drives = (
    official_drives
    .sort_values("serial_number")
    .reset_index(drop=True)
)

n_official_drives = len(official_drives)

n_official_failed = int(
    official_drives[
        "official_failed"
    ].sum()
)

print(
    f"\nOfficial unique drives: "
    f"{n_official_drives:,}"
)

print(
    f"Official failed drives: "
    f"{n_official_failed:,}"
)

assert n_official_drives == EXPECTED_NPZ_DRIVES
assert n_official_failed == EXPECTED_FAILED_DRIVES


# ============================================================
# 3. LOAD NPZ METADATA
# ============================================================

print("\nLoading NPZ metadata...")

with np.load(
    NPZ_PATH,
    allow_pickle=False,
) as z:

    unique_serials = (
        z["unique_serials"]
        .astype(str)
    )

    drive_id = z["drive_id"]
    y = z["y"]

    total_sequences = int(
        z["total_sequences"][0]
    )

    positive_sequences = int(
        z["positive_sequences"][0]
    )


print(
    f"NPZ unique serials: "
    f"{len(unique_serials):,}"
)

print(
    f"NPZ total sequences: "
    f"{total_sequences:,}"
)

print(
    f"NPZ positive sequences: "
    f"{positive_sequences:,}"
)

assert len(unique_serials) == EXPECTED_NPZ_DRIVES
assert total_sequences == EXPECTED_SEQUENCES
assert positive_sequences == EXPECTED_POSITIVES
assert len(drive_id) == EXPECTED_SEQUENCES
assert len(y) == EXPECTED_SEQUENCES


# ============================================================
# 4. EXACT SERIAL RECONCILIATION
# ============================================================

npz_serial_set = set(
    unique_serials.tolist()
)

official_serial_set = set(
    official_drives[
        "serial_number"
    ].tolist()
)

missing_from_official = (
    npz_serial_set
    - official_serial_set
)

missing_from_npz = (
    official_serial_set
    - npz_serial_set
)

print(
    f"\nNPZ serials absent from official table: "
    f"{len(missing_from_official):,}"
)

print(
    f"Official serials absent from NPZ: "
    f"{len(missing_from_npz):,}"
)

assert not missing_from_official
assert not missing_from_npz


# ============================================================
# 5. ALIGN OFFICIAL FAILURE LABEL TO NPZ DRIVE_ID
# ============================================================

failure_lookup = dict(
    zip(
        official_drives[
            "serial_number"
        ],
        official_drives[
            "official_failed"
        ],
    )
)

drive_table = pd.DataFrame({
    "drive_id":
        np.arange(
            len(unique_serials),
            dtype=np.int32,
        ),
    "serial_number":
        unique_serials,
})

drive_table["official_failed"] = (
    drive_table["serial_number"]
    .map(failure_lookup)
)

assert (
    drive_table[
        "official_failed"
    ].notna().all()
)

drive_table["official_failed"] = (
    drive_table[
        "official_failed"
    ].astype(np.uint8)
)

assert int(
    drive_table[
        "official_failed"
    ].sum()
) == EXPECTED_FAILED_DRIVES


# ============================================================
# 6. STRATIFIED 70 / 15 / 15 DRIVE SPLIT
#
# First split:
#   train = 70%
#   temporary = 30%
#
# Second split temporary equally:
#   validation = 15%
#   test = 15%
# ============================================================

all_idx = np.arange(
    len(drive_table)
)

train_idx, temp_idx = train_test_split(
    all_idx,
    test_size=0.30,
    random_state=SPLIT_SEED,
    shuffle=True,
    stratify=drive_table[
        "official_failed"
    ].to_numpy(),
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SPLIT_SEED,
    shuffle=True,
    stratify=drive_table.iloc[
        temp_idx
    ][
        "official_failed"
    ].to_numpy(),
)

split = np.full(
    len(drive_table),
    "",
    dtype="<U5",
)

split[train_idx] = "train"
split[val_idx] = "val"
split[test_idx] = "test"

drive_table["split"] = split


# ============================================================
# 7. DRIVE-LEVEL ASSERTIONS
# ============================================================

assert (
    drive_table["split"] != ""
).all()

assert (
    drive_table["serial_number"]
    .duplicated()
    .sum()
    == 0
)

train_serials = set(
    drive_table.loc[
        drive_table["split"] == "train",
        "serial_number",
    ]
)

val_serials = set(
    drive_table.loc[
        drive_table["split"] == "val",
        "serial_number",
    ]
)

test_serials = set(
    drive_table.loc[
        drive_table["split"] == "test",
        "serial_number",
    ]
)

assert train_serials.isdisjoint(val_serials)
assert train_serials.isdisjoint(test_serials)
assert val_serials.isdisjoint(test_serials)

assert (
    len(train_serials)
    + len(val_serials)
    + len(test_serials)
    == EXPECTED_NPZ_DRIVES
)

print(
    "\nStrict serial-number isolation: PASS"
)


# ============================================================
# 8. SEQUENCE COUNTS BY SPLIT
#
# drive_id is an integer index into drive_table.
# ============================================================

drive_to_split_code = np.empty(
    len(drive_table),
    dtype=np.uint8,
)

# 0=train, 1=val, 2=test
drive_to_split_code[
    drive_table["split"].to_numpy()
    == "train"
] = 0

drive_to_split_code[
    drive_table["split"].to_numpy()
    == "val"
] = 1

drive_to_split_code[
    drive_table["split"].to_numpy()
    == "test"
] = 2

sequence_split_code = (
    drive_to_split_code[drive_id]
)


# ============================================================
# 9. SUMMARY
# ============================================================

summary_rows = []

for split_name, code in [
    ("train", 0),
    ("val", 1),
    ("test", 2),
]:

    drive_mask = (
        drive_table["split"]
        == split_name
    )

    seq_mask = (
        sequence_split_code
        == code
    )

    n_drives = int(
        drive_mask.sum()
    )

    failed_drives = int(
        drive_table.loc[
            drive_mask,
            "official_failed",
        ].sum()
    )

    n_sequences = int(
        seq_mask.sum()
    )

    n_positive = int(
        y[seq_mask].sum()
    )

    n_negative = (
        n_sequences
        - n_positive
    )

    summary_rows.append({
        "split":
            split_name,

        "drive_count":
            n_drives,

        "drive_share":
            n_drives
            / EXPECTED_NPZ_DRIVES,

        "failed_drive_count":
            failed_drives,

        "failed_drive_rate":
            failed_drives
            / n_drives,

        "sequence_count":
            n_sequences,

        "positive_sequences":
            n_positive,

        "negative_sequences":
            n_negative,

        "positive_sequence_rate":
            n_positive
            / n_sequences,
    })


summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# 10. FINAL CONSISTENCY ASSERTIONS
# ============================================================

assert int(
    summary[
        "drive_count"
    ].sum()
) == EXPECTED_NPZ_DRIVES

assert int(
    summary[
        "failed_drive_count"
    ].sum()
) == EXPECTED_FAILED_DRIVES

assert int(
    summary[
        "sequence_count"
    ].sum()
) == EXPECTED_SEQUENCES

assert int(
    summary[
        "positive_sequences"
    ].sum()
) == EXPECTED_POSITIVES

assert int(
    summary[
        "negative_sequences"
    ].sum()
) == (
    EXPECTED_SEQUENCES
    - EXPECTED_POSITIVES
)


# ============================================================
# 11. MANIFEST HASH
# ============================================================

drive_table.to_csv(
    OUT_MANIFEST,
    index=False,
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)

manifest_sha256 = hashlib.sha256(
    OUT_MANIFEST.read_bytes()
).hexdigest()

print("\nDRIVE-LEVEL SPLIT")
print("-" * 76)

print(
    drive_table.groupby(
        "split"
    ).agg(
        drives=(
            "serial_number",
            "size",
        ),
        failed_drives=(
            "official_failed",
            "sum",
        ),
    )
)

print("\nSEQUENCE-LEVEL SUMMARY")
print("-" * 76)

print(
    summary.to_string(
        index=False
    )
)

print(
    "\nManifest SHA256:",
    manifest_sha256,
)

print("\nOutputs:")
print(OUT_MANIFEST.resolve())
print(OUT_SUMMARY.resolve())

print(
    "\nE3 GATE 3B STATUS: PASS"
)
