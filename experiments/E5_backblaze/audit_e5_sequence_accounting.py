from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


# ======================================================================
# PATHS / CONSTANTS
# ======================================================================

NPZ_PATH = (
    Path.home()
    / "hatpf_rebuild_2016"
    / "rebuild_outputs"
    / "sequences_official_2016.npz"
)

SPLIT_ROOT = Path("e5_splits")

OUT_PATH = (
    SPLIT_ROOT
    / "E5_sequence_accounting.csv"
)

EXPECTED_TOTAL_SEQUENCES = 23_249_497
EXPECTED_POSITIVES = 9_032
EXPECTED_DRIVES = 81_173
EXPECTED_FAILED_DRIVES = 1_428
EXPECTED_POSITIVE_CONTRIBUTING_FAILED_DRIVES = 1_307

SPLIT_SEEDS = list(range(100, 110))


# ======================================================================
# HELPERS
# ======================================================================

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


# ======================================================================
# LOAD OFFICIAL SEQUENCE DATA
# ======================================================================

print("=" * 78)
print("E5 GATE 2 — SPLIT-SPECIFIC SEQUENCE ACCOUNTING")
print("=" * 78)

npz = np.load(
    NPZ_PATH,
    allow_pickle=True,
)

required_keys = {
    "drive_id",
    "unique_serials",
    "y",
}

missing = required_keys - set(npz.files)

if missing:
    raise RuntimeError(
        f"Missing NPZ keys: {sorted(missing)}"
    )

drive_id = np.asarray(
    npz["drive_id"]
)

unique_serials = np.asarray(
    npz["unique_serials"]
).astype(str)

y = np.asarray(
    npz["y"]
).astype(np.int64)


# ======================================================================
# VERIFY NPZ INTERNAL ACCOUNTING
# ======================================================================

print("\nNPZ INTERNAL AUDIT")
print("-" * 78)

print("drive_id shape       =", drive_id.shape)
print("y shape              =", y.shape)
print("unique_serials       =", len(unique_serials))
print("drive_id dtype       =", drive_id.dtype)
print("y dtype              =", y.dtype)
print("drive_id min         =", int(drive_id.min()))
print("drive_id max         =", int(drive_id.max()))
print("positive sequences   =", int(y.sum()))
print("total sequences      =", len(y))

if len(y) != EXPECTED_TOTAL_SEQUENCES:
    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL_SEQUENCES} sequences; "
        f"found {len(y)}"
    )

if int(y.sum()) != EXPECTED_POSITIVES:
    raise RuntimeError(
        f"Expected {EXPECTED_POSITIVES} positives; "
        f"found {int(y.sum())}"
    )

if len(unique_serials) != EXPECTED_DRIVES:
    raise RuntimeError(
        f"Expected {EXPECTED_DRIVES} unique drives; "
        f"found {len(unique_serials)}"
    )

if int(drive_id.min()) != 0:
    raise RuntimeError(
        "drive_id does not begin at zero."
    )

if int(drive_id.max()) != EXPECTED_DRIVES - 1:
    raise RuntimeError(
        "drive_id maximum is inconsistent with "
        "unique_serials indexing."
    )


# ======================================================================
# PER-DRIVE SEQUENCE COUNTS
# ======================================================================

sequence_count_by_drive = np.bincount(
    drive_id,
    minlength=EXPECTED_DRIVES,
)

positive_count_by_drive = np.bincount(
    drive_id,
    weights=y,
    minlength=EXPECTED_DRIVES,
).astype(np.int64)

if int(sequence_count_by_drive.sum()) != EXPECTED_TOTAL_SEQUENCES:
    raise RuntimeError(
        "Per-drive sequence counts do not reconcile."
    )

if int(positive_count_by_drive.sum()) != EXPECTED_POSITIVES:
    raise RuntimeError(
        "Per-drive positive counts do not reconcile."
    )

serial_to_drive_id = {
    serial: idx
    for idx, serial in enumerate(unique_serials)
}

print("\nPER-DRIVE RECONCILIATION")
print("-" * 78)

print(
    "drives with >=1 sequence =",
    int((sequence_count_by_drive > 0).sum())
)

print(
    "drives with >=1 positive sequence =",
    int((positive_count_by_drive > 0).sum())
)

if int((positive_count_by_drive > 0).sum()) != (
    EXPECTED_POSITIVE_CONTRIBUTING_FAILED_DRIVES
):
    raise RuntimeError(
        "Positive-contributing drive count does not match E1."
    )


# ======================================================================
# ACCOUNT FOR EACH FROZEN SPLIT
# ======================================================================

rows = []

for split_seed in SPLIT_SEEDS:

    manifest_path = (
        SPLIT_ROOT
        / f"drive_split_seed_{split_seed}.csv"
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            manifest_path
        )

    manifest = pd.read_csv(
        manifest_path,
        dtype={
            "serial_number": str,
            "failed": int,
            "partition": str,
        },
    )

    if len(manifest) != EXPECTED_DRIVES:
        raise RuntimeError(
            f"Seed {split_seed}: expected "
            f"{EXPECTED_DRIVES} manifest rows; "
            f"found {len(manifest)}"
        )

    manifest["drive_id"] = (
        manifest["serial_number"]
        .map(serial_to_drive_id)
    )

    if manifest["drive_id"].isna().any():
        bad = (
            manifest[
                manifest["drive_id"].isna()
            ]["serial_number"]
            .head(10)
            .tolist()
        )

        raise RuntimeError(
            f"Seed {split_seed}: serials absent "
            f"from NPZ mapping: {bad}"
        )

    manifest["drive_id"] = (
        manifest["drive_id"]
        .astype(np.int64)
    )

    if manifest["drive_id"].duplicated().any():
        raise RuntimeError(
            f"Seed {split_seed}: duplicate drive_id."
        )

    manifest["sequence_count"] = (
        sequence_count_by_drive[
            manifest["drive_id"].to_numpy()
        ]
    )

    manifest["positive_sequence_count"] = (
        positive_count_by_drive[
            manifest["drive_id"].to_numpy()
        ]
    )

    # A drive is positive-contributing if at least one
    # valid sequence falls within the 1–7 day horizon.
    manifest["positive_contributing"] = (
        manifest["positive_sequence_count"] > 0
    ).astype(int)

    # Official failures that produce no eligible positive sequence.
    manifest["failed_without_positive_sequence"] = (
        (manifest["failed"] == 1)
        & (manifest["positive_contributing"] == 0)
    ).astype(int)

    # Safety: no officially nonfailed drive may contain a
    # positive sequence.
    invalid = manifest[
        (manifest["failed"] == 0)
        & (manifest["positive_sequence_count"] > 0)
    ]

    if len(invalid) != 0:
        raise RuntimeError(
            f"Seed {split_seed}: found positive sequences "
            "on officially nonfailed drives."
        )

    for partition in [
        "train",
        "val",
        "test",
    ]:

        d = manifest[
            manifest["partition"] == partition
        ]

        sequences = int(
            d["sequence_count"].sum()
        )

        positives = int(
            d["positive_sequence_count"].sum()
        )

        negatives = (
            sequences - positives
        )

        failed_drives = int(
            d["failed"].sum()
        )

        positive_drives = int(
            d["positive_contributing"].sum()
        )

        failed_no_positive = int(
            d[
                "failed_without_positive_sequence"
            ].sum()
        )

        if (
            positive_drives
            + failed_no_positive
            != failed_drives
        ):
            raise RuntimeError(
                f"Seed {split_seed} {partition}: "
                "failed-drive accounting mismatch."
            )

        rows.append({
            "split_seed": split_seed,
            "partition": partition,

            "drives": len(d),
            "failed_drives": failed_drives,

            "positive_contributing_failed_drives":
                positive_drives,

            "failed_drives_without_positive_sequence":
                failed_no_positive,

            "sequences": sequences,
            "positive_sequences": positives,
            "negative_sequences": negatives,

            "sequence_positive_prevalence_pct":
                (
                    100.0 * positives / sequences
                    if sequences > 0
                    else np.nan
                ),
        })


# ======================================================================
# SUMMARY TABLE
# ======================================================================

out = pd.DataFrame(rows)

out.to_csv(
    OUT_PATH,
    index=False,
    float_format="%.12g",
)

print("\n" + "=" * 78)
print("SEQUENCE ACCOUNTING BY SPLIT")
print("=" * 78)

print(
    out.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}",
    )
)


# ======================================================================
# PER-SEED RECONCILIATION
# ======================================================================

print("\n" + "=" * 78)
print("PER-SEED RECONCILIATION")
print("=" * 78)

for split_seed in SPLIT_SEEDS:

    d = out[
        out["split_seed"] == split_seed
    ]

    total_seq = int(
        d["sequences"].sum()
    )

    total_pos = int(
        d["positive_sequences"].sum()
    )

    total_failed = int(
        d["failed_drives"].sum()
    )

    total_positive_drives = int(
        d[
            "positive_contributing_failed_drives"
        ].sum()
    )

    total_failed_no_positive = int(
        d[
            "failed_drives_without_positive_sequence"
        ].sum()
    )

    checks = {
        "sequences": (
            total_seq
            == EXPECTED_TOTAL_SEQUENCES
        ),
        "positives": (
            total_pos
            == EXPECTED_POSITIVES
        ),
        "failed_drives": (
            total_failed
            == EXPECTED_FAILED_DRIVES
        ),
        "positive_contributing_failed_drives": (
            total_positive_drives
            == EXPECTED_POSITIVE_CONTRIBUTING_FAILED_DRIVES
        ),
        "failed_without_positive": (
            total_failed_no_positive
            == (
                EXPECTED_FAILED_DRIVES
                - EXPECTED_POSITIVE_CONTRIBUTING_FAILED_DRIVES
            )
        ),
    }

    if not all(checks.values()):
        raise RuntimeError(
            f"Seed {split_seed}: reconciliation failed "
            f"{checks}"
        )

    print(
        f"seed {split_seed}: "
        f"seq={total_seq:,}, "
        f"pos={total_pos:,}, "
        f"failed={total_failed:,}, "
        f"positive-drives={total_positive_drives:,}, "
        f"failed-no-positive={total_failed_no_positive:,}"
    )


# ======================================================================
# CROSS-SPLIT RANGE DIAGNOSTICS
# ======================================================================

print("\n" + "=" * 78)
print("PARTITION RANGE DIAGNOSTICS ACROSS 10 SPLITS")
print("=" * 78)

for partition in [
    "train",
    "val",
    "test",
]:

    d = out[
        out["partition"] == partition
    ]

    print(f"\n{partition.upper()}")

    for col in [
        "sequences",
        "positive_sequences",
        "positive_contributing_failed_drives",
        "failed_drives_without_positive_sequence",
        "sequence_positive_prevalence_pct",
    ]:

        print(
            f"  {col}: "
            f"min={d[col].min():.8f} "
            f"max={d[col].max():.8f} "
            f"mean={d[col].mean():.8f}"
        )


# ======================================================================
# HASH / STATUS
# ======================================================================

print("\n" + "=" * 78)
print("OUTPUT")
print("=" * 78)

print(
    sha256(OUT_PATH),
    OUT_PATH,
)

print(
    sha256(Path(__file__)),
    Path(__file__).resolve(),
)

print("\n" + "=" * 78)
print("E5 GATE 2 COMPUTATION: PASS")
print("=" * 78)

print(
    "Split manifests modified: NO"
)
print(
    "Preprocessing fitted: NO"
)
print(
    "Model training performed: NO"
)
print(
    "Test predictions/metrics accessed: NO"
)
