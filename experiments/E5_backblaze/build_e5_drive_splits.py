from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ======================================================================
# PATHS
# ======================================================================

E1_ROOT = Path.home() / "hatpf_rebuild_2016"

RAW_ROOT = E1_ROOT / "extracted"

NPZ_PATH = (
    E1_ROOT
    / "rebuild_outputs"
    / "sequences_official_2016.npz"
)

OUT_ROOT = Path("e5_splits")
OUT_ROOT.mkdir(exist_ok=True)

EXPECTED_DRIVES = 81173
EXPECTED_FAILED = 1428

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


def valid_csv(path):
    """
    Official Backblaze daily CSV only.

    Excludes Apple metadata files such as:
        __MACOSX/.../._2016-01-01.csv
    """

    if path.suffix.lower() != ".csv":
        return False

    if "__MACOSX" in path.parts:
        return False

    if path.name.startswith("._"):
        return False

    return True


# ======================================================================
# GATE 1A — NPZ DRIVE UNIVERSE
# ======================================================================

print("=" * 78)
print("E5 GATE 1 — MULTI-SPLIT DRIVE MANIFEST")
print("=" * 78)

if not NPZ_PATH.exists():
    raise FileNotFoundError(
        f"Official sequence NPZ not found:\n{NPZ_PATH}"
    )

print("\nLoading official NPZ metadata only...")

npz = np.load(
    NPZ_PATH,
    mmap_mode="r",
    allow_pickle=True,
)

print("NPZ keys:")
print(sorted(npz.files))

if "unique_serials" not in npz.files:
    raise RuntimeError(
        "NPZ does not contain unique_serials."
    )

sequence_drives = np.asarray(
    npz["unique_serials"]
).astype(str)

sequence_drives = np.unique(sequence_drives)

print("\nSequence-drive universe:")
print("  unique drives =", len(sequence_drives))

if len(sequence_drives) != EXPECTED_DRIVES:
    raise RuntimeError(
        f"Expected {EXPECTED_DRIVES} drives in official NPZ; "
        f"found {len(sequence_drives)}"
    )


# ======================================================================
# GATE 1B — RECONSTRUCT OFFICIAL DRIVE FAILURE REGISTRY
# ======================================================================

csv_files = sorted(
    p for p in RAW_ROOT.rglob("*.csv")
    if valid_csv(p)
)

print("\nOfficial daily CSV discovery:")
print("  valid CSV files =", len(csv_files))

if len(csv_files) != 366:
    raise RuntimeError(
        f"Expected 366 official daily CSVs; found {len(csv_files)}"
    )


all_drives = set()
failed_drives = set()

required_cols = {
    "serial_number",
    "failure",
}

for i, path in enumerate(csv_files, start=1):

    df = pd.read_csv(
        path,
        usecols=["serial_number", "failure"],
        low_memory=False,
    )

    if not required_cols.issubset(df.columns):
        raise RuntimeError(
            f"{path}: missing required columns."
        )

    serial = (
        df["serial_number"]
        .astype(str)
        .to_numpy()
    )

    all_drives.update(serial)

    fail_mask = (
        pd.to_numeric(
            df["failure"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
        .to_numpy()
        == 1
    )

    failed_drives.update(
        serial[fail_mask]
    )

    if i % 50 == 0 or i == len(csv_files):
        print(
            f"  scanned {i:3d}/{len(csv_files)} files"
        )


all_drives = np.array(
    sorted(all_drives),
    dtype=str,
)

failed_drives = set(
    str(x) for x in failed_drives
)

print("\nOfficial drive registry:")
print("  all drives    =", len(all_drives))
print("  failed drives =", len(failed_drives))
print(
    "  nonfailed     =",
    len(all_drives) - len(failed_drives)
)

if len(all_drives) != EXPECTED_DRIVES:
    raise RuntimeError(
        f"Expected {EXPECTED_DRIVES} official drives; "
        f"found {len(all_drives)}"
    )

if len(failed_drives) != EXPECTED_FAILED:
    raise RuntimeError(
        f"Expected {EXPECTED_FAILED} officially failed drives; "
        f"found {len(failed_drives)}"
    )


# ======================================================================
# GATE 1C — OFFICIAL SOURCE ↔ NPZ DRIVE RECONCILIATION
# ======================================================================

source_set = set(all_drives)
npz_set = set(sequence_drives)

source_only = source_set - npz_set
npz_only = npz_set - source_set

print("\nDrive-universe reconciliation:")
print("  source only =", len(source_only))
print("  NPZ only    =", len(npz_only))

if source_only:
    print(
        "  example source-only:",
        sorted(source_only)[:10]
    )

if npz_only:
    print(
        "  example NPZ-only:",
        sorted(npz_only)[:10]
    )

if source_only or npz_only:
    raise RuntimeError(
        "Official source and NPZ drive universes differ."
    )


# ======================================================================
# GATE 1D — MASTER DRIVE REGISTRY
# ======================================================================

registry = pd.DataFrame({
    "serial_number": all_drives,
})

registry["failed"] = (
    registry["serial_number"]
    .isin(failed_drives)
    .astype(int)
)

registry = registry.sort_values(
    "serial_number"
).reset_index(drop=True)

registry_path = (
    OUT_ROOT
    / "official_drive_failure_registry.csv"
)

registry.to_csv(
    registry_path,
    index=False,
)

print("\nMaster registry:")
print(
    registry["failed"]
    .value_counts()
    .sort_index()
)


# ======================================================================
# GATE 1E — GENERATE 10 STRATIFIED DRIVE SPLITS
# ======================================================================

summary_rows = []
all_manifest_rows = []

X = registry["serial_number"].to_numpy()
y = registry["failed"].to_numpy()

for split_seed in SPLIT_SEEDS:

    # --------------------------------------------------------------
    # Stage 1:
    # 70% train, 30% temporary
    # --------------------------------------------------------------

    train_serials, temp_serials, train_y, temp_y = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=split_seed,
            stratify=y,
        )
    )

    # --------------------------------------------------------------
    # Stage 2:
    # temporary 30% -> 15% validation / 15% test
    # --------------------------------------------------------------

    val_serials, test_serials, val_y, test_y = (
        train_test_split(
            temp_serials,
            temp_y,
            test_size=0.50,
            random_state=split_seed,
            stratify=temp_y,
        )
    )

    parts = {
        "train": (
            np.asarray(train_serials),
            np.asarray(train_y),
        ),
        "val": (
            np.asarray(val_serials),
            np.asarray(val_y),
        ),
        "test": (
            np.asarray(test_serials),
            np.asarray(test_y),
        ),
    }

    # --------------------------------------------------------------
    # Exclusivity checks
    # --------------------------------------------------------------

    train_set = set(parts["train"][0])
    val_set = set(parts["val"][0])
    test_set = set(parts["test"][0])

    if train_set & val_set:
        raise RuntimeError(
            f"Seed {split_seed}: train/val overlap."
        )

    if train_set & test_set:
        raise RuntimeError(
            f"Seed {split_seed}: train/test overlap."
        )

    if val_set & test_set:
        raise RuntimeError(
            f"Seed {split_seed}: val/test overlap."
        )

    combined = (
        train_set
        | val_set
        | test_set
    )

    if combined != source_set:
        raise RuntimeError(
            f"Seed {split_seed}: partition union "
            "does not equal drive universe."
        )

    # --------------------------------------------------------------
    # Manifest
    # --------------------------------------------------------------

    manifest_rows = []

    for partition, (
        serials,
        labels,
    ) in parts.items():

        for serial, label in zip(
            serials,
            labels,
        ):
            manifest_rows.append({
                "split_seed": split_seed,
                "serial_number": str(serial),
                "failed": int(label),
                "partition": partition,
            })

    manifest = pd.DataFrame(
        manifest_rows
    )

    manifest = manifest.sort_values(
        [
            "partition",
            "serial_number",
        ]
    ).reset_index(drop=True)

    if len(manifest) != EXPECTED_DRIVES:
        raise RuntimeError(
            f"Seed {split_seed}: manifest has "
            f"{len(manifest)} rows."
        )

    if manifest["serial_number"].duplicated().any():
        raise RuntimeError(
            f"Seed {split_seed}: duplicate drive."
        )

    manifest_path = (
        OUT_ROOT
        / f"drive_split_seed_{split_seed}.csv"
    )

    manifest.to_csv(
        manifest_path,
        index=False,
    )

    # --------------------------------------------------------------
    # Partition summary
    # --------------------------------------------------------------

    for partition in [
        "train",
        "val",
        "test",
    ]:

        d = manifest[
            manifest["partition"]
            == partition
        ]

        total = len(d)
        failures = int(
            d["failed"].sum()
        )
        nonfailures = (
            total - failures
        )

        summary_rows.append({
            "split_seed": split_seed,
            "partition": partition,
            "drives": total,
            "failed_drives": failures,
            "nonfailed_drives": nonfailures,
            "failure_prevalence_pct": (
                100.0 * failures / total
            ),
            "manifest_sha256": (
                sha256(manifest_path)
            ),
        })

    all_manifest_rows.extend(
        manifest_rows
    )


# ======================================================================
# GATE 1F — CROSS-SPLIT SUMMARY
# ======================================================================

summary = pd.DataFrame(
    summary_rows
)

summary_path = (
    OUT_ROOT
    / "drive_split_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False,
    float_format="%.12g",
)


# ======================================================================
# GATE 1G — VERIFY FAILURE COUNTS AND SIZES
# ======================================================================

print("\n" + "=" * 78)
print("SPLIT SUMMARY")
print("=" * 78)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\n" + "=" * 78)
print("PER-SEED INTEGRITY")
print("=" * 78)

for split_seed in SPLIT_SEEDS:

    d = summary[
        summary["split_seed"]
        == split_seed
    ]

    total_drives = int(
        d["drives"].sum()
    )

    total_failed = int(
        d["failed_drives"].sum()
    )

    if total_drives != EXPECTED_DRIVES:
        raise RuntimeError(
            f"Seed {split_seed}: total drives "
            f"{total_drives}"
        )

    if total_failed != EXPECTED_FAILED:
        raise RuntimeError(
            f"Seed {split_seed}: total failures "
            f"{total_failed}"
        )

    print(
        f"seed {split_seed}: "
        f"drives={total_drives}, "
        f"failed={total_failed}, "
        "overlap=0"
    )


# ======================================================================
# GATE 1H — FREEZE MANIFEST HASHES
# ======================================================================

hash_rows = []

for path in sorted(
    OUT_ROOT.glob("drive_split_seed_*.csv")
):

    hash_rows.append({
        "file": path.name,
        "sha256": sha256(path),
    })

hash_df = pd.DataFrame(
    hash_rows
)

hash_path = (
    OUT_ROOT
    / "drive_split_sha256.csv"
)

hash_df.to_csv(
    hash_path,
    index=False,
)


# ======================================================================
# PROTOCOL RECORD
# ======================================================================

protocol = {
    "purpose": (
        "E5 corrected Backblaze "
        "multi-split robustness evaluation"
    ),
    "official_drive_count": (
        EXPECTED_DRIVES
    ),
    "official_failed_drive_count": (
        EXPECTED_FAILED
    ),
    "split_seeds": SPLIT_SEEDS,
    "split_unit": "unique serial_number",
    "stratification_label": (
        "official drive-level failure"
    ),
    "train_fraction": 0.70,
    "validation_fraction": 0.15,
    "test_fraction": 0.15,
    "failure_label_source": (
        "official 2016 Backblaze daily CSVs"
    ),
    "sequence_y_used_to_define_failure": False,
    "preprocessing_fitted_before_split": False,
    "model_training_performed": False,
    "test_used_for_selection": False,
}

protocol_path = (
    OUT_ROOT
    / "E5_split_protocol.json"
)

protocol_path.write_text(
    json.dumps(
        protocol,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)


# ======================================================================
# FINAL OUTPUT
# ======================================================================

print("\n" + "=" * 78)
print("FROZEN MANIFEST HASHES")
print("=" * 78)

print(
    hash_df.to_string(
        index=False
    )
)

print("\nAdditional files:")
print(
    f"  {registry_path}"
)
print(
    f"  {summary_path}"
)
print(
    f"  {hash_path}"
)
print(
    f"  {protocol_path}"
)

print("\nSHA256:")
for p in [
    registry_path,
    summary_path,
    hash_path,
    protocol_path,
    Path(__file__),
]:
    print(
        sha256(p),
        p,
    )

print("\n" + "=" * 78)
print("E5 GATE 1 COMPUTATION: PASS")
print("=" * 78)
print(
    "10 drive-level splits created:"
)
print(
    "seeds 100-109"
)
print(
    "Official failure labels used: YES"
)
print(
    "Sequence y used for drive failure status: NO"
)
print(
    "Train/validation/test drive overlap: ZERO"
)
print(
    "Preprocessing fitted: NO"
)
print(
    "Model training performed: NO"
)
print(
    "Test metrics accessed: NO"
)
