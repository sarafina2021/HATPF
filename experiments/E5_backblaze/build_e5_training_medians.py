from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


# ======================================================================
# CONSTANTS
# ======================================================================

E1_ROOT = Path.home() / "hatpf_rebuild_2016"
SOURCE_ROOT = E1_ROOT / "extracted"

NPZ_PATH = (
    E1_ROOT
    / "rebuild_outputs"
    / "sequences_official_2016.npz"
)

SPLIT_ROOT = Path("e5_splits")
CACHE_ROOT = Path("e5_preprocessing_cache")
OUT_ROOT = Path("e5_preprocessing")

CACHE_ROOT.mkdir(exist_ok=True)
OUT_ROOT.mkdir(exist_ok=True)

EXPECTED_SOURCE_ROWS = 24_471_617
EXPECTED_DRIVES = 81_173
EXPECTED_FILES = 366

SPLIT_SEEDS = list(range(100, 110))

FEATURE_COLS = [
    "smart_1_raw",
    "smart_9_raw",
    "smart_10_raw",
    "smart_199_raw",
    "smart_3_raw",
    "smart_4_raw",
    "smart_5_raw",
    "smart_12_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_7_raw",
    "smart_242_raw",
    "smart_241_raw",
    "smart_240_raw",
    "smart_188_raw",
    "smart_194_raw",
    "smart_192_raw",
    "smart_193_raw",
    "smart_191_raw",
    "smart_190_raw",
    "smart_187_raw",
    "smart_184_raw",
    "smart_189_raw",
]

EXPECTED_MANIFEST_HASHES = {
    100: "1e1b1c6a042b2a3741748af9ab62d668b7430b100b966be2d1d2cd07c9382e55",
    101: "0bc0c1ee8ae58adb33638183516c0956fda9f56c74e69be911ce18dccaf0582d",
    102: "95e0678d895473f119e9e364fb6d4b71d0604554f467093835491d31ec2387a1",
    103: "e70bb24a3db2d1e7923dddf5728a54edad82cf1c3f25590b3c18bfc16ddc77f5",
    104: "9385b88b0fab4223365b5e1056c41cf819f0b76a10b0edba76198ef42ec00972",
    105: "094455469bc4e424102016495fd080f68c4093934ffa1c194abe862738380603",
    106: "ba021ffd75defa2558fc51f214e9953271c0ea636fef68e7f8677dc6a0ae2b3b",
    107: "f24f5f5dbd7e0a7338014c836804b1f2575e39255afb045c767a5f9c4b661b58",
    108: "9d621f9ab8548b65fdcfb82e06670ecaa0424ecd396344255a80fbf9bc539d9c",
    109: "17101a3c081479e58bd442cf65e4b6a261252c35b6f34a7972b68a31a26343b7",
}


# ======================================================================
# HELPERS
# ======================================================================

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def valid_daily_csv(path):
    if path.suffix.lower() != ".csv":
        return False
    if "__MACOSX" in path.parts:
        return False
    if path.name.startswith("._"):
        return False
    if not path.name.startswith("2016-"):
        return False
    return True


# ======================================================================
# HEADER
# ======================================================================

print("=" * 78)
print("E5 GATE 3A — TRAINING-ONLY RAW-FEATURE MEDIANS")
print("=" * 78)

print("\nProtocol:")
print("  median source        = official raw daily rows")
print("  fitting unit         = rows belonging to training drives only")
print("  split seeds          = 100-109")
print("  validation rows used = NO")
print("  test rows used       = NO")
print("  sequence y used      = NO")
print("  model training       = NO")


# ======================================================================
# VERIFY FROZEN MANIFESTS
# ======================================================================

print("\n" + "=" * 78)
print("FROZEN SPLIT INTEGRITY")
print("=" * 78)

for seed in SPLIT_SEEDS:
    path = SPLIT_ROOT / f"drive_split_seed_{seed}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    actual = sha256(path)
    expected = EXPECTED_MANIFEST_HASHES[seed]

    if actual != expected:
        raise RuntimeError(
            f"Seed {seed}: frozen manifest hash changed.\n"
            f"Expected: {expected}\n"
            f"Actual:   {actual}"
        )

    print(f"seed {seed}: PASS  {actual}")


# ======================================================================
# LOAD NPZ DRIVE UNIVERSE
# ======================================================================

npz = np.load(
    NPZ_PATH,
    allow_pickle=True,
)

unique_serials = np.asarray(
    npz["unique_serials"]
).astype(str)

if len(unique_serials) != EXPECTED_DRIVES:
    raise RuntimeError(
        f"Expected {EXPECTED_DRIVES} unique_serials; "
        f"found {len(unique_serials)}"
    )

serial_to_drive_id = {
    serial: idx
    for idx, serial in enumerate(unique_serials)
}


# ======================================================================
# DISCOVER OFFICIAL SOURCE FILES
# ======================================================================

csv_files = sorted(
    p for p in SOURCE_ROOT.rglob("*.csv")
    if valid_daily_csv(p)
)

print("\n" + "=" * 78)
print("OFFICIAL SOURCE DISCOVERY")
print("=" * 78)

print("Valid daily CSV files =", len(csv_files))

if len(csv_files) != EXPECTED_FILES:
    raise RuntimeError(
        f"Expected {EXPECTED_FILES} daily CSVs; "
        f"found {len(csv_files)}"
    )

quarter_counts = {}

for p in csv_files:
    rel = p.relative_to(SOURCE_ROOT)

    if len(rel.parts) < 2:
        raise RuntimeError(
            f"Unexpected source path: {p}"
        )

    quarter = rel.parts[0]
    quarter_counts[quarter] = (
        quarter_counts.get(quarter, 0) + 1
    )

expected_quarters = {
    "Q1": 91,
    "Q2": 91,
    "Q3": 92,
    "Q4": 92,
}

print("Quarter counts =", quarter_counts)

if quarter_counts != expected_quarters:
    raise RuntimeError(
        f"Quarter counts differ from E1: {quarter_counts}"
    )


# ======================================================================
# CACHE PATHS
# ======================================================================

FEATURE_CACHE = CACHE_ROOT / "raw_features_float32.npy"
DRIVE_CACHE = CACHE_ROOT / "raw_drive_id_int32.npy"
CACHE_META = CACHE_ROOT / "raw_cache_metadata.txt"


# ======================================================================
# BUILD RAW CACHE IF NEEDED
# ======================================================================

cache_exists = (
    FEATURE_CACHE.exists()
    and DRIVE_CACHE.exists()
)

if not cache_exists:

    print("\n" + "=" * 78)
    print("BUILDING OFFICIAL RAW-FEATURE CACHE")
    print("=" * 78)

    Xraw = np.lib.format.open_memmap(
        FEATURE_CACHE,
        mode="w+",
        dtype=np.float32,
        shape=(
            EXPECTED_SOURCE_ROWS,
            len(FEATURE_COLS),
        ),
    )

    raw_drive_id = np.lib.format.open_memmap(
        DRIVE_CACHE,
        mode="w+",
        dtype=np.int32,
        shape=(EXPECTED_SOURCE_ROWS,),
    )

    offset = 0

    usecols = ["serial_number"] + FEATURE_COLS

    for i, path in enumerate(csv_files, start=1):

        df = pd.read_csv(
            path,
            usecols=usecols,
            low_memory=False,
        )

        n = len(df)

        if offset + n > EXPECTED_SOURCE_ROWS:
            raise RuntimeError(
                "Source row count exceeded expected E1 total."
            )

        serials = (
            df["serial_number"]
            .astype(str)
            .to_numpy()
        )

        mapped = np.fromiter(
            (
                serial_to_drive_id.get(s, -1)
                for s in serials
            ),
            dtype=np.int32,
            count=n,
        )

        if np.any(mapped < 0):
            bad = serials[mapped < 0][:10]
            raise RuntimeError(
                f"Source serial absent from NPZ universe: {bad}"
            )

        values = (
            df[FEATURE_COLS]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float32)
        )

        Xraw[offset:offset+n, :] = values
        raw_drive_id[offset:offset+n] = mapped

        offset += n

        if i % 25 == 0 or i == len(csv_files):
            print(
                f"  {i:3d}/{len(csv_files)} files | "
                f"rows cached={offset:,}"
            )

        del df, values, mapped

    Xraw.flush()
    raw_drive_id.flush()

    if offset != EXPECTED_SOURCE_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_SOURCE_ROWS:,} rows; "
            f"cached {offset:,}"
        )

    del Xraw
    del raw_drive_id

    CACHE_META.write_text(
        "\n".join([
            "E5 raw preprocessing cache",
            f"source_rows={EXPECTED_SOURCE_ROWS}",
            f"drives={EXPECTED_DRIVES}",
            f"features={len(FEATURE_COLS)}",
            "feature_dtype=float32",
            "drive_id_dtype=int32",
            "source=official Backblaze 2016 daily CSVs",
            "transformation=none except numeric coercion and float32 storage",
            "validation_or_test_selection=none",
            "",
        ]),
        encoding="utf-8",
    )

else:
    print("\nRaw cache already exists; validating shapes.")


# ======================================================================
# OPEN / VALIDATE CACHE
# ======================================================================

Xraw = np.load(
    FEATURE_CACHE,
    mmap_mode="r",
)

raw_drive_id = np.load(
    DRIVE_CACHE,
    mmap_mode="r",
)

print("\n" + "=" * 78)
print("RAW CACHE AUDIT")
print("=" * 78)

print("feature cache shape =", Xraw.shape)
print("feature cache dtype =", Xraw.dtype)
print("drive cache shape   =", raw_drive_id.shape)
print("drive cache dtype   =", raw_drive_id.dtype)
print("drive id min        =", int(raw_drive_id.min()))
print("drive id max        =", int(raw_drive_id.max()))

if Xraw.shape != (
    EXPECTED_SOURCE_ROWS,
    len(FEATURE_COLS),
):
    raise RuntimeError(
        f"Unexpected feature-cache shape: {Xraw.shape}"
    )

if raw_drive_id.shape != (
    EXPECTED_SOURCE_ROWS,
):
    raise RuntimeError(
        f"Unexpected drive-cache shape: {raw_drive_id.shape}"
    )

if int(raw_drive_id.min()) != 0:
    raise RuntimeError(
        "Raw drive IDs do not start at 0."
    )

if int(raw_drive_id.max()) != EXPECTED_DRIVES - 1:
    raise RuntimeError(
        "Raw drive-ID maximum inconsistent with universe."
    )


# ======================================================================
# FIT TRAINING-ONLY MEDIANS FOR EACH SPLIT
# ======================================================================

print("\n" + "=" * 78)
print("FITTING TRAINING-ONLY MEDIANS")
print("=" * 78)

all_rows = []

for seed in SPLIT_SEEDS:

    print(f"\n--- split seed {seed} ---")

    manifest_path = (
        SPLIT_ROOT
        / f"drive_split_seed_{seed}.csv"
    )

    manifest = pd.read_csv(
        manifest_path,
        dtype={
            "serial_number": str,
            "failed": int,
            "partition": str,
        },
    )

    manifest["drive_id"] = (
        manifest["serial_number"]
        .map(serial_to_drive_id)
    )

    if manifest["drive_id"].isna().any():
        raise RuntimeError(
            f"Seed {seed}: unmapped manifest serial."
        )

    train_drive_mask = np.zeros(
        EXPECTED_DRIVES,
        dtype=bool,
    )

    train_ids = (
        manifest.loc[
            manifest["partition"] == "train",
            "drive_id",
        ]
        .astype(np.int64)
        .to_numpy()
    )

    if len(train_ids) != 56_821:
        raise RuntimeError(
            f"Seed {seed}: expected 56,821 train drives; "
            f"found {len(train_ids)}"
        )

    train_drive_mask[train_ids] = True

    row_mask = train_drive_mask[raw_drive_id]

    train_raw_rows = int(row_mask.sum())

    print(
        f"training drives    = {len(train_ids):,}"
    )
    print(
        f"training raw rows  = {train_raw_rows:,}"
    )

    seed_rows = []

    for j, feature in enumerate(FEATURE_COLS):

        vals = np.asarray(
            Xraw[row_mask, j],
            dtype=np.float32,
        )

        valid = np.isfinite(vals)

        nonnull = int(valid.sum())
        nulls = int(len(vals) - nonnull)

        if nonnull == 0:
            raise RuntimeError(
                f"Seed {seed}, feature {feature}: "
                "no finite training values."
            )

        median = float(
            np.nanmedian(vals)
        )

        if not np.isfinite(median):
            raise RuntimeError(
                f"Seed {seed}, feature {feature}: "
                f"invalid median {median}"
            )

        row = {
            "split_seed": seed,
            "feature": feature,
            "train_drives": len(train_ids),
            "train_raw_rows": train_raw_rows,
            "nonnull_count": nonnull,
            "null_count": nulls,
            "null_pct": (
                100.0 * nulls / len(vals)
            ),
            "median": median,
        }

        seed_rows.append(row)
        all_rows.append(row)

        print(
            f"{feature:18s} "
            f"median={median:.10g} "
            f"nonnull={nonnull:,} "
            f"null={nulls:,} "
            f"({row['null_pct']:.4f}%)"
        )

        del vals, valid

    seed_df = pd.DataFrame(seed_rows)

    seed_path = (
        OUT_ROOT
        / f"train_medians_seed_{seed}.csv"
    )

    seed_df.to_csv(
        seed_path,
        index=False,
        float_format="%.12g",
    )

    print(
        "median file SHA256 =",
        sha256(seed_path),
    )


# ======================================================================
# CONSOLIDATED OUTPUT
# ======================================================================

all_df = pd.DataFrame(all_rows)

if len(all_df) != 10 * len(FEATURE_COLS):
    raise RuntimeError(
        f"Expected {10 * len(FEATURE_COLS)} "
        f"median rows; found {len(all_df)}"
    )

if all_df["median"].isna().any():
    raise RuntimeError(
        "At least one fitted median is NaN."
    )

OUT_FILE = (
    OUT_ROOT
    / "E5_training_raw_medians.csv"
)

all_df.to_csv(
    OUT_FILE,
    index=False,
    float_format="%.12g",
)


# ======================================================================
# CROSS-SPLIT DIAGNOSTIC
# ======================================================================

diag = (
    all_df
    .groupby("feature")["median"]
    .agg(["min", "max", "mean", "std"])
    .reset_index()
)

DIAG_FILE = (
    OUT_ROOT
    / "E5_training_median_variation.csv"
)

diag.to_csv(
    DIAG_FILE,
    index=False,
    float_format="%.12g",
)


# ======================================================================
# HASH MANIFEST
# ======================================================================

hash_rows = []

for path in sorted(
    OUT_ROOT.glob("train_medians_seed_*.csv")
):
    hash_rows.append({
        "file": path.name,
        "sha256": sha256(path),
    })

hash_rows.extend([
    {
        "file": OUT_FILE.name,
        "sha256": sha256(OUT_FILE),
    },
    {
        "file": DIAG_FILE.name,
        "sha256": sha256(DIAG_FILE),
    },
])

HASH_FILE = (
    OUT_ROOT
    / "E5_median_sha256.csv"
)

pd.DataFrame(hash_rows).to_csv(
    HASH_FILE,
    index=False,
)


# ======================================================================
# FINAL REPORT
# ======================================================================

print("\n" + "=" * 78)
print("CROSS-SPLIT MEDIAN DIAGNOSTIC")
print("=" * 78)

print(
    diag.to_string(
        index=False,
        float_format=lambda x: f"{x:.10g}",
    )
)

print("\n" + "=" * 78)
print("OUTPUT HASHES")
print("=" * 78)

print(
    sha256(OUT_FILE),
    OUT_FILE,
)

print(
    sha256(DIAG_FILE),
    DIAG_FILE,
)

print(
    sha256(HASH_FILE),
    HASH_FILE,
)

print(
    sha256(Path(__file__)),
    Path(__file__).resolve(),
)

print("\nCache:")
print(" ", FEATURE_CACHE)
print(" ", DRIVE_CACHE)

print("\n" + "=" * 78)
print("E5 GATE 3A COMPUTATION: PASS")
print("=" * 78)

print("Frozen split manifests modified: NO")
print("Median source: TRAINING RAW ROWS ONLY")
print("Validation rows used for median fitting: NO")
print("Test rows used for median fitting: NO")
print("Sequence labels used for preprocessing: NO")
print("Scaler fitted: NO")
print("Model training performed: NO")
print("Test predictions/metrics accessed: NO")
