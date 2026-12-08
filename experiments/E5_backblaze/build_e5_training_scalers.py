from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# ======================================================================
# PATHS / CONSTANTS
# ======================================================================

ROOT = Path.cwd()

NPZ_PATH = (
    Path.home()
    / "hatpf_rebuild_2016"
    / "rebuild_outputs"
    / "sequences_official_2016.npz"
)

X_PATH = (
    Path.home()
    / "FLCODES"
    / "anchor-1"
    / "E3_tuning_parity"
    / "e3_memmap"
    / "X.npy"
)

SPLIT_ROOT = ROOT / "e5_splits"
PREP_ROOT = ROOT / "e5_preprocessing"

OUT_ROOT = PREP_ROOT / "scalers"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SPLIT_SEEDS = list(range(100, 110))

EXPECTED_X_SHA256 = (
    "158106e1c77479b3251586bd0327c0bba735f4f6661336902482c0bb7956d705"
)

EXPECTED_X_SHAPE = (
    23_249_497,
    14,
    23,
)

EXPECTED_NAN_COUNT = 1_220_153_426

EXPECTED_DRIVES = 81_173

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

SEQUENCE_COUNTS = {
    100: 16_268_203,
    101: 16_281_025,
    102: 16_306_076,
    103: 16_280_930,
    104: 16_290_931,
    105: 16_257_560,
    106: 16_281_527,
    107: 16_271_460,
    108: 16_272_638,
    109: 16_281_519,
}

BATCH_SEQUENCES = 100_000


# ======================================================================
# HELPERS
# ======================================================================

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def combine_stats(n_a, mean_a, M2_a, n_b, mean_b, M2_b):
    """
    Parallel/Welford combination for population variance.
    """
    if n_a == 0:
        return n_b, mean_b.copy(), M2_b.copy()

    if n_b == 0:
        return n_a, mean_a, M2_a

    delta = mean_b - mean_a
    n = n_a + n_b

    mean = mean_a + delta * (n_b / n)

    M2 = (
        M2_a
        + M2_b
        + (delta ** 2) * (n_a * n_b / n)
    )

    return n, mean, M2


# ======================================================================
# HEADER
# ======================================================================

print("=" * 78)
print("E5 GATE 3B — TRAINING-ONLY SEQUENCE-WEIGHTED SCALERS")
print("=" * 78)

print("\nProtocol:")
print("  scaler source        = training sequences only")
print("  imputation           = split-local Gate 3A medians")
print("  weighting            = flattened overlapping sequence timesteps")
print("  validation used      = NO")
print("  test used            = NO")
print("  labels used          = NO")
print("  model training       = NO")


# ======================================================================
# VERIFY X MEMMAP
# ======================================================================

print("\n" + "=" * 78)
print("SEQUENCE MEMMAP INTEGRITY")
print("=" * 78)

actual_x_hash = sha256(X_PATH)

print("SHA256 =", actual_x_hash)

if actual_x_hash != EXPECTED_X_SHA256:
    raise RuntimeError(
        "Sequence memmap hash mismatch."
    )

X = np.load(
    X_PATH,
    mmap_mode="r",
)

print("shape  =", X.shape)
print("dtype  =", X.dtype)

if X.shape != EXPECTED_X_SHAPE:
    raise RuntimeError(
        f"Unexpected X shape: {X.shape}"
    )

if X.dtype != np.float32:
    raise RuntimeError(
        f"Unexpected X dtype: {X.dtype}"
    )


# ======================================================================
# LOAD DRIVE IDs / SERIAL UNIVERSE
# ======================================================================

npz = np.load(
    NPZ_PATH,
    allow_pickle=True,
)

drive_id = np.asarray(
    npz["drive_id"]
).astype(np.int32)

unique_serials = np.asarray(
    npz["unique_serials"]
).astype(str)

feature_names = np.asarray(
    npz["feature_names"]
).astype(str)

if len(unique_serials) != EXPECTED_DRIVES:
    raise RuntimeError(
        f"Expected {EXPECTED_DRIVES} drives; "
        f"found {len(unique_serials)}"
    )

if drive_id.shape != (
    EXPECTED_X_SHAPE[0],
):
    raise RuntimeError(
        "drive_id length does not match X."
    )

if list(feature_names) != FEATURE_COLS:
    raise RuntimeError(
        "NPZ feature order differs from frozen E5 feature order.\n"
        f"NPZ: {list(feature_names)}\n"
        f"E5:  {FEATURE_COLS}"
    )

serial_to_drive_id = {
    serial: i
    for i, serial in enumerate(unique_serials)
}


# ======================================================================
# FIT EACH SPLIT SCALER
# ======================================================================

summary_rows = []

for seed in SPLIT_SEEDS:

    print("\n" + "=" * 78)
    print(f"SPLIT SEED {seed}")
    print("=" * 78)

    manifest_path = (
        SPLIT_ROOT
        / f"drive_split_seed_{seed}.csv"
    )

    actual_manifest_hash = sha256(
        manifest_path
    )

    if actual_manifest_hash != EXPECTED_MANIFEST_HASHES[seed]:
        raise RuntimeError(
            f"Seed {seed}: split manifest hash mismatch."
        )

    manifest = pd.read_csv(
        manifest_path,
        dtype={
            "serial_number": str,
            "partition": str,
        },
    )

    manifest["drive_id"] = (
        manifest["serial_number"]
        .map(serial_to_drive_id)
    )

    if manifest["drive_id"].isna().any():
        raise RuntimeError(
            f"Seed {seed}: unmapped serial in manifest."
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

    train_drive_mask = np.zeros(
        EXPECTED_DRIVES,
        dtype=bool,
    )

    train_drive_mask[train_ids] = True

    train_sequence_mask = (
        train_drive_mask[drive_id]
    )

    n_train_sequences = int(
        train_sequence_mask.sum()
    )

    expected_seq = SEQUENCE_COUNTS[seed]

    print(
        "training sequences =",
        f"{n_train_sequences:,}",
    )

    if n_train_sequences != expected_seq:
        raise RuntimeError(
            f"Seed {seed}: expected "
            f"{expected_seq:,} training sequences; "
            f"found {n_train_sequences:,}"
        )

    # --------------------------------------------------------------
    # Load split-local medians
    # --------------------------------------------------------------

    median_path = (
        PREP_ROOT
        / f"train_medians_seed_{seed}.csv"
    )

    med_df = pd.read_csv(
        median_path
    )

    if list(med_df["feature"]) != FEATURE_COLS:
        raise RuntimeError(
            f"Seed {seed}: median feature order mismatch."
        )

    medians = (
        med_df["median"]
        .to_numpy(dtype=np.float64)
    )

    if not np.all(np.isfinite(medians)):
        raise RuntimeError(
            f"Seed {seed}: non-finite median."
        )

    # --------------------------------------------------------------
    # Streaming statistics
    # --------------------------------------------------------------

    n_total = 0

    mean_total = np.zeros(
        len(FEATURE_COLS),
        dtype=np.float64,
    )

    M2_total = np.zeros(
        len(FEATURE_COLS),
        dtype=np.float64,
    )

    nan_before = 0
    nan_after = 0

    selected_seen = 0

    for start in range(
        0,
        EXPECTED_X_SHAPE[0],
        BATCH_SEQUENCES,
    ):

        end = min(
            start + BATCH_SEQUENCES,
            EXPECTED_X_SHAPE[0],
        )

        mask = train_sequence_mask[
            start:end
        ]

        if not np.any(mask):
            continue

        batch = np.asarray(
            X[start:end][mask],
            dtype=np.float64,
        )

        selected_seen += len(batch)

        # shape:
        # selected sequences × 14 × 23
        flat = batch.reshape(
            -1,
            len(FEATURE_COLS),
        )

        nan_mask = np.isnan(flat)

        nan_before += int(
            nan_mask.sum()
        )

        if np.any(nan_mask):
            rows, cols = np.where(nan_mask)
            flat[rows, cols] = medians[cols]

        nan_after += int(
            np.isnan(flat).sum()
        )

        if np.isnan(flat).any():
            raise RuntimeError(
                f"Seed {seed}: NaNs remain after imputation."
            )

        if not np.all(np.isfinite(flat)):
            raise RuntimeError(
                f"Seed {seed}: non-finite value after imputation."
            )

        n_b = int(flat.shape[0])

        mean_b = flat.mean(
            axis=0,
            dtype=np.float64,
        )

        diff = flat - mean_b

        M2_b = np.sum(
            diff * diff,
            axis=0,
            dtype=np.float64,
        )

        n_total, mean_total, M2_total = combine_stats(
            n_total,
            mean_total,
            M2_total,
            n_b,
            mean_b,
            M2_b,
        )

        if selected_seen % 1_000_000 < len(batch):
            print(
                f"  processed "
                f"{selected_seen:,}/"
                f"{n_train_sequences:,} training sequences"
            )

        del batch
        del flat
        del nan_mask

    # --------------------------------------------------------------
    # Final checks
    # --------------------------------------------------------------

    if selected_seen != n_train_sequences:
        raise RuntimeError(
            f"Seed {seed}: selected sequence mismatch."
        )

    expected_flat = (
        n_train_sequences
        * EXPECTED_X_SHAPE[1]
    )

    if n_total != expected_flat:
        raise RuntimeError(
            f"Seed {seed}: expected "
            f"{expected_flat:,} flattened observations; "
            f"found {n_total:,}"
        )

    variance = (
        M2_total / n_total
    )

    if np.any(variance < 0):
        raise RuntimeError(
            f"Seed {seed}: negative variance."
        )

    scale = np.sqrt(
        variance
    )

    # sklearn StandardScaler semantics:
    # zero-variance features receive scale 1.
    zero_var = scale == 0

    if np.any(zero_var):
        scale[zero_var] = 1.0

    if not np.all(np.isfinite(mean_total)):
        raise RuntimeError(
            f"Seed {seed}: invalid means."
        )

    if not np.all(np.isfinite(scale)):
        raise RuntimeError(
            f"Seed {seed}: invalid scales."
        )

    if np.any(scale <= 0):
        raise RuntimeError(
            f"Seed {seed}: non-positive scale."
        )

    print(
        "flattened observations =",
        f"{n_total:,}",
    )

    print(
        "NaNs before imputation =",
        f"{nan_before:,}",
    )

    print(
        "NaNs after imputation  =",
        f"{nan_after:,}",
    )

    print(
        "zero-variance features =",
        int(zero_var.sum()),
    )

    # --------------------------------------------------------------
    # Save scaler
    # --------------------------------------------------------------

    npz_path = (
        OUT_ROOT
        / f"scaler_seed_{seed}.npz"
    )

    np.savez(
        npz_path,
        feature_names=np.asarray(
            FEATURE_COLS
        ),
        median=medians.astype(np.float64),
        mean=mean_total.astype(np.float64),
        var=variance.astype(np.float64),
        scale=scale.astype(np.float64),
        n_samples_seen=np.asarray(
            [n_total],
            dtype=np.int64,
        ),
        training_sequences=np.asarray(
            [n_train_sequences],
            dtype=np.int64,
        ),
        training_drives=np.asarray(
            [len(train_ids)],
            dtype=np.int64,
        ),
        split_seed=np.asarray(
            [seed],
            dtype=np.int64,
        ),
    )

    csv_path = (
        OUT_ROOT
        / f"scaler_seed_{seed}.csv"
    )

    pd.DataFrame({
        "feature": FEATURE_COLS,
        "median": medians,
        "mean": mean_total,
        "variance": variance,
        "scale": scale,
        "zero_variance": zero_var.astype(int),
    }).to_csv(
        csv_path,
        index=False,
        float_format="%.17g",
    )

    scaler_hash = sha256(npz_path)

    print(
        "scaler NPZ SHA256 =",
        scaler_hash,
    )

    summary_rows.append({
        "split_seed": seed,
        "training_drives": len(train_ids),
        "training_sequences": n_train_sequences,
        "flattened_observations": n_total,
        "nan_before_imputation": nan_before,
        "nan_after_imputation": nan_after,
        "zero_variance_features": int(zero_var.sum()),
        "manifest_sha256": actual_manifest_hash,
        "median_csv_sha256": sha256(median_path),
        "scaler_npz_sha256": scaler_hash,
        "scaler_csv_sha256": sha256(csv_path),
    })


# ======================================================================
# SUMMARY
# ======================================================================

summary = pd.DataFrame(
    summary_rows
)

SUMMARY_PATH = (
    OUT_ROOT
    / "E5_scaler_summary.csv"
)

summary.to_csv(
    SUMMARY_PATH,
    index=False,
)

print("\n" + "=" * 78)
print("SCALER SUMMARY")
print("=" * 78)

print(
    summary.to_string(
        index=False
    )
)


# ======================================================================
# CROSS-SPLIT PARAMETER DIAGNOSTIC
# ======================================================================

diag_rows = []

all_scalers = {}

for seed in SPLIT_SEEDS:

    p = (
        OUT_ROOT
        / f"scaler_seed_{seed}.npz"
    )

    s = np.load(p)

    all_scalers[seed] = s

for j, feature in enumerate(FEATURE_COLS):

    means = np.asarray([
        float(all_scalers[s]["mean"][j])
        for s in SPLIT_SEEDS
    ])

    scales = np.asarray([
        float(all_scalers[s]["scale"][j])
        for s in SPLIT_SEEDS
    ])

    diag_rows.append({
        "feature": feature,
        "mean_min": means.min(),
        "mean_max": means.max(),
        "mean_avg": means.mean(),
        "mean_sd": means.std(ddof=1),
        "scale_min": scales.min(),
        "scale_max": scales.max(),
        "scale_avg": scales.mean(),
        "scale_sd": scales.std(ddof=1),
    })

DIAG_PATH = (
    OUT_ROOT
    / "E5_scaler_variation.csv"
)

pd.DataFrame(
    diag_rows
).to_csv(
    DIAG_PATH,
    index=False,
    float_format="%.17g",
)


# ======================================================================
# HASH MANIFEST
# ======================================================================

hash_rows = []

for p in sorted(
    OUT_ROOT.glob("scaler_seed_*.*")
):
    hash_rows.append({
        "file": p.name,
        "sha256": sha256(p),
    })

hash_rows.extend([
    {
        "file": SUMMARY_PATH.name,
        "sha256": sha256(SUMMARY_PATH),
    },
    {
        "file": DIAG_PATH.name,
        "sha256": sha256(DIAG_PATH),
    },
])

HASH_PATH = (
    OUT_ROOT
    / "E5_scaler_sha256.csv"
)

pd.DataFrame(
    hash_rows
).to_csv(
    HASH_PATH,
    index=False,
)


# ======================================================================
# PROTOCOL RECORD
# ======================================================================

protocol = {
    "gate": "E5 Gate 3B",
    "definition": (
        "Training-only sequence-weighted StandardScaler statistics"
    ),
    "split_seeds": SPLIT_SEEDS,
    "sequence_memmap_sha256": EXPECTED_X_SHA256,
    "sequence_shape": list(EXPECTED_X_SHAPE),
    "sequence_dtype": "float32",
    "known_raw_nan_count": EXPECTED_NAN_COUNT,
    "imputation": (
        "split-local training raw-row medians from Gate 3A"
    ),
    "scaler_weighting": (
        "every timestep of every overlapping training sequence "
        "contributes one observation"
    ),
    "variance_definition": (
        "population variance, ddof=0, matching sklearn StandardScaler"
    ),
    "validation_used_for_fit": False,
    "test_used_for_fit": False,
    "labels_used_for_fit": False,
    "model_training_performed": False,
}

PROTOCOL_PATH = (
    OUT_ROOT
    / "E5_scaler_protocol.json"
)

PROTOCOL_PATH.write_text(
    json.dumps(
        protocol,
        indent=2,
    ),
    encoding="utf-8",
)


# ======================================================================
# FINAL
# ======================================================================

print("\n" + "=" * 78)
print("FINAL OUTPUT HASHES")
print("=" * 78)

for p in [
    SUMMARY_PATH,
    DIAG_PATH,
    HASH_PATH,
    PROTOCOL_PATH,
]:
    print(
        sha256(p),
        p,
    )

print(
    sha256(Path(__file__)),
    Path(__file__).resolve(),
)

print("\n" + "=" * 78)
print("E5 GATE 3B COMPUTATION: PASS")
print("=" * 78)

print("Frozen manifests modified: NO")
print("Gate 3A medians modified: NO")
print("Validation sequences used for scaler fitting: NO")
print("Test sequences used for scaler fitting: NO")
print("Sequence labels used for scaler fitting: NO")
print("Model training performed: NO")
print("Test predictions/metrics accessed: NO")
