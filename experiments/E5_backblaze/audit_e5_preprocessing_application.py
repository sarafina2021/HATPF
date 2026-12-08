from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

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
SCALER_ROOT = ROOT / "e5_preprocessing" / "scalers"
OUT = SCALER_ROOT / "E5_preprocessing_application_audit.csv"

SEEDS = range(100, 110)
N_FEATURES = 23

EXPECTED_COUNTS = {
    100: (16_268_203, 3_481_455, 3_499_839),
    101: (16_281_025, 3_472_392, 3_496_080),
    102: (16_306_076, 3_460_230, 3_483_191),
    103: (16_280_930, 3_497_760, 3_470_807),
    104: (16_290_931, 3_473_341, 3_485_225),
    105: (16_257_560, 3_492_611, 3_499_326),
    106: (16_281_527, 3_490_162, 3_477_808),
    107: (16_271_460, 3_495_230, 3_482_807),
    108: (16_272_638, 3_498_115, 3_478_744),
    109: (16_281_519, 3_499_047, 3_468_931),
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

print("=" * 78)
print("E5 GATE 3C — PREPROCESSING APPLICATION AUDIT")
print("=" * 78)

X = np.load(X_PATH, mmap_mode="r")
z = np.load(NPZ_PATH, allow_pickle=True)

drive_id = np.asarray(z["drive_id"], dtype=np.int32)
serials = np.asarray(z["unique_serials"]).astype(str)
feature_names = np.asarray(z["feature_names"]).astype(str)

serial_to_id = {s: i for i, s in enumerate(serials)}

rows = []

for seed in SEEDS:

    print(f"\n--- seed {seed} ---")

    manifest = pd.read_csv(
        SPLIT_ROOT / f"drive_split_seed_{seed}.csv",
        dtype={"serial_number": str, "partition": str},
    )

    manifest["drive_id"] = manifest["serial_number"].map(serial_to_id)

    if manifest["drive_id"].isna().any():
        raise RuntimeError(f"seed {seed}: unmapped serial")

    part_by_drive = np.empty(len(serials), dtype=np.int8)
    part_by_drive.fill(-1)

    code = {"train": 0, "val": 1, "test": 2}

    for part, c in code.items():
        ids = manifest.loc[
            manifest["partition"] == part, "drive_id"
        ].astype(int).to_numpy()
        part_by_drive[ids] = c

    if np.any(part_by_drive < 0):
        raise RuntimeError(f"seed {seed}: unassigned drive")

    seq_part = part_by_drive[drive_id]

    counts = (
        int(np.sum(seq_part == 0)),
        int(np.sum(seq_part == 1)),
        int(np.sum(seq_part == 2)),
    )

    print("sequence counts =", counts)

    if counts != EXPECTED_COUNTS[seed]:
        raise RuntimeError(
            f"seed {seed}: partition sequence counts mismatch"
        )

    scaler_path = SCALER_ROOT / f"scaler_seed_{seed}.npz"
    s = np.load(scaler_path)

    if list(s["feature_names"].astype(str)) != list(feature_names):
        raise RuntimeError(f"seed {seed}: feature order mismatch")

    median = np.asarray(s["median"], dtype=np.float64)
    mean = np.asarray(s["mean"], dtype=np.float64)
    scale = np.asarray(s["scale"], dtype=np.float64)

    if median.shape != (N_FEATURES,):
        raise RuntimeError(f"seed {seed}: median shape mismatch")
    if mean.shape != (N_FEATURES,):
        raise RuntimeError(f"seed {seed}: mean shape mismatch")
    if scale.shape != (N_FEATURES,):
        raise RuntimeError(f"seed {seed}: scale shape mismatch")
    if not np.all(np.isfinite(median)):
        raise RuntimeError(f"seed {seed}: invalid median")
    if not np.all(np.isfinite(mean)):
        raise RuntimeError(f"seed {seed}: invalid mean")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise RuntimeError(f"seed {seed}: invalid scale")

    #
    # Deterministic audit sample:
    # first up to 2048 sequence indices from each partition.
    #
    audit_indices = []

    for c in (0, 1, 2):
        idx = np.flatnonzero(seq_part == c)[:2048]
        audit_indices.append(idx)

    audit_indices = np.concatenate(audit_indices)

    raw = np.asarray(
        X[audit_indices],
        dtype=np.float64,
    )

    nan_before = int(np.isnan(raw).sum())

    #
    # Exact intended production transformation:
    # NaN -> split-local median -> StandardScaler transform.
    #
    imputed = np.where(
        np.isnan(raw),
        median.reshape(1, 1, -1),
        raw,
    )

    nan_after_imputation = int(np.isnan(imputed).sum())

    transformed = (
        imputed - mean.reshape(1, 1, -1)
    ) / scale.reshape(1, 1, -1)

    finite_after_transform = bool(
        np.all(np.isfinite(transformed))
    )

    if nan_after_imputation != 0:
        raise RuntimeError(
            f"seed {seed}: NaN remains after imputation"
        )

    if not finite_after_transform:
        raise RuntimeError(
            f"seed {seed}: non-finite transformed value"
        )

    #
    # Reverse transform should reconstruct the imputed input.
    #
    reconstructed = (
        transformed * scale.reshape(1, 1, -1)
        + mean.reshape(1, 1, -1)
    )

    max_abs_reconstruction_error = float(
        np.max(np.abs(reconstructed - imputed))
    )

    #
    # Scaler file must itself record correct training accounting.
    #
    stored_train_seq = int(
        np.asarray(s["training_sequences"]).reshape(-1)[0]
    )

    stored_train_drives = int(
        np.asarray(s["training_drives"]).reshape(-1)[0]
    )

    if stored_train_seq != counts[0]:
        raise RuntimeError(
            f"seed {seed}: scaler training sequence metadata mismatch"
        )

    if stored_train_drives != 56_821:
        raise RuntimeError(
            f"seed {seed}: scaler training drive metadata mismatch"
        )

    print("audit sequences =", len(audit_indices))
    print("NaNs before =", nan_before)
    print("NaNs after imputation =", nan_after_imputation)
    print("finite after transform =", finite_after_transform)
    print(
        "max reconstruction error =",
        f"{max_abs_reconstruction_error:.12g}",
    )
    print("scaler SHA256 =", sha256(scaler_path))

    rows.append({
        "split_seed": seed,
        "train_sequences": counts[0],
        "val_sequences": counts[1],
        "test_sequences": counts[2],
        "audit_sequences": len(audit_indices),
        "nan_before": nan_before,
        "nan_after_imputation": nan_after_imputation,
        "finite_after_transform": finite_after_transform,
        "max_abs_reconstruction_error":
            max_abs_reconstruction_error,
        "training_drives_in_scaler": stored_train_drives,
        "training_sequences_in_scaler": stored_train_seq,
        "scaler_sha256": sha256(scaler_path),
    })

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False, float_format="%.17g")

if len(df) != 10:
    raise RuntimeError("expected 10 audited scalers")

if not df["finite_after_transform"].all():
    raise RuntimeError("non-finite transformed values found")

if (df["nan_after_imputation"] != 0).any():
    raise RuntimeError("NaNs remain after imputation")

print("\n" + "=" * 78)
print("AUDIT SUMMARY")
print("=" * 78)

print(df.to_string(index=False))

print("\nOutput SHA256:")
print(sha256(OUT), OUT)

print("Script SHA256:")
print(sha256(Path(__file__)), Path(__file__).resolve())

print("\n" + "=" * 78)
print("E5 GATE 3C: PASS")
print("=" * 78)

print("Scaler files modified: NO")
print("Split manifests modified: NO")
print("Training performed: NO")
print("Test metrics computed: NO")
print("Test labels used: NO")
