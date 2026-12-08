from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd


ROOT = Path.cwd()

MANIFEST = ROOT / "e5_protocol" / "E5_100run_manifest.csv"
PROTOCOL = ROOT / "e5_protocol" / "E5_100run_protocol.json"

SPLIT_ROOT = ROOT / "e5_splits"
SCALER_ROOT = ROOT / "e5_preprocessing" / "scalers"

OUT_ROOT = ROOT / "e5_training"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

OUT = OUT_ROOT / "E5_training_plan_audit.csv"


EXPECTED_MANIFEST_SHA = (
    "596ecb4bfb0f839957eece208b657b0d20ab973f60bc49a962c9d2a771e3ad00"
)

EXPECTED_PROTOCOL_SHA = (
    "1b3e9a12ba09ad78484c5a871189000c0b96b41051a91b6243faafd60b398fc8"
)

EXPECTED_SPLITS = list(range(100, 110))
EXPECTED_MODEL_SEEDS = [42, 43, 44, 45, 46]

EXPECTED_CONFIGS = {
    "LSTM_03": {
        "architecture": "lstm",
        "learning_rate": 3e-4,
        "weight_decay": 1e-5,
        "dropout": 0.1,
        "batch_size": 256,
        "hidden_size": 128,
        "num_layers": 1,
    },

    "TR_12": {
        "architecture": "transformer",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "dropout": 0.2,
        "batch_size": 128,
        "d_model": 64,
        "num_layers": 2,
        "nhead": 2,
        "dim_feedforward": 128,
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


print("=" * 78)
print("E5 GATE 5A — PRODUCTION TRAINING-PLAN BINDING AUDIT")
print("=" * 78)

print("\nModel training performed: NO")
print("Test prediction performed: NO")


# ------------------------------------------------------------------
# Frozen top-level artifacts
# ------------------------------------------------------------------

if sha256(MANIFEST) != EXPECTED_MANIFEST_SHA:
    raise RuntimeError("100-run manifest hash mismatch")

if sha256(PROTOCOL) != EXPECTED_PROTOCOL_SHA:
    raise RuntimeError("protocol hash mismatch")

print("\nFrozen manifest: PASS")
print("Frozen protocol: PASS")


# ------------------------------------------------------------------
# Load
# ------------------------------------------------------------------

m = pd.read_csv(MANIFEST)

with open(PROTOCOL, "r", encoding="utf-8") as f:
    protocol = json.load(f)


# ------------------------------------------------------------------
# Structural assertions
# ------------------------------------------------------------------

if len(m) != 100:
    raise RuntimeError(f"Expected 100 rows, found {len(m)}")

if m["run_id"].nunique() != 100:
    raise RuntimeError("run_id is not unique")

if sorted(m["split_seed"].unique().tolist()) != EXPECTED_SPLITS:
    raise RuntimeError("split seed set mismatch")

if sorted(m["training_seed"].unique().tolist()) != EXPECTED_MODEL_SEEDS:
    raise RuntimeError("model seed set mismatch")

if m["architecture"].value_counts().to_dict() != {
    "lstm": 50,
    "transformer": 50,
}:
    raise RuntimeError("architecture count mismatch")

if m["config_id"].value_counts().to_dict() != {
    "LSTM_03": 50,
    "TR_12": 50,
}:
    raise RuntimeError("config count mismatch")


# ------------------------------------------------------------------
# Scaler summary
# ------------------------------------------------------------------

scaler_summary = pd.read_csv(
    SCALER_ROOT / "E5_scaler_summary.csv"
)

scaler_sha = dict(zip(
    scaler_summary["split_seed"].astype(int),
    scaler_summary["scaler_npz_sha256"].astype(str),
))


# ------------------------------------------------------------------
# Resolve each run exactly as production harness must
# ------------------------------------------------------------------

audit = []

for _, row in m.iterrows():

    run_id = str(row["run_id"])
    split_seed = int(row["split_seed"])
    model_seed = int(row["training_seed"])
    config_id = str(row["config_id"])
    architecture = str(row["architecture"])

    cfg = EXPECTED_CONFIGS[config_id]

    if architecture != cfg["architecture"]:
        raise RuntimeError(f"{run_id}: architecture/config mismatch")

    #
    # Exact paired-run ID convention
    #
    expected_id = (
        f"E5_S{split_seed}_T{model_seed}_{config_id}"
    )

    if run_id != expected_id:
        raise RuntimeError(
            f"run-id mismatch: {run_id} vs {expected_id}"
        )

    #
    # Split file must exist
    #
    split_path = (
        SPLIT_ROOT
        / f"drive_split_seed_{split_seed}.csv"
    )

    if not split_path.exists():
        raise RuntimeError(
            f"{run_id}: split manifest missing"
        )

    split_df = pd.read_csv(split_path)

    counts = (
        split_df["partition"]
        .value_counts()
        .to_dict()
    )

    if counts.get("train") != 56821:
        raise RuntimeError(
            f"{run_id}: train drive count mismatch"
        )

    if counts.get("val") != 12176:
        raise RuntimeError(
            f"{run_id}: validation drive count mismatch"
        )

    if counts.get("test") != 12176:
        raise RuntimeError(
            f"{run_id}: test drive count mismatch"
        )

    #
    # Exact split-local scaler
    #
    scaler_path = (
        SCALER_ROOT
        / f"scaler_seed_{split_seed}.npz"
    )

    if not scaler_path.exists():
        raise RuntimeError(
            f"{run_id}: scaler missing"
        )

    actual_scaler_sha = sha256(scaler_path)

    if actual_scaler_sha != scaler_sha[split_seed]:
        raise RuntimeError(
            f"{run_id}: scaler hash mismatch"
        )

    #
    # Config values
    #
    checks = {
        "learning_rate": cfg["learning_rate"],
        "weight_decay": cfg["weight_decay"],
        "dropout": cfg["dropout"],
        "batch_size": cfg["batch_size"],
        "num_layers": cfg["num_layers"],
    }

    for field, expected in checks.items():

        actual = row[field]

        if not math.isclose(
            float(actual),
            float(expected),
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                f"{run_id}: {field} mismatch "
                f"{actual} != {expected}"
            )

    if config_id == "LSTM_03":

        if int(row["hidden_size"]) != 128:
            raise RuntimeError(
                f"{run_id}: hidden size mismatch"
            )

    else:

        if int(row["d_model"]) != 64:
            raise RuntimeError(
                f"{run_id}: d_model mismatch"
            )

        if int(row["nhead"]) != 2:
            raise RuntimeError(
                f"{run_id}: nhead mismatch"
            )

        if int(row["dim_feedforward"]) != 128:
            raise RuntimeError(
                f"{run_id}: FFN mismatch"
            )

    #
    # Class-weight recomputation from frozen training counts
    #
    train_n = int(row["train_sequences"])
    train_pos = int(row["train_positives"])
    train_neg = int(row["train_negatives"])

    if train_neg != train_n - train_pos:
        raise RuntimeError(
            f"{run_id}: training count inconsistency"
        )

    recomputed_pos_weight = (
        train_neg / train_pos
    )

    if not math.isclose(
        recomputed_pos_weight,
        float(row["pos_weight"]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            f"{run_id}: pos_weight mismatch"
        )

    #
    # Frozen checkpoint / threshold policy
    #
    if (
        str(row["checkpoint_monitor"])
        != "trailing3_partial_validation_pr_auc"
    ):
        raise RuntimeError(
            f"{run_id}: checkpoint rule mismatch"
        )

    if (
        str(row["early_stop_monitor"])
        != "trailing3_partial_validation_pr_auc"
    ):
        raise RuntimeError(
            f"{run_id}: early-stop rule mismatch"
        )

    if int(row["early_stop_patience"]) != 5:
        raise RuntimeError(
            f"{run_id}: early-stop patience mismatch"
        )

    if not math.isclose(
        float(row["checkpoint_tolerance"]),
        1e-6,
        rel_tol=0,
        abs_tol=1e-15,
    ):
        raise RuntimeError(
            f"{run_id}: checkpoint tolerance mismatch"
        )

    if int(row["threshold_grid_points"]) != 181:
        raise RuntimeError(
            f"{run_id}: threshold grid mismatch"
        )

    #
    # Test-selection prohibitions
    #
    for field in [
        "test_used_for_training",
        "test_used_for_checkpoint",
        "test_used_for_threshold",
        "test_used_for_model_selection",
    ]:
        value = row[field]

        if isinstance(value, str):
            is_false = value.strip().lower() == "false"
        else:
            is_false = not bool(value)

        if not is_false:
            raise RuntimeError(
                f"{run_id}: forbidden test-use flag: {field}"
            )

    audit.append({
        "run_id": run_id,
        "split_seed": split_seed,
        "model_seed": model_seed,
        "architecture": architecture,
        "config_id": config_id,
        "split_manifest": split_path.name,
        "scaler_file": scaler_path.name,
        "scaler_sha256": actual_scaler_sha,
        "train_sequences": train_n,
        "train_positives": train_pos,
        "pos_weight": recomputed_pos_weight,
        "batch_size": int(row["batch_size"]),
        "max_epochs": int(row["max_epochs"]),
        "checkpoint_monitor":
            row["checkpoint_monitor"],
        "threshold_source":
            row["threshold_source"],
        "binding_status": "PASS",
    })


audit_df = pd.DataFrame(audit)

audit_df.to_csv(
    OUT,
    index=False,
    float_format="%.17g",
)


# ------------------------------------------------------------------
# Pairing check
# ------------------------------------------------------------------

for split_seed in EXPECTED_SPLITS:

    for model_seed in EXPECTED_MODEL_SEEDS:

        pair = audit_df[
            (audit_df["split_seed"] == split_seed)
            & (audit_df["model_seed"] == model_seed)
        ]

        if len(pair) != 2:
            raise RuntimeError(
                f"split {split_seed}, seed {model_seed}: "
                "expected exactly two architecture runs"
            )

        if set(pair["architecture"]) != {
            "lstm",
            "transformer",
        }:
            raise RuntimeError(
                f"split {split_seed}, seed {model_seed}: "
                "pair mismatch"
            )


print("\n" + "=" * 78)
print("AUDIT SUMMARY")
print("=" * 78)

print("Resolved runs =", len(audit_df))
print("Unique runs =", audit_df["run_id"].nunique())

print(
    "Architecture counts =",
    audit_df["architecture"]
    .value_counts()
    .to_dict()
)

print(
    "Model seeds =",
    sorted(audit_df["model_seed"].unique().tolist())
)

print(
    "Split seeds =",
    sorted(audit_df["split_seed"].unique().tolist())
)

print(
    "Binding statuses =",
    audit_df["binding_status"]
    .value_counts()
    .to_dict()
)

print("\nOutput SHA256:")
print(sha256(OUT), OUT)

print("\nScript SHA256:")
print(
    sha256(Path(__file__)),
    Path(__file__).resolve(),
)

print("\n" + "=" * 78)
print("E5 GATE 5A: PASS")
print("=" * 78)

print("Production runs launched: NO")
print("Model training performed: NO")
print("Test predictions computed: NO")
print("Manifest modified: NO")
print("Split manifests modified: NO")
print("Scalers modified: NO")
