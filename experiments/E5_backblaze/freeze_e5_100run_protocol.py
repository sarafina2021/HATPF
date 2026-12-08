from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


# ============================================================
# ROOTS
# ============================================================

ROOT = Path.cwd()

E3_ROOT = (
    Path.home()
    / "FLCODES"
    / "anchor-1"
    / "E3_tuning_parity"
)

E4_ROOT = (
    Path.home()
    / "FLCODES"
    / "anchor-1"
    / "E4_checkpoint_stability"
)

SPLIT_ROOT = ROOT / "e5_splits"
SCALER_ROOT = ROOT / "e5_preprocessing" / "scalers"

OUT_ROOT = ROOT / "e5_protocol"
OUT_ROOT.mkdir(parents=True, exist_ok=True)


# ============================================================
# FROZEN UPSTREAM HASHES
# ============================================================

EXPECTED_HASHES = {
    "E3_selected_configs.csv":
        "7e602e92ef64c9103bf9545db667c6dce8fcded252dcb7c621ce687d0b5c59df",

    "E3_pretest_selection_freeze.txt":
        "151857b2f3715e1b2bb3af77506947da212f0f1e770bc0d0378e5834bd90161c",

    "E3_selection_rule.txt":
        "060e8d3899440c0a15aee58525210628f108eabb141a6a9752a9af4beeedfaed",

    "E4_checkpoint_rule_freeze.txt":
        "85169bd31c7346ac04972871dbb27589f44c1b29d11ae126a90b307f3e2e169d",

    "drive_split_summary.csv":
        "a2855a75a9d1f35070c62b064e615e2a4a9702604f3055bf2efd451d28f8a1a0",

    "drive_split_sha256.csv":
        "45272b7b216cfd73b8f3e695f09d3dfc04eebab112eade7df4f359ab1df0c898",

    "E5_sequence_accounting.csv":
        "f1575b145642e6e86bc7ac25d0dbe20e74af150d816b56a9187d489869c6dc53",

    "E5_training_raw_medians.csv":
        "a029665bfd3a84b69821b0af4daaed8951b9e429ed311c8f9d83b574a8917719",

    "E5_scaler_summary.csv":
        "3792d7924b4a570c3fa1451ed003716cf5f875942c92096e564a18dcb29441f1",

    "E5_preprocessing_application_audit.csv":
        "5c8f466689e905cf69227d79d4acaa105423dacda2ed998d14ce633a59f1393f",
}


# ============================================================
# SPLIT-LEVEL COUNTS FROM CLOSED GATE 2
# ============================================================

COUNTS = {
    100: dict(train_n=16268203, train_pos=6258,
              val_n=3481455, val_pos=1392,
              test_n=3499839, test_pos=1382),

    101: dict(train_n=16281025, train_pos=6267,
              val_n=3472392, val_pos=1403,
              test_n=3496080, test_pos=1362),

    102: dict(train_n=16306076, train_pos=6309,
              val_n=3460230, val_pos=1346,
              test_n=3483191, test_pos=1377),

    103: dict(train_n=16280930, train_pos=6272,
              val_n=3497760, val_pos=1385,
              test_n=3470807, test_pos=1375),

    104: dict(train_n=16290931, train_pos=6239,
              val_n=3473341, val_pos=1395,
              test_n=3485225, test_pos=1398),

    105: dict(train_n=16257560, train_pos=6346,
              val_n=3492611, val_pos=1402,
              test_n=3499326, test_pos=1284),

    106: dict(train_n=16281527, train_pos=6310,
              val_n=3490162, val_pos=1383,
              test_n=3477808, test_pos=1339),

    107: dict(train_n=16271460, train_pos=6309,
              val_n=3495230, val_pos=1356,
              test_n=3482807, test_pos=1367),

    108: dict(train_n=16272638, train_pos=6322,
              val_n=3498115, val_pos=1322,
              test_n=3478744, test_pos=1388),

    109: dict(train_n=16281519, train_pos=6307,
              val_n=3499047, val_pos=1383,
              test_n=3468931, test_pos=1342),
}


# ============================================================
# EXACT SELECTED CONFIGURATIONS FROM E3
# ============================================================

CONFIGS = {
    "LSTM_03": {
        "architecture": "lstm",
        "learning_rate": 3e-4,
        "weight_decay": 1e-5,
        "dropout": 0.1,
        "batch_size": 256,
        "hidden_size": 128,
        "num_layers": 1,
        "bidirectional": False,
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
        "ffn_ratio": 2,
        "dim_feedforward": 128,
    },
}


SPLIT_SEEDS = list(range(100, 110))
TRAINING_SEEDS = [42, 43, 44, 45, 46]

EXPECTED_TOTAL_RUNS = 100


# ============================================================
# HELPERS
# ============================================================

def sha256(path):
    path = Path(path)

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def verify(path, expected):
    actual = sha256(path)

    print(
        f"{Path(path).name}: "
        f"{'PASS' if actual == expected else 'FAIL'}"
    )

    print(" ", actual)

    if actual != expected:
        raise RuntimeError(
            f"Frozen artifact hash mismatch:\n{path}"
        )


# ============================================================
# HEADER
# ============================================================

print("=" * 78)
print("E5 GATE 4B — FREEZE 100-RUN EXPERIMENTAL PROTOCOL")
print("=" * 78)

print("\nNo model training is performed by this script.")
print("No test prediction is performed by this script.")


# ============================================================
# VERIFY FROZEN UPSTREAM ARTIFACTS
# ============================================================

print("\n" + "=" * 78)
print("UPSTREAM ARTIFACT INTEGRITY")
print("=" * 78)

upstream = {
    "E3_selected_configs.csv":
        E3_ROOT / "E3_selected_configs.csv",

    "E3_pretest_selection_freeze.txt":
        E3_ROOT / "E3_pretest_selection_freeze.txt",

    "E3_selection_rule.txt":
        E3_ROOT / "E3_selection_rule.txt",

    "E4_checkpoint_rule_freeze.txt":
        E4_ROOT / "E4_checkpoint_rule_freeze.txt",

    "drive_split_summary.csv":
        SPLIT_ROOT / "drive_split_summary.csv",

    "drive_split_sha256.csv":
        SPLIT_ROOT / "drive_split_sha256.csv",

    "E5_sequence_accounting.csv":
        SPLIT_ROOT / "E5_sequence_accounting.csv",

    "E5_training_raw_medians.csv":
        ROOT / "e5_preprocessing" / "E5_training_raw_medians.csv",

    "E5_scaler_summary.csv":
        SCALER_ROOT / "E5_scaler_summary.csv",

    "E5_preprocessing_application_audit.csv":
        SCALER_ROOT / "E5_preprocessing_application_audit.csv",
}

for name, path in upstream.items():
    verify(
        path,
        EXPECTED_HASHES[name],
    )


# ============================================================
# CHECK E3 SELECTED CONFIG IDS
# ============================================================

print("\n" + "=" * 78)
print("E3 SELECTED-CONFIG ID CHECK")
print("=" * 78)

selected_text = (
    E3_ROOT / "E3_selected_configs.csv"
).read_text(
    encoding="utf-8"
)

for config_id in ["LSTM_03", "TR_12"]:
    if config_id not in selected_text:
        raise RuntimeError(
            f"{config_id} absent from frozen E3 selection file."
        )

    print(config_id, "PASS")


# ============================================================
# LOAD SCALER HASHES
# ============================================================

scaler_summary = pd.read_csv(
    SCALER_ROOT / "E5_scaler_summary.csv"
)

if set(scaler_summary["split_seed"]) != set(SPLIT_SEEDS):
    raise RuntimeError(
        "Scaler summary does not contain exactly seeds 100-109."
    )

scaler_hash_by_seed = dict(
    zip(
        scaler_summary["split_seed"].astype(int),
        scaler_summary["scaler_npz_sha256"].astype(str),
    )
)


# ============================================================
# DERIVE TRAINING-ONLY POSITIVE-CLASS WEIGHT
# ============================================================

print("\n" + "=" * 78)
print("TRAINING-ONLY CLASS WEIGHTS")
print("=" * 78)

pos_weights = {}

for split_seed in SPLIT_SEEDS:

    c = COUNTS[split_seed]

    negatives = (
        c["train_n"]
        - c["train_pos"]
    )

    pos_weight = (
        negatives
        / c["train_pos"]
    )

    pos_weights[split_seed] = pos_weight

    print(
        f"split {split_seed}: "
        f"negative={negatives:,} "
        f"positive={c['train_pos']:,} "
        f"pos_weight={pos_weight:.12f}"
    )


# ============================================================
# BUILD EXACT 100-RUN MANIFEST
# ============================================================

rows = []

for split_seed in SPLIT_SEEDS:

    c = COUNTS[split_seed]

    for training_seed in TRAINING_SEEDS:

        for config_id in [
            "LSTM_03",
            "TR_12",
        ]:

            cfg = CONFIGS[config_id]

            run_id = (
                f"E5_S{split_seed}_"
                f"T{training_seed}_"
                f"{config_id}"
            )

            row = {
                "run_id": run_id,

                "split_seed": split_seed,
                "training_seed": training_seed,

                "architecture":
                    cfg["architecture"],

                "config_id": config_id,

                "train_sequences":
                    c["train_n"],

                "train_positives":
                    c["train_pos"],

                "train_negatives":
                    c["train_n"]
                    - c["train_pos"],

                "val_sequences":
                    c["val_n"],

                "val_positives":
                    c["val_pos"],

                "test_sequences":
                    c["test_n"],

                "test_positives":
                    c["test_pos"],

                "pos_weight":
                    pos_weights[split_seed],

                "learning_rate":
                    cfg["learning_rate"],

                "weight_decay":
                    cfg["weight_decay"],

                "dropout":
                    cfg["dropout"],

                "batch_size":
                    cfg["batch_size"],

                "max_epochs": 20,

                "early_stop_patience": 5,

                "gradient_clip_norm": 1.0,

                "scheduler":
                    "ReduceLROnPlateau",

                "scheduler_mode":
                    "max",

                "scheduler_monitor":
                    "raw_validation_pr_auc",

                "scheduler_factor": 0.5,

                "scheduler_patience": 2,

                "checkpoint_monitor":
                    "trailing3_partial_validation_pr_auc",

                "checkpoint_tolerance":
                    1e-6,

                "checkpoint_tie_rule":
                    "retain_earlier",

                "early_stop_monitor":
                    "trailing3_partial_validation_pr_auc",

                "threshold_source":
                    "restored_checkpoint_validation_only",

                "threshold_metric":
                    "F1",

                "threshold_grid_start":
                    0.05,

                "threshold_grid_end":
                    0.95,

                "threshold_grid_points":
                    181,

                "scaler_npz_sha256":
                    scaler_hash_by_seed[
                        split_seed
                    ],

                "test_used_for_training":
                    False,

                "test_used_for_checkpoint":
                    False,

                "test_used_for_threshold":
                    False,

                "test_used_for_model_selection":
                    False,
            }

            #
            # architecture-specific fields
            #
            if config_id == "LSTM_03":

                row.update({
                    "hidden_size":
                        cfg["hidden_size"],

                    "num_layers":
                        cfg["num_layers"],

                    "bidirectional":
                        cfg["bidirectional"],

                    "d_model": np.nan,
                    "nhead": np.nan,
                    "dim_feedforward": np.nan,
                    "ffn_ratio": np.nan,
                })

            else:

                row.update({
                    "hidden_size": np.nan,

                    "num_layers":
                        cfg["num_layers"],

                    "bidirectional":
                        np.nan,

                    "d_model":
                        cfg["d_model"],

                    "nhead":
                        cfg["nhead"],

                    "dim_feedforward":
                        cfg["dim_feedforward"],

                    "ffn_ratio":
                        cfg["ffn_ratio"],
                })

            rows.append(row)


manifest = pd.DataFrame(rows)


# ============================================================
# HARD ASSERTIONS
# ============================================================

if len(manifest) != EXPECTED_TOTAL_RUNS:
    raise RuntimeError(
        f"Expected {EXPECTED_TOTAL_RUNS} runs; "
        f"found {len(manifest)}."
    )

if manifest["run_id"].nunique() != 100:
    raise RuntimeError(
        "Run IDs are not unique."
    )

arch_counts = (
    manifest["architecture"]
    .value_counts()
    .to_dict()
)

if arch_counts != {
    "lstm": 50,
    "transformer": 50,
}:
    raise RuntimeError(
        f"Unexpected architecture counts: {arch_counts}"
    )

for split_seed in SPLIT_SEEDS:

    x = manifest[
        manifest["split_seed"]
        == split_seed
    ]

    if len(x) != 10:
        raise RuntimeError(
            f"Split {split_seed} does not have 10 runs."
        )

    if set(x["training_seed"]) != set(TRAINING_SEEDS):
        raise RuntimeError(
            f"Split {split_seed}: training seed mismatch."
        )

    for t in TRAINING_SEEDS:

        pair = x[
            x["training_seed"] == t
        ]

        if set(pair["architecture"]) != {
            "lstm",
            "transformer",
        }:
            raise RuntimeError(
                f"Split {split_seed}, seed {t}: "
                "architecture pairing failure."
            )


# ============================================================
# SAVE RUN MANIFEST
# ============================================================

MANIFEST_PATH = (
    OUT_ROOT
    / "E5_100run_manifest.csv"
)

manifest.to_csv(
    MANIFEST_PATH,
    index=False,
    float_format="%.17g",
)


# ============================================================
# FREEZE PROTOCOL
# ============================================================

protocol = {
    "experiment": (
        "E5 corrected Backblaze robustness evaluation"
    ),

    "purpose": (
        "Evaluate E3-selected specialized LSTM and "
        "homogeneous Transformer across independent "
        "corrected drive-level splits and stochastic "
        "training seeds."
    ),

    "run_count": 100,

    "split_seeds": SPLIT_SEEDS,

    "training_seeds": TRAINING_SEEDS,

    "training_seed_choice": (
        "Supervisor-specified model seeds 42-46, nested within each split; "
        "the overlap with E3 tuning seeds 42-44 is required by the E5 specification."
    ),

    "architectures": {
        "lstm": "LSTM_03",
        "transformer": "TR_12",
    },

    "configs": CONFIGS,

    "training": {
        "max_epochs": 20,

        "optimizer": "AdamW",

        "loss": "BCEWithLogitsLoss",

        "class_weight": (
            "For each drive split, pos_weight = "
            "N_negative_training_sequences / "
            "N_positive_training_sequences. "
            "Same value used by both architectures "
            "within that split."
        ),

        "gradient_clip_norm": 1.0,

        "scheduler": {
            "name": "ReduceLROnPlateau",
            "mode": "max",
            "factor": 0.5,
            "patience": 2,
            "monitor": "raw validation PR-AUC",
            "note": (
                "Preserves E3 scheduler semantics. "
                "E4 altered checkpoint/early-stop selection, "
                "not scheduler semantics."
            ),
        },
    },

    "checkpoint_rule": {
        "source":
            "E4_checkpoint_rule_freeze.txt",

        "score": (
            "At epoch e, S_e is the arithmetic mean "
            "of validation PR-AUC over epochs "
            "max(1,e-2) through e."
        ),

        "epoch_1":
            "S_1 = PR-AUC_1",

        "epoch_2":
            "S_2 = mean(PR-AUC_1, PR-AUC_2)",

        "epoch_ge_3":
            "S_e = mean(PR-AUC_{e-2}, PR-AUC_{e-1}, PR-AUC_e)",

        "improvement":
            "S_e > best_S + 1e-6",

        "tie_rule":
            "Within 1e-6 retain earlier checkpoint.",

        "early_stopping_monitor":
            "same trailing-3 partial score",

        "early_stopping_patience":
            5,

        "checkpoint_persistence":
            "Exact selected state_dict must be written to disk.",
    },

    "threshold_rule": {
        "when": (
            "Only after restoring the selected checkpoint."
        ),

        "data":
            "validation predictions only",

        "objective":
            "maximum validation F1",

        "grid": {
            "start": 0.05,
            "end": 0.95,
            "points": 181,
            "step": 0.005,
        },

        "test_threshold":
            "The validation-selected threshold is frozen and "
            "then applied unchanged to test predictions.",
    },

    "preprocessing": {
        "median_fit":
            "training-drive raw daily rows only",

        "scaler_fit":
            "flattened overlapping training-sequence timesteps only",

        "validation_or_test_fit":
            False,

        "per_split":
            True,
    },

    "test_policy": {
        "during_training":
            False,

        "checkpoint_selection":
            False,

        "threshold_selection":
            False,

        "hyperparameter_selection":
            False,

        "permitted_time": (
            "Only after the run's selected checkpoint is restored "
            "and its operating threshold is frozen from validation."
        ),

        "permitted_metrics": [
            "PR-AUC",
            "ROC-AUC",
            "accuracy",
            "precision",
            "recall",
            "F1",
            "Brier score",
        ],

        "no_feedback_rule": (
            "No test result may change configuration, optimizer, "
            "epochs, checkpoint rule, threshold rule, preprocessing, "
            "or rerun eligibility."
        ),
    },

    "primary_E5_comparison_metric":
        "test PR-AUC",

    "secondary_metrics": [
        "ROC-AUC",
        "precision",
        "recall",
        "F1",
        "accuracy",
        "Brier score",
    ],

    "upstream_sha256": EXPECTED_HASHES,
}


PROTOCOL_PATH = (
    OUT_ROOT
    / "E5_100run_protocol.json"
)

PROTOCOL_PATH.write_text(
    json.dumps(
        protocol,
        indent=2,
    ),
    encoding="utf-8",
)


# ============================================================
# PRE-TRAINING FREEZE NOTE
# ============================================================

freeze_note = f"""
E5 PRE-TRAINING PROTOCOL FREEZE
===============================

STATUS
------
Model training started: NO
Test performance observed: NO
Run manifest frozen: YES

EXPERIMENT SIZE
---------------
Drive-level split seeds: 100-109 (10)
Model seeds per split: 42-46 (5)
Architectures: 2
Total planned runs: 100

E3-SELECTED CONFIGURATIONS
--------------------------
Specialized hardware model: LSTM_03
Homogeneous control: TR_12

CHECKPOINT SELECTION
--------------------
E4 frozen trailing-3 partial validation PR-AUC rule.
Checkpoint improvement requires:
    S_e > best_S + 1e-6
Ties retain the earlier checkpoint.
Early stopping uses the same smoothed score.
Patience = 5.

SCHEDULER
---------
ReduceLROnPlateau
mode = max
factor = 0.5
patience = 2
monitor = raw validation PR-AUC

CLASS WEIGHTING
---------------
For each split:
    pos_weight =
    N_negative_training_sequences /
    N_positive_training_sequences

The same split-specific value is used for both architectures.

THRESHOLD
---------
After restoring the selected checkpoint:
validation-only F1 maximization over
0.05 to 0.95 inclusive in 0.005 increments.

TEST POLICY
-----------
Test predictions are permitted only after:
1. training is complete for that run,
2. the selected checkpoint is restored,
3. the validation-derived threshold is frozen.

Test data never selects:
- architecture,
- configuration,
- preprocessing,
- checkpoint,
- threshold,
- optimizer/scheduler,
- rerun eligibility.

100-RUN MANIFEST SHA256
-----------------------
{sha256(MANIFEST_PATH)}

PROTOCOL JSON SHA256
--------------------
{sha256(PROTOCOL_PATH)}
""".strip() + "\n"

FREEZE_PATH = (
    OUT_ROOT
    / "E5_pretraining_protocol_freeze.txt"
)

FREEZE_PATH.write_text(
    freeze_note,
    encoding="utf-8",
)


# ============================================================
# HASH MANIFEST
# ============================================================

hash_rows = []

for p in [
    MANIFEST_PATH,
    PROTOCOL_PATH,
    FREEZE_PATH,
]:

    hash_rows.append({
        "file": p.name,
        "sha256": sha256(p),
    })

HASH_PATH = (
    OUT_ROOT
    / "E5_protocol_sha256.csv"
)

pd.DataFrame(
    hash_rows
).to_csv(
    HASH_PATH,
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 78)
print("100-RUN MANIFEST SUMMARY")
print("=" * 78)

print("Total runs =", len(manifest))
print("Unique run IDs =", manifest["run_id"].nunique())
print("Architecture counts =", arch_counts)

print(
    "Split seeds =",
    sorted(
        manifest["split_seed"]
        .unique()
        .tolist()
    ),
)

print(
    "Training seeds =",
    sorted(
        manifest["training_seed"]
        .unique()
        .tolist()
    ),
)

print("\nConfig counts:")
print(
    manifest["config_id"]
    .value_counts()
    .to_string()
)

print("\nFirst 8 run IDs:")
for x in manifest["run_id"].head(8):
    print(" ", x)


print("\n" + "=" * 78)
print("FROZEN OUTPUT HASHES")
print("=" * 78)

for p in [
    MANIFEST_PATH,
    PROTOCOL_PATH,
    FREEZE_PATH,
    HASH_PATH,
    Path(__file__),
]:
    print(
        sha256(p),
        p.resolve(),
    )


print("\n" + "=" * 78)
print("E5 GATE 4B: PASS / PROTOCOL FROZEN")
print("=" * 78)

print("Planned runs: 100")
print("Training performed: NO")
print("Test predictions/metrics computed: NO")
print("Test used for any selection decision: NO")
print("E3 selected configs changed: NO")
print("E4 checkpoint rule changed: NO")
print("E5 split manifests changed: NO")
print("E5 preprocessing artifacts changed: NO")
