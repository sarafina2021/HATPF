from pathlib import Path
from itertools import product
import hashlib

import numpy as np
import pandas as pd


# ============================================================
# PROTOCOL
# ============================================================

CONFIG_SAMPLING_SEED = 2026
N_CONFIGS_PER_ARCH = 12

MODEL_SEEDS = [42, 43, 44]

# Shared search dimensions
LEARNING_RATES = [
    3e-4,
    5e-4,
    1e-3,
    2e-3,
]

WEIGHT_DECAYS = [
    1e-5,
    1e-4,
    1e-3,
]

DROPOUTS = [
    0.1,
    0.2,
    0.3,
]

BATCH_SIZES = [
    128,
    256,
]

# LSTM-specific
LSTM_HIDDEN_SIZES = [
    64,
    128,
    256,
]

LSTM_LAYERS = [
    1,
    2,
]

# Transformer-specific
TRANSFORMER_D_MODELS = [
    64,
    128,
    256,
]

TRANSFORMER_LAYERS = [
    1,
    2,
]

TRANSFORMER_HEADS = [
    2,
    4,
]

TRANSFORMER_FFN_RATIOS = [
    2,
    4,
]


# ============================================================
# FROZEN TRAINING SEMANTICS
# ============================================================

PROXY_POSITIVES = 6_343
PROXY_NEGATIVES = 317_150

POS_WEIGHT = (
    PROXY_NEGATIVES
    / PROXY_POSITIVES
)

assert POS_WEIGHT == 50.0

EPOCH_CAP = 20
EARLY_STOP_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 2
GRAD_CLIP_NORM = 1.0

CHECKPOINT_METRIC = "validation_pr_auc"
THRESHOLD_METRIC = "validation_f1"

OUT_CONFIGS = Path(
    "E3_config_manifest.csv"
)

OUT_RUNS = Path(
    "E3_run_manifest.csv"
)

OUT_PROTOCOL = Path(
    "E3_training_protocol.csv"
)


print("=" * 76)
print("E3 GATE 5B — PROSPECTIVE TUNING CONFIGURATION FREEZE")
print("=" * 76)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)

    return h.hexdigest()


# ============================================================
# 1. SAMPLE 12 MATCHED SHARED SETTINGS
# ============================================================

shared_space = list(
    product(
        LEARNING_RATES,
        WEIGHT_DECAYS,
        DROPOUTS,
        BATCH_SIZES,
    )
)

assert len(shared_space) == 72

rng = np.random.default_rng(
    CONFIG_SAMPLING_SEED
)

shared_selected_ids = rng.choice(
    len(shared_space),
    size=N_CONFIGS_PER_ARCH,
    replace=False,
)

shared_selected = [
    shared_space[i]
    for i in shared_selected_ids
]


# ============================================================
# 2. SAMPLE LSTM-SPECIFIC SETTINGS
# ============================================================

lstm_space = list(
    product(
        LSTM_HIDDEN_SIZES,
        LSTM_LAYERS,
    )
)

assert len(lstm_space) == 6

# There are only six unique LSTM structural combinations.
# Twelve configurations therefore cannot all have distinct
# structure. Draw a balanced random order containing each
# structure exactly twice.
lstm_specific = (
    lstm_space
    + lstm_space
)

lstm_perm = rng.permutation(
    len(lstm_specific)
)

lstm_specific = [
    lstm_specific[i]
    for i in lstm_perm
]


# ============================================================
# 3. SAMPLE TRANSFORMER-SPECIFIC SETTINGS
# ============================================================

transformer_space = [
    x
    for x in product(
        TRANSFORMER_D_MODELS,
        TRANSFORMER_LAYERS,
        TRANSFORMER_HEADS,
        TRANSFORMER_FFN_RATIOS,
    )
    if x[0] % x[2] == 0
]

assert len(transformer_space) == 24

transformer_selected_ids = rng.choice(
    len(transformer_space),
    size=N_CONFIGS_PER_ARCH,
    replace=False,
)

transformer_specific = [
    transformer_space[i]
    for i in transformer_selected_ids
]


# ============================================================
# 4. BUILD MATCHED CONFIGURATION TABLE
# ============================================================

rows = []

for i in range(N_CONFIGS_PER_ARCH):

    config_number = i + 1

    lr, wd, dropout, batch = (
        shared_selected[i]
    )

    hidden, lstm_layers = (
        lstm_specific[i]
    )

    d_model, tr_layers, heads, ffn_ratio = (
        transformer_specific[i]
    )

    rows.append({
        "architecture":
            "lstm",

        "config_id":
            f"LSTM_{config_number:02d}",

        "matched_shared_id":
            f"SHARED_{config_number:02d}",

        "learning_rate":
            lr,

        "weight_decay":
            wd,

        "dropout":
            dropout,

        "batch_size":
            batch,

        "hidden_size":
            hidden,

        "num_layers":
            lstm_layers,

        "d_model":
            np.nan,

        "nhead":
            np.nan,

        "ffn_ratio":
            np.nan,
    })

    rows.append({
        "architecture":
            "transformer",

        "config_id":
            f"TR_{config_number:02d}",

        "matched_shared_id":
            f"SHARED_{config_number:02d}",

        "learning_rate":
            lr,

        "weight_decay":
            wd,

        "dropout":
            dropout,

        "batch_size":
            batch,

        "hidden_size":
            np.nan,

        "num_layers":
            tr_layers,

        "d_model":
            d_model,

        "nhead":
            heads,

        "ffn_ratio":
            ffn_ratio,
    })


configs = pd.DataFrame(rows)

assert len(configs) == 24
assert (
    configs["architecture"]
    .value_counts()
    .to_dict()
    == {
        "lstm": 12,
        "transformer": 12,
    }
)

assert configs[
    "config_id"
].is_unique


# ============================================================
# 5. VERIFY SHARED-DIMENSION MATCHING
# ============================================================

shared_cols = [
    "learning_rate",
    "weight_decay",
    "dropout",
    "batch_size",
]

for shared_id, g in configs.groupby(
    "matched_shared_id"
):

    assert len(g) == 2

    assert set(
        g["architecture"]
    ) == {
        "lstm",
        "transformer",
    }

    for col in shared_cols:
        assert (
            g[col].nunique()
            == 1
        )


# Transformer validity
tr = configs[
    configs["architecture"]
    == "transformer"
].copy()

assert np.all(
    tr["d_model"].astype(int)
    % tr["nhead"].astype(int)
    == 0
)


# ============================================================
# 6. SAVE CONFIG MANIFEST
# ============================================================

configs.to_csv(
    OUT_CONFIGS,
    index=False,
)


# ============================================================
# 7. EXPAND TO RUN-LEVEL MANIFEST
#
# 24 configs × 3 seeds = 72 fits.
# ============================================================

run_rows = []

for _, row in configs.iterrows():

    for seed in MODEL_SEEDS:

        run_rows.append({
            "run_id":
                f"{row['config_id']}_S{seed}",

            "architecture":
                row["architecture"],

            "config_id":
                row["config_id"],

            "matched_shared_id":
                row["matched_shared_id"],

            "model_seed":
                seed,

            "test_access_during_tuning":
                False,
        })


runs = pd.DataFrame(
    run_rows
)

assert len(runs) == 72
assert runs["run_id"].is_unique

runs.to_csv(
    OUT_RUNS,
    index=False,
)


# ============================================================
# 8. FREEZE TRAINING PROTOCOL
# ============================================================

protocol = pd.DataFrame([
    {
        "parameter":
            "config_sampling_seed",
        "value":
            CONFIG_SAMPLING_SEED,
    },
    {
        "parameter":
            "configs_per_architecture",
        "value":
            N_CONFIGS_PER_ARCH,
    },
    {
        "parameter":
            "model_seeds",
        "value":
            "42;43;44",
    },
    {
        "parameter":
            "training_proxy",
        "value":
            "all positives + 1:50 sampled negatives",
    },
    {
        "parameter":
            "proxy_positive_count",
        "value":
            PROXY_POSITIVES,
    },
    {
        "parameter":
            "proxy_negative_count",
        "value":
            PROXY_NEGATIVES,
    },
    {
        "parameter":
            "loss",
        "value":
            "BCEWithLogitsLoss",
    },
    {
        "parameter":
            "pos_weight_formula",
        "value":
            "proxy_negatives/proxy_positives",
    },
    {
        "parameter":
            "pos_weight",
        "value":
            POS_WEIGHT,
    },
    {
        "parameter":
            "pos_weight_multiplier_search",
        "value":
            "none",
    },
    {
        "parameter":
            "optimizer",
        "value":
            "AdamW",
    },
    {
        "parameter":
            "epoch_cap",
        "value":
            EPOCH_CAP,
    },
    {
        "parameter":
            "early_stop_patience",
        "value":
            EARLY_STOP_PATIENCE,
    },
    {
        "parameter":
            "scheduler",
        "value":
            "ReduceLROnPlateau",
    },
    {
        "parameter":
            "scheduler_factor",
        "value":
            SCHEDULER_FACTOR,
    },
    {
        "parameter":
            "scheduler_patience",
        "value":
            SCHEDULER_PATIENCE,
    },
    {
        "parameter":
            "gradient_clip_norm",
        "value":
            GRAD_CLIP_NORM,
    },
    {
        "parameter":
            "checkpoint_selection",
        "value":
            CHECKPOINT_METRIC,
    },
    {
        "parameter":
            "operating_threshold_selection",
        "value":
            THRESHOLD_METRIC,
    },
    {
        "parameter":
            "validation_distribution",
        "value":
            "full natural prevalence",
    },
    {
        "parameter":
            "test_during_tuning",
        "value":
            "forbidden",
    },
])

protocol.to_csv(
    OUT_PROTOCOL,
    index=False,
)


# ============================================================
# 9. HASH / REPORT
# ============================================================

config_sha = sha256_file(
    OUT_CONFIGS
)

run_sha = sha256_file(
    OUT_RUNS
)

protocol_sha = sha256_file(
    OUT_PROTOCOL
)


print(
    "\nCONFIGURATION MANIFEST"
)
print("-" * 76)

print(
    configs.to_string(
        index=False
    )
)

print(
    "\nRUN COUNTS"
)
print("-" * 76)

print(
    runs.groupby(
        "architecture"
    ).size()
)

print(
    "\nTRAINING PROTOCOL"
)
print("-" * 76)

print(
    protocol.to_string(
        index=False
    )
)

print("\nSHA256")
print(
    "  config manifest:",
    config_sha
)
print(
    "  run manifest:   ",
    run_sha
)
print(
    "  protocol:       ",
    protocol_sha
)

print("\nOutputs:")
print(
    OUT_CONFIGS.resolve()
)
print(
    OUT_RUNS.resolve()
)
print(
    OUT_PROTOCOL.resolve()
)

print(
    "\nE3 GATE 5B STATUS: PASS"
)
