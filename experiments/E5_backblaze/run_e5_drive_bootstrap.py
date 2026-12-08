from pathlib import Path
import json
import hashlib
import importlib.util
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score


ROOT = Path(".")
REPAIR = ROOT / "e5_bootstrap_repair"
PRED_ROOT = REPAIR / "predictions"

SPLIT_SEED = 106
MODEL_SEEDS = [42, 43, 44, 45, 46]
N_BOOT = 2000
BOOTSTRAP_SEED = 20260914
BLOCK = 100

PROTOCOL = REPAIR / "E5_bootstrap_protocol_freeze.json"
REPRO_AUDIT = REPAIR / "E5_bootstrap_prediction_reproduction_audit.csv"

ORIGINAL_EVALUATOR = ROOT / "evaluate_e5_heldout_test.py"
RECON_EVALUATOR = ROOT / "reconstruct_e5_bootstrap_predictions.py"

EXPECTED_ORIGINAL_EVALUATOR_SHA = (
    "eeab32f04d6d5f90981a3ca6cc3239f13f4082e58c1c71ce6712e36e01f8252b"
)

NPZ_PATH = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

SPLIT_MANIFEST = (
    ROOT
    / "e5_splits"
    / "drive_split_seed_106.csv"
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


# ======================================================================
# PRE-FLIGHT
# ======================================================================

require(PROTOCOL.exists(), PROTOCOL)
require(REPRO_AUDIT.exists(), REPRO_AUDIT)
require(ORIGINAL_EVALUATOR.exists(), ORIGINAL_EVALUATOR)
require(RECON_EVALUATOR.exists(), RECON_EVALUATOR)
require(NPZ_PATH.exists(), NPZ_PATH)
require(SPLIT_MANIFEST.exists(), SPLIT_MANIFEST)

require(
    sha(ORIGINAL_EVALUATOR)
    == EXPECTED_ORIGINAL_EVALUATOR_SHA,
    "Original frozen evaluator hash mismatch."
)

protocol = json.loads(PROTOCOL.read_text())

require(
    int(protocol["selected_split_seed"]) == SPLIT_SEED,
    "Bootstrap protocol selected split mismatch."
)
require(
    int(protocol["bootstrap_resamples"]) == N_BOOT,
    "Bootstrap replicate count mismatch."
)
require(
    int(protocol["bootstrap_seed"]) == BOOTSTRAP_SEED,
    "Bootstrap seed mismatch."
)
require(
    protocol["model_seeds"] == MODEL_SEEDS,
    "Model-seed set mismatch."
)

audit = pd.read_csv(REPRO_AUDIT)

require(len(audit) == 10, "Reproduction audit must contain 10 runs.")
require((audit["status"] == "PASS").all(), "Not all predictions passed reproduction audit.")
require(
    float(audit["abs_diff_pr_auc_npz"].max()) <= 1e-7,
    "Prediction reproduction PR-AUC tolerance failed."
)
require(
    float(audit["abs_diff_roc_auc_npz"].max()) <= 1e-7,
    "Prediction reproduction ROC-AUC tolerance failed."
)


# ======================================================================
# LOAD EXACT TEST-DRIVE MAPPING FROM THE FROZEN EVALUATOR FUNCTION
# ======================================================================

spec = importlib.util.spec_from_file_location(
    "recon_eval",
    RECON_EVALUATOR
)
recon_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recon_eval)

seq = np.load(NPZ_PATH, allow_pickle=True)

unique_serials = seq["unique_serials"]

test_drive_indices = recon_eval.load_test_drive_indices(
    SPLIT_MANIFEST,
    unique_serials
)

test_drive_indices = np.asarray(
    test_drive_indices,
    dtype=np.int64
)

require(
    len(test_drive_indices) == 12176,
    f"Expected 12,176 assigned test drives, got {len(test_drive_indices)}"
)
require(
    len(np.unique(test_drive_indices)) == 12176,
    "Assigned test-drive indices are not unique."
)

D = len(test_drive_indices)

global_to_local = np.full(
    len(unique_serials),
    -1,
    dtype=np.int32
)

global_to_local[test_drive_indices] = np.arange(
    D,
    dtype=np.int32
)


# ======================================================================
# VERIFY THAT ALL TEN PREDICTION FILES USE IDENTICAL TEST OBSERVATIONS
# ======================================================================

run_specs = []

for seed in MODEL_SEEDS:
    run_specs.append(
        (
            f"E5_S106_T{seed}_LSTM_03",
            "lstm",
            seed
        )
    )

for seed in MODEL_SEEDS:
    run_specs.append(
        (
            f"E5_S106_T{seed}_TR_12",
            "transformer",
            seed
        )
    )

ref_test_indices = None
ref_drive_id = None
ref_y = None

for run_id, arch, seed in run_specs:

    path = (
        PRED_ROOT
        / f"{run_id}_test_predictions.npz"
    )

    require(path.exists(), f"Missing prediction file: {path}")

    with np.load(path) as z:
        ti = np.asarray(z["test_indices"], dtype=np.int64)
        di = np.asarray(z["drive_id"], dtype=np.int64)
        yy = np.asarray(z["y_true"], dtype=np.uint8)

    if ref_test_indices is None:
        ref_test_indices = ti
        ref_drive_id = di
        ref_y = yy
    else:
        require(
            np.array_equal(ti, ref_test_indices),
            f"{run_id}: test_indices differ."
        )
        require(
            np.array_equal(di, ref_drive_id),
            f"{run_id}: drive_id differs."
        )
        require(
            np.array_equal(yy, ref_y),
            f"{run_id}: labels differ."
        )

require(
    len(ref_y) == 3477808,
    f"Unexpected split-106 sequence count: {len(ref_y)}"
)

require(
    int(ref_y.sum()) == 1339,
    f"Unexpected positive count: {int(ref_y.sum())}"
)

local_drive = global_to_local[ref_drive_id]

require(
    np.all(local_drive >= 0),
    "At least one evaluated sequence belongs to a drive outside split 106 test set."
)

n_contributing = len(np.unique(local_drive))
n_zero_sequence = D - n_contributing

require(
    n_contributing == 12077,
    f"Expected 12,077 sequence-contributing drives, got {n_contributing}"
)
require(
    n_zero_sequence == 99,
    f"Expected 99 zero-sequence test drives, got {n_zero_sequence}"
)


# ======================================================================
# FREEZE / RECORD SAMPLING-FRAME CLARIFICATION
# ======================================================================

clarification = REPAIR / "E5_bootstrap_sampling_frame_clarification.txt"

clarification.write_text(
f"""E5 BOOTSTRAP SAMPLING-FRAME CLARIFICATION

Supervisor instruction:
Resample the selected split's test drives with replacement.

Selected split:
{SPLIT_SEED}

Assigned test drives:
{D}

Test drives contributing at least one eligible 14-day sequence:
{n_contributing}

Assigned test drives contributing zero eligible sequences:
{n_zero_sequence}

Bootstrap population:
ALL {D} assigned test drives.

The {n_zero_sequence} zero-sequence drives remain in the sampling frame.
When sampled, they contribute no sequence observations, exactly as implied
by the frozen sequence-construction protocol.

This clarification was recorded before calculation of any bootstrap
confidence interval.

No model retraining.
No checkpoint reselection.
No threshold reselection.
No split regeneration.
Primary 10-split E5 inference unchanged.
"""
)


# ======================================================================
# GENERATE ONE COMMON SET OF 2,000 DRIVE-LEVEL RESAMPLES
# ======================================================================

weights_path = (
    REPAIR
    / f"E5_bootstrap_drive_weights_seed{BOOTSTRAP_SEED}.npz"
)

rng = np.random.default_rng(BOOTSTRAP_SEED)

# Each row is one bootstrap sample:
# Multinomial counts from D draws over D assigned test drives.
W = rng.multinomial(
    D,
    np.full(D, 1.0 / D),
    size=N_BOOT
).astype(np.uint16).T

require(W.shape == (D, N_BOOT), "Bootstrap weight matrix shape mismatch.")
require(
    np.all(W.sum(axis=0) == D),
    "Each bootstrap replicate must contain exactly D sampled drives."
)

np.savez_compressed(
    weights_path,
    drive_indices=test_drive_indices,
    weights=W,
    bootstrap_seed=np.array(
        BOOTSTRAP_SEED,
        dtype=np.int64
    ),
    n_resamples=np.array(
        N_BOOT,
        dtype=np.int64
    )
)


# ======================================================================
# EXACT WEIGHTED-AP ENGINE
#
# For fixed model scores, drive bootstrap changes only observation
# multiplicities, not score ordering.
#
# At each unique score attained by a positive sequence:
#   precision = weighted cumulative positives / weighted cumulative total
#
# AP = sum(
#     weighted positive mass entering at threshold
#     * precision_at_threshold
# ) / total weighted positive mass
#
# This is the exact weighted-average-precision definition, including ties.
# ======================================================================

def bootstrap_ap_for_model(run_id, do_direct_weighted_check=False):

    pred_path = (
        PRED_ROOT
        / f"{run_id}_test_predictions.npz"
    )

    with np.load(pred_path) as z:
        y = np.asarray(
            z["y_true"],
            dtype=np.uint8
        )
        probs = np.asarray(
            z["probs"],
            dtype=np.float32
        )
        drive_global = np.asarray(
            z["drive_id"],
            dtype=np.int64
        )

    require(
        np.array_equal(y, ref_y),
        f"{run_id}: label mismatch."
    )

    require(
        np.array_equal(drive_global, ref_drive_id),
        f"{run_id}: drive mapping mismatch."
    )

    ld = global_to_local[drive_global]

    require(np.all(ld >= 0), f"{run_id}: invalid local drive mapping.")

    # Descending unique thresholds at which positive mass occurs.
    thresholds = np.unique(
        probs[y == 1]
    )[::-1]

    K = len(thresholds)

    require(
        1 <= K <= int(y.sum()),
        f"{run_id}: invalid positive-threshold count."
    )

    # First threshold index at which this sequence enters the
    # descending-threshold cumulative set.
    k0 = np.searchsorted(
        -thresholds,
        -probs,
        side="left"
    )

    valid = k0 < K

    # Sparse matrix of ALL sequence mass that enters at each threshold.
    starts_all = sparse.coo_matrix(
        (
            np.ones(
                int(valid.sum()),
                dtype=np.float64
            ),
            (
                k0[valid].astype(np.int32),
                ld[valid].astype(np.int32),
            ),
        ),
        shape=(K, D),
        dtype=np.float64,
    ).tocsr()

    # Sparse matrix of POSITIVE sequence mass entering at each threshold.
    pos_mask = (y == 1)

    pos_k = k0[pos_mask]
    pos_d = ld[pos_mask]

    require(
        np.all(pos_k < K),
        f"{run_id}: positive score missing from threshold set."
    )

    starts_pos = sparse.coo_matrix(
        (
            np.ones(
                len(pos_k),
                dtype=np.float64
            ),
            (
                pos_k.astype(np.int32),
                pos_d.astype(np.int32),
            ),
        ),
        shape=(K, D),
        dtype=np.float64,
    ).tocsr()

    # --------------------------------------------------------------
    # Exact all-drives-once validation against sklearn AP
    # --------------------------------------------------------------
    ones = np.ones(D, dtype=np.float64)

    total_enter = np.asarray(
        starts_all @ ones
    ).reshape(-1)

    pos_enter = np.asarray(
        starts_pos @ ones
    ).reshape(-1)

    total_cum = np.cumsum(total_enter)
    pos_cum = np.cumsum(pos_enter)

    denom = float(pos_enter.sum())

    require(denom > 0, f"{run_id}: zero positive mass.")

    ap_exact = float(
        np.sum(
            pos_enter
            * (pos_cum / total_cum)
        )
        / denom
    )

    ap_sklearn = float(
        average_precision_score(
            y,
            probs
        )
    )

    base_diff = abs(ap_exact - ap_sklearn)

    require(
        base_diff <= 1e-10,
        (
            f"{run_id}: optimized AP engine does not reproduce sklearn. "
            f"exact={ap_exact}, sklearn={ap_sklearn}, diff={base_diff}"
        )
    )

    # --------------------------------------------------------------
    # Bootstrap in manageable blocks
    # --------------------------------------------------------------
    boot = np.empty(
        N_BOOT,
        dtype=np.float64
    )

    for b0 in range(0, N_BOOT, BLOCK):

        b1 = min(b0 + BLOCK, N_BOOT)

        wb = W[:, b0:b1].astype(
            np.float64,
            copy=False
        )

        all_enter_b = np.asarray(
            starts_all @ wb
        )

        pos_enter_b = np.asarray(
            starts_pos @ wb
        )

        total_cum_b = np.cumsum(
            all_enter_b,
            axis=0
        )

        pos_cum_b = np.cumsum(
            pos_enter_b,
            axis=0
        )

        pos_total_b = pos_enter_b.sum(
            axis=0
        )

        require(
            np.all(pos_total_b > 0),
            f"{run_id}: bootstrap replicate with zero positive sequence mass."
        )

        precision_b = np.divide(
            pos_cum_b,
            total_cum_b,
            out=np.zeros_like(pos_cum_b),
            where=total_cum_b > 0,
        )

        boot[b0:b1] = (
            np.sum(
                pos_enter_b * precision_b,
                axis=0
            )
            / pos_total_b
        )

    # --------------------------------------------------------------
    # Independent direct sklearn weighted check on replicate 0
    # for selected models. This re-sorts the original predictions and
    # verifies the optimized weighted implementation.
    # --------------------------------------------------------------
    direct_diff = np.nan

    if do_direct_weighted_check:

        sequence_weights = (
            W[ld, 0]
            .astype(np.float64)
        )

        direct = float(
            average_precision_score(
                y,
                probs,
                sample_weight=sequence_weights,
            )
        )

        direct_diff = abs(
            direct - boot[0]
        )

        require(
            direct_diff <= 1e-10,
            (
                f"{run_id}: weighted replicate-0 validation failed. "
                f"direct={direct}, optimized={boot[0]}, "
                f"diff={direct_diff}"
            )
        )

    return {
        "bootstrap": boot,
        "original_ap": ap_sklearn,
        "optimized_original_ap": ap_exact,
        "base_diff": base_diff,
        "direct_bootstrap0_diff": direct_diff,
        "n_positive_thresholds": K,
        "starts_all_nnz": int(starts_all.nnz),
        "starts_pos_nnz": int(starts_pos.nnz),
    }


# ======================================================================
# RUN TEN FROZEN MODELS
# ======================================================================

start_time = time.time()

arch_boot = {
    "lstm": [],
    "transformer": [],
}

validation_rows = []

seed_boot = {}

for run_id, arch, seed in run_specs:

    print(
        f"BOOTSTRAP MODEL START: {run_id}",
        flush=True
    )

    # One direct weighted sklearn validation per architecture is enough
    # to independently validate the optimized weighted formulation.
    direct_check = (
        (arch == "lstm" and seed == 42)
        or
        (arch == "transformer" and seed == 42)
    )

    r = bootstrap_ap_for_model(
        run_id,
        do_direct_weighted_check=direct_check
    )

    seed_boot[(arch, seed)] = r["bootstrap"]

    arch_boot[arch].append(
        r["bootstrap"]
    )

    validation_rows.append({
        "run_id": run_id,
        "architecture": arch,
        "model_seed": seed,
        "original_pr_auc": r["original_ap"],
        "optimized_original_pr_auc":
            r["optimized_original_ap"],
        "abs_diff_original":
            r["base_diff"],
        "bootstrap0_direct_weighted_abs_diff":
            r["direct_bootstrap0_diff"],
        "n_positive_thresholds":
            r["n_positive_thresholds"],
        "starts_all_nnz":
            r["starts_all_nnz"],
        "starts_pos_nnz":
            r["starts_pos_nnz"],
    })

    print(
        f"BOOTSTRAP MODEL PASS:  {run_id}",
        flush=True
    )


# ======================================================================
# ARCHITECTURE-LEVEL STATISTIC:
# average five model-seed PR-AUCs INSIDE each bootstrap replicate.
# ======================================================================

lstm_matrix = np.vstack(
    arch_boot["lstm"]
)

tr_matrix = np.vstack(
    arch_boot["transformer"]
)

require(
    lstm_matrix.shape == (5, N_BOOT),
    "LSTM bootstrap matrix shape mismatch."
)

require(
    tr_matrix.shape == (5, N_BOOT),
    "Transformer bootstrap matrix shape mismatch."
)

lstm_mean = lstm_matrix.mean(axis=0)
tr_mean = tr_matrix.mean(axis=0)
paired_diff = lstm_mean - tr_mean


# ======================================================================
# OBSERVED SPLIT MEANS MUST REPRODUCE GATE 7A
# ======================================================================

observed_lstm = np.mean(
    [
        validation_rows[i]["original_pr_auc"]
        for i in range(5)
    ]
)

observed_tr = np.mean(
    [
        validation_rows[i]["original_pr_auc"]
        for i in range(5, 10)
    ]
)

frozen_lstm = float(
    protocol[
        "selected_split_lstm_mean_pr_auc"
    ]
)

frozen_tr = float(
    protocol[
        "selected_split_transformer_mean_pr_auc"
    ]
)

require(
    abs(observed_lstm - frozen_lstm) <= 1e-12,
    "Observed LSTM split mean does not reproduce Gate 7A."
)

require(
    abs(observed_tr - frozen_tr) <= 1e-12,
    "Observed Transformer split mean does not reproduce Gate 7A."
)


# ======================================================================
# PERCENTILE CIs
# ======================================================================

def percentile_ci(x):
    lo, hi = np.percentile(
        x,
        [2.5, 97.5]
    )
    return float(lo), float(hi)


lstm_lo, lstm_hi = percentile_ci(
    lstm_mean
)

tr_lo, tr_hi = percentile_ci(
    tr_mean
)

diff_lo, diff_hi = percentile_ci(
    paired_diff
)

intervals_overlap = (
    max(lstm_lo, tr_lo)
    <= min(lstm_hi, tr_hi)
)


# ======================================================================
# SAVE EVIDENCE
# ======================================================================

replicates = pd.DataFrame({
    "bootstrap_replicate":
        np.arange(1, N_BOOT + 1),

    "lstm_mean_pr_auc":
        lstm_mean,

    "transformer_mean_pr_auc":
        tr_mean,

    "lstm_minus_transformer":
        paired_diff,
})

for seed in MODEL_SEEDS:
    replicates[
        f"lstm_seed_{seed}_pr_auc"
    ] = seed_boot[("lstm", seed)]

for seed in MODEL_SEEDS:
    replicates[
        f"transformer_seed_{seed}_pr_auc"
    ] = seed_boot[("transformer", seed)]


rep_path = (
    REPAIR
    / "E5_bootstrap_2000_replicates.csv"
)

replicates.to_csv(
    rep_path,
    index=False
)


validation_df = pd.DataFrame(
    validation_rows
)

validation_path = (
    REPAIR
    / "E5_bootstrap_engine_validation.csv"
)

validation_df.to_csv(
    validation_path,
    index=False
)


summary = {
    "selected_split_seed":
        SPLIT_SEED,

    "best_split_selection_rule":
        protocol["best_split_definition"],

    "assigned_test_drives":
        int(D),

    "sequence_contributing_test_drives":
        int(n_contributing),

    "zero_sequence_assigned_test_drives":
        int(n_zero_sequence),

    "test_sequences":
        int(len(ref_y)),

    "test_positive_sequences":
        int(ref_y.sum()),

    "bootstrap_resampling_unit":
        "assigned unique test drive",

    "bootstrap_resamples":
        N_BOOT,

    "bootstrap_seed":
        BOOTSTRAP_SEED,

    "model_seeds":
        MODEL_SEEDS,

    "lstm_observed_split_mean_pr_auc":
        float(observed_lstm),

    "lstm_bootstrap_ci_95_percentile": [
        lstm_lo,
        lstm_hi
    ],

    "transformer_observed_split_mean_pr_auc":
        float(observed_tr),

    "transformer_bootstrap_ci_95_percentile": [
        tr_lo,
        tr_hi
    ],

    "bootstrap_intervals_overlap":
        bool(intervals_overlap),

    "paired_difference_observed":
        float(observed_lstm - observed_tr),

    "paired_difference_bootstrap_ci_95_percentile": [
        diff_lo,
        diff_hi
    ],

    "primary_e5_10split_inference_changed":
        False,

    "model_retraining":
        False,

    "checkpoint_reselection":
        False,

    "threshold_reselection":
        False,

    "split_regeneration":
        False,

    "test_metric_based_rerun":
        False,
}


summary_json = (
    REPAIR
    / "E5_bootstrap_summary.json"
)

summary_json.write_text(
    json.dumps(
        summary,
        indent=2
    )
)


summary_csv = (
    REPAIR
    / "E5_bootstrap_summary.csv"
)

pd.DataFrame([
    {
        "architecture": "lstm",
        "split_seed": SPLIT_SEED,
        "observed_pr_auc":
            observed_lstm,
        "bootstrap_ci_lower":
            lstm_lo,
        "bootstrap_ci_upper":
            lstm_hi,
        "n_bootstrap":
            N_BOOT,
        "assigned_test_drives":
            D,
        "sequence_contributing_test_drives":
            n_contributing,
        "n_test_positive_sequences":
            int(ref_y.sum()),
    },
    {
        "architecture": "transformer",
        "split_seed": SPLIT_SEED,
        "observed_pr_auc":
            observed_tr,
        "bootstrap_ci_lower":
            tr_lo,
        "bootstrap_ci_upper":
            tr_hi,
        "n_bootstrap":
            N_BOOT,
        "assigned_test_drives":
            D,
        "sequence_contributing_test_drives":
            n_contributing,
        "n_test_positive_sequences":
            int(ref_y.sum()),
    },
]).to_csv(
    summary_csv,
    index=False
)


elapsed = time.time() - start_time


# ======================================================================
# REPORT
# ======================================================================

print()
print("=" * 78)
print("E5 GATE 7C — DRIVE-LEVEL BOOTSTRAP COMPLETE")
print("=" * 78)

print("\nSampling frame")
print("Assigned test drives:", D)
print(
    "Sequence-contributing test drives:",
    n_contributing
)
print(
    "Zero-sequence assigned drives:",
    n_zero_sequence
)
print("Test sequences:", len(ref_y))
print("Positive sequences:", int(ref_y.sum()))

print("\nBootstrap")
print("Replicates:", N_BOOT)
print("Seed:", BOOTSTRAP_SEED)
print("Resampling unit: assigned unique test drive")
print("Five model seeds averaged inside each replicate: YES")

print("\nLSTM")
print("Observed split mean PR-AUC:", observed_lstm)
print(
    "Bootstrap 95% percentile CI:",
    (lstm_lo, lstm_hi)
)

print("\nTransformer")
print("Observed split mean PR-AUC:", observed_tr)
print(
    "Bootstrap 95% percentile CI:",
    (tr_lo, tr_hi)
)

print("\nCI overlap:", intervals_overlap)

print("\nLSTM - Transformer")
print(
    "Observed difference:",
    observed_lstm - observed_tr
)
print(
    "Bootstrap 95% percentile CI:",
    (diff_lo, diff_hi)
)

print("\nOptimized AP validation")
print(
    "Maximum original-AP reproduction difference:",
    validation_df[
        "abs_diff_original"
    ].max()
)

direct = validation_df[
    "bootstrap0_direct_weighted_abs_diff"
].dropna()

print(
    "Maximum direct weighted-bootstrap check difference:",
    direct.max()
)

print("\nFiles")
for p in [
    clarification,
    weights_path,
    validation_path,
    rep_path,
    summary_csv,
    summary_json,
]:
    print(
        sha(p),
        p
    )

print("\nElapsed minutes:", elapsed / 60)

print("\nPrimary 10-split E5 inference changed: NO")
print("Retraining performed: NO")
print("Checkpoint reselection: NO")
print("Threshold reselection: NO")
print("Split regeneration: NO")
print("Metric-based rerun: NO")

print("\nGATE 7C STATUS: PASS")
