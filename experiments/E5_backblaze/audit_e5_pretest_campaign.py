#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import math
import sys

import pandas as pd


ROOT = Path.cwd()

MANIFEST = ROOT / "e5_protocol" / "E5_100run_manifest.csv"
HARNESS = ROOT / "run_e5_production_trainval.py"
LAUNCHER = ROOT / "launch_e5_trainval_2gpu.py"

RUN_ROOT = ROOT / "e5_training" / "runs"
OUT_ROOT = ROOT / "e5_training" / "pretest_audit"

OUT_ROOT.mkdir(parents=True, exist_ok=True)


EXPECTED = {
    "manifest": "596ecb4bfb0f839957eece208b657b0d20ab973f60bc49a962c9d2a771e3ad00",
    "harness": "8f32478fcb94ede913fb761329572e7e308fe1cc26c0949570f327cb8ad1eec2",
    "launcher": "1ca0a61a19378f74013419b4f8d838003134b680a5f304e30c5b458630b4ee30",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def finite(x):
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def first_present(obj, keys, required=True):
    for k in keys:
        if k in obj:
            return obj[k], k
    if required:
        raise KeyError(
            f"None of these fields found: {keys}. "
            f"Available keys: {sorted(obj.keys())}"
        )
    return None, None


print("=" * 80)
print("E5 GATE 5E — INDEPENDENT PRE-TEST CAMPAIGN AUDIT")
print("=" * 80)
print("TEST LABELS / TEST METRICS: FORBIDDEN")
print()


# ----------------------------------------------------------------------
# 1. Frozen executable provenance
# ----------------------------------------------------------------------

manifest_sha = sha256(MANIFEST)
harness_sha = sha256(HARNESS)
launcher_sha = sha256(LAUNCHER)

print("Frozen provenance:")
print(" Manifest :", manifest_sha)
print(" Harness  :", harness_sha)
print(" Launcher :", launcher_sha)
print()

require(manifest_sha == EXPECTED["manifest"], "Manifest hash mismatch.")
require(harness_sha == EXPECTED["harness"], "Harness hash mismatch.")
require(launcher_sha == EXPECTED["launcher"], "Launcher hash mismatch.")


# ----------------------------------------------------------------------
# 2. Manifest integrity
# ----------------------------------------------------------------------

manifest = pd.read_csv(MANIFEST)

require(len(manifest) == 100, f"Expected 100 manifest rows, got {len(manifest)}")
require("run_id" in manifest.columns, "Manifest missing run_id")

run_ids = manifest["run_id"].astype(str).tolist()

require(len(set(run_ids)) == 100, "Duplicate run_id in manifest.")

expected_split_seeds = set(range(100, 110))
expected_model_seeds = set(range(42, 47))

if "split_seed" in manifest.columns:
    require(
        set(manifest["split_seed"].astype(int)) == expected_split_seeds,
        "Manifest split seeds are not exactly 100–109."
    )

if "model_seed" in manifest.columns:
    require(
        set(manifest["model_seed"].astype(int)) == expected_model_seeds,
        "Manifest model seeds are not exactly 42–46."
    )


# ----------------------------------------------------------------------
# 3. Discover production result files
# ----------------------------------------------------------------------

result_files = sorted(
    p for p in RUN_ROOT.glob("*/trainval_result.json")
    if "SMOKE" not in p.parent.name
)

found_ids = [p.parent.name for p in result_files]

require(
    len(result_files) == 100,
    f"Expected 100 production result JSONs, found {len(result_files)}"
)

require(
    set(found_ids) == set(run_ids),
    "Production result run IDs do not exactly match frozen manifest."
)

require(
    len(found_ids) == len(set(found_ids)),
    "Duplicate production result run directories detected."
)


# ----------------------------------------------------------------------
# 4. Audit every production result and checkpoint
# ----------------------------------------------------------------------

records = []
failures = []

for run_id in run_ids:

    run_dir = RUN_ROOT / run_id
    result_path = run_dir / "trainval_result.json"
    checkpoint_path = run_dir / "selected_checkpoint.pt"

    row = {
        "run_id": run_id,
        "audit_status": "PASS",
    }

    try:
        require(result_path.exists(), f"{run_id}: missing result JSON")
        require(checkpoint_path.exists(), f"{run_id}: missing checkpoint")

        with result_path.open("r", encoding="utf-8") as f:
            obj = json.load(f)

        # Core identity
        require(
            obj.get("run_id") == run_id,
            f"{run_id}: result run_id mismatch"
        )

        require(
            obj.get("mode") == "production",
            f"{run_id}: mode is not production"
        )

        require(
            obj.get("reportable") is True,
            f"{run_id}: reportable != true"
        )

        # Architecture / config
        arch, arch_key = first_present(
            obj,
            ["architecture", "arch"]
        )

        config, config_key = first_present(
            obj,
            ["config_id", "config"]
        )

        split_seed, split_key = first_present(
            obj,
            ["split_seed"]
        )

        model_seed, model_key = first_present(
            obj,
            ["model_seed", "training_seed"]
        )

        arch_norm = str(arch).lower()

        require(
            arch_norm in {"lstm", "transformer"},
            f"{run_id}: unexpected architecture {arch}"
        )

        expected_config = (
            "LSTM_03" if arch_norm == "lstm" else "TR_12"
        )

        require(
            str(config) == expected_config,
            f"{run_id}: config {config} != {expected_config}"
        )

        require(
            int(split_seed) in expected_split_seeds,
            f"{run_id}: invalid split seed {split_seed}"
        )

        require(
            int(model_seed) in expected_model_seeds,
            f"{run_id}: invalid model seed {model_seed}"
        )

        # Test isolation — accept only explicit False
        test_loader, _ = first_present(
            obj,
            ["test_loader_constructed"]
        )

        test_pred, _ = first_present(
            obj,
            [
                "test_predictions_computed",
                "test_predictions"
            ]
        )

        test_metrics, _ = first_present(
            obj,
            [
                "test_metrics_computed",
                "test_metrics"
            ]
        )

        require(
            test_loader is False,
            f"{run_id}: test_loader_constructed is not False"
        )

        require(
            test_pred is False,
            f"{run_id}: test predictions flag is not False"
        )

        require(
            test_metrics is False,
            f"{run_id}: test metrics flag is not False"
        )

        # Selected epoch
        selected_epoch, selected_epoch_key = first_present(
            obj,
            ["selected_epoch", "best_epoch"]
        )

        require(
            finite(selected_epoch),
            f"{run_id}: selected epoch non-finite"
        )

        selected_epoch = int(selected_epoch)

        require(
            1 <= selected_epoch <= 20,
            f"{run_id}: selected epoch {selected_epoch} outside 1–20"
        )

        # E4 smoothed score
        selected_score, selected_score_key = first_present(
            obj,
            [
                "best_trailing3_score",
                "selected_trailing3_score",
                "selected_checkpoint_score",
                "best_smoothed_val_prauc"
            ]
        )
        
        require(
            finite(selected_score),
            f"{run_id}: selected checkpoint score non-finite"
        )

        # Restored validation PR-AUC
        restored_val, restored_val_key = first_present(
            obj,
            [
                "restored_val_pr_auc",
                "restored_validation_pr_auc",
                "final_val_pr_auc"
            ]
        )

        require(
            finite(restored_val),
            f"{run_id}: restored validation PR-AUC non-finite"
        )

        require(
            0.0 <= float(restored_val) <= 1.0,
            f"{run_id}: invalid restored PR-AUC {restored_val}"
        )

        # Validation-only threshold
        threshold, threshold_key = first_present(
            obj,
            [
                "validation_threshold",
                "threshold",
                "selected_threshold"
            ]
        )

        require(
            finite(threshold),
            f"{run_id}: threshold non-finite"
        )

        threshold = float(threshold)

        require(
            0.05 - 1e-12 <= threshold <= 0.95 + 1e-12,
            f"{run_id}: threshold outside frozen range: {threshold}"
        )

        # Must lie on 0.005-spaced grid
        grid_index = round((threshold - 0.05) / 0.005)
        reconstructed = 0.05 + grid_index * 0.005

        require(
            abs(threshold - reconstructed) <= 1e-9,
            f"{run_id}: threshold {threshold} not on frozen 0.005 grid"
        )

        # Training/validation wall-clock
        seconds, seconds_key = first_present(
            obj,
            [
                "trainval_seconds",
                "train_seconds",
                "elapsed_seconds"
            ]
        )

        require(
            finite(seconds) and float(seconds) > 0,
            f"{run_id}: invalid training duration {seconds}"
        )

        # Checkpoint SHA
        recorded_ckpt_sha, ckpt_sha_key = first_present(
            obj,
            ["checkpoint_sha256"]
        )

        actual_ckpt_sha = sha256(checkpoint_path)

        require(
            actual_ckpt_sha == str(recorded_ckpt_sha),
            f"{run_id}: checkpoint SHA mismatch"
        )

        row.update({
            "architecture": arch_norm,
            "config_id": str(config),
            "split_seed": int(split_seed),
            "model_seed": int(model_seed),
            "selected_epoch": selected_epoch,
            "selected_checkpoint_score": float(selected_score),
            "restored_val_pr_auc": float(restored_val),
            "threshold": threshold,
            "trainval_seconds": float(seconds),
            "checkpoint_sha256": actual_ckpt_sha,
            "result_sha256": sha256(result_path),
            "test_loader_constructed": False,
            "test_predictions_computed": False,
            "test_metrics_computed": False,
        })

    except Exception as e:

        row["audit_status"] = "FAIL"
        row["failure_reason"] = str(e)

        failures.append({
            "run_id": run_id,
            "reason": str(e),
        })

    records.append(row)


audit = pd.DataFrame(records)


# ----------------------------------------------------------------------
# 5. Campaign-wide structural checks
# ----------------------------------------------------------------------

if failures:
    print()
    print("Per-run failures detected:")
    for item in failures:
        print(" ", item["run_id"], ":", item["reason"])

else:

    require(
        (audit["audit_status"] == "PASS").all(),
        "Not all runs passed."
    )

    arch_counts = audit["architecture"].value_counts().to_dict()

    require(
        arch_counts.get("lstm", 0) == 50,
        f"Expected 50 LSTM runs, got {arch_counts.get('lstm', 0)}"
    )

    require(
        arch_counts.get("transformer", 0) == 50,
        f"Expected 50 Transformer runs, got {arch_counts.get('transformer', 0)}"
    )

    combo_counts = (
        audit
        .groupby(["split_seed", "model_seed", "architecture"])
        .size()
    )

    require(
        len(combo_counts) == 100,
        f"Expected 100 unique split/model/arch combinations, got {len(combo_counts)}"
    )

    require(
        (combo_counts == 1).all(),
        "At least one split/model/architecture combination is duplicated."
    )

    per_split = (
        audit
        .groupby(["split_seed", "architecture"])
        .size()
        .unstack(fill_value=0)
    )

    for s in range(100, 110):
        require(
            per_split.loc[s, "lstm"] == 5,
            f"Split {s}: expected 5 LSTM runs"
        )
        require(
            per_split.loc[s, "transformer"] == 5,
            f"Split {s}: expected 5 Transformer runs"
        )


# ----------------------------------------------------------------------
# 6. Save audit outputs
# ----------------------------------------------------------------------

audit_path = OUT_ROOT / "E5_pretest_run_audit.csv"
audit.to_csv(audit_path, index=False)

if not failures:

    inventory = audit[
        [
            "run_id",
            "architecture",
            "config_id",
            "split_seed",
            "model_seed",
            "selected_epoch",
            "selected_checkpoint_score",
            "restored_val_pr_auc",
            "threshold",
            "trainval_seconds",
            "checkpoint_sha256",
            "result_sha256",
        ]
    ].copy()

    inventory_path = OUT_ROOT / "E5_pretest_inventory.csv"
    inventory.to_csv(inventory_path, index=False)


    summary = {
        "planned_runs": 100,
        "audited_runs": 100,
        "passed_runs": 100,
        "failed_runs": 0,
        "lstm_runs": 50,
        "transformer_runs": 50,
        "split_seeds": list(range(100, 110)),
        "model_seeds": list(range(42, 47)),
        "test_loader_constructed_runs": 0,
        "test_prediction_runs": 0,
        "test_metric_runs": 0,
        "manifest_sha256": manifest_sha,
        "harness_sha256": harness_sha,
        "launcher_sha256": launcher_sha,
        "audit_csv_sha256": sha256(audit_path),
        "inventory_csv_sha256": sha256(inventory_path),
        "test_set_status": "LOCKED",
    }

    summary_path = OUT_ROOT / "E5_pretest_audit_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )


    freeze_text = f"""E5 PRE-TEST FREEZE
==================

Status: PASS

Production train/validation runs: 100 / 100
LSTM runs: 50
Transformer runs: 50

Split seeds:
100,101,102,103,104,105,106,107,108,109

Model seeds:
42,43,44,45,46

Selected configurations:
LSTM = LSTM_03
Transformer = TR_12

Checkpoint selection:
Frozen E4 trailing 3-epoch mean validation PR-AUC rule.

Threshold selection:
Validation-only F1 grid, 0.05 to 0.95 inclusive, step 0.005.

Test access before this freeze:
Test loader constructed = NO
Test predictions computed = NO
Test metrics computed = NO

Frozen manifest SHA256:
{manifest_sha}

Frozen production harness SHA256:
{harness_sha}

Frozen launcher SHA256:
{launcher_sha}

Pre-test run audit SHA256:
{sha256(audit_path)}

Pre-test inventory SHA256:
{sha256(inventory_path)}

TEST SET STATUS:
LOCKED AT TIME OF THIS FREEZE.

No test result was used to select configuration, checkpoint,
threshold, preprocessing, split, training seed, rerun eligibility,
or any other modelling decision.
"""

    freeze_path = OUT_ROOT / "E5_pretest_freeze.txt"

    freeze_path.write_text(
        freeze_text,
        encoding="utf-8"
    )


    print()
    print("=" * 80)
    print("CAMPAIGN AUDIT SUMMARY")
    print("=" * 80)

    print("Audited production runs : 100")
    print("Passed                  : 100")
    print("Failed                  : 0")
    print("LSTM                    : 50")
    print("Transformer             : 50")
    print("Split seeds             : 100–109")
    print("Model seeds             : 42–46")
    print("Test loader constructed : 0 / 100")
    print("Test predictions        : 0 / 100")
    print("Test metrics            : 0 / 100")

    print()
    print("Audit CSV SHA256:")
    print(sha256(audit_path))

    print("Inventory CSV SHA256:")
    print(sha256(inventory_path))

    print("Pre-test freeze SHA256:")
    print(sha256(freeze_path))

    print()
    print("TEST SET STATUS: LOCKED")
    print("E5 GATE 5E: PASS")

else:

    print()
    print("=" * 80)
    print("E5 GATE 5E: FAIL")
    print("=" * 80)
    print("Do NOT perform test evaluation.")
    print("Inspect:")
    print(audit_path)
    sys.exit(1)
