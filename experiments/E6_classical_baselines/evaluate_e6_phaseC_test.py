from pathlib import Path
import argparse
import hashlib
import json
import math
import pickle
import time

import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)


ROOT = Path.home() / "FLCODES" / "anchor-1"
E6 = ROOT / "E6_classical_baselines"

PHASEB = E6 / "E6_phaseB_global_test_unlock_freeze.json"

EXPECTED_PHASEB_SHA256 = (
    "e68139d21bd7cbc4e84883491165c1bcc"
    "305e82c4a78be8078ac7b3cf1d9c494"
)

WIDTH = 161
SEEDS = tuple(range(100, 110))


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha256(path, block=16 * 1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)

    return h.hexdigest()


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    ap.add_argument(
        "--model",
        choices=["rf", "xgb"],
        required=True,
    )

    args = ap.parse_args()

    seed = args.seed
    method = args.model

    require(
        seed in SEEDS,
        "Seed must be 100-109."
    )

    # ----------------------------------------------------------
    # PHASE-B AUTHORIZATION
    # ----------------------------------------------------------

    require(
        PHASEB.exists(),
        "Missing Phase-B global freeze."
    )

    actual_phaseb_sha = sha256(PHASEB)

    require(
        actual_phaseb_sha == EXPECTED_PHASEB_SHA256,
        "Phase-B freeze SHA256 mismatch."
    )

    freeze = json.loads(
        PHASEB.read_text(encoding="utf-8")
    )

    require(
        freeze.get("status")
        == "FROZEN_TEST_UNLOCK_AUTHORIZED",
        "Phase-B status does not authorize test evaluation."
    )

    require(
        freeze.get("scientific_protocol_changed") is False,
        "Phase-B reports protocol change."
    )

    # ----------------------------------------------------------
    # SELECT EXACT MODEL FROM IMMUTABLE PHASE-B MANIFEST
    # ----------------------------------------------------------

    manifest = freeze.get("manifest")

    require(
        isinstance(manifest, list)
        and len(manifest) == 20,
        "Phase-B manifest must contain exactly 20 entries."
    )

    manifest_matches = [
        entry
        for entry in manifest
        if (
            entry.get("split_seed") == seed
            and entry.get("model") == method
        )
    ]

    require(
        len(manifest_matches) == 1,
        (
            "Expected exactly one Phase-B manifest entry "
            f"for seed={seed}, model={method}."
        )
    )

    frozen_entry = manifest_matches[0]

    require(
        frozen_entry.get("status")
        == "TRAINED_VALIDATION_THRESHOLD_FROZEN",
        "Selected Phase-B manifest entry is not frozen."
    )

    require(
        frozen_entry.get("test_features_accessed") is False,
        "Phase-B manifest reports pre-unlock test-feature access."
    )

    require(
        frozen_entry.get("test_predictions_generated") is False,
        "Phase-B manifest reports pre-unlock test prediction."
    )

    require(
        frozen_entry.get("test_metrics_computed") is False,
        "Phase-B manifest reports pre-unlock test metrics."
    )

    # ----------------------------------------------------------
    # PHASE-A FROZEN MODEL / THRESHOLD
    # ----------------------------------------------------------

    A = (
        E6
        / "phaseA"
        / f"split_{seed}"
        / method
    )

    run_path = A / "phaseA_run.json"
    model_path = A / "model.pkl"
    threshold_path = A / "validation_threshold.json"

    for p in [
        run_path,
        model_path,
        threshold_path,
    ]:
        require(
            p.exists(),
            f"Missing frozen Phase-A artifact: {p}"
        )

    run = json.loads(
        run_path.read_text(encoding="utf-8")
    )

    require(
        run.get("status")
        == "TRAINED_VALIDATION_THRESHOLD_FROZEN",
        "Phase-A run is not frozen."
    )

    require(
        run.get("test_features_accessed") is False,
        "Phase-A reports prior test-feature access."
    )

    require(
        run.get("test_predictions_generated") is False,
        "Phase-A reports prior test prediction."
    )

    require(
        run.get("test_metrics_computed") is False,
        "Phase-A reports prior test metrics."
    )

    require(
        sha256(model_path)
        == run["model_sha256"],
        "Frozen model SHA256 mismatch."
    )

    require(
        sha256(threshold_path)
        == run["validation_threshold_sha256"],
        "Frozen threshold SHA256 mismatch."
    )

    # The evaluated artifacts must also be the exact artifacts
    # recorded in the immutable global Phase-B freeze.

    require(
        Path(frozen_entry["phaseA_run_file"]) == run_path,
        "Phase-B Phase-A run path mismatch."
    )

    require(
        sha256(run_path)
        == frozen_entry["phaseA_run_sha256"],
        "Phase-A run SHA does not match Phase-B manifest."
    )

    require(
        Path(
            frozen_entry["artifacts"]["model"]["file"]
        ) == model_path,
        "Model path does not match Phase-B manifest."
    )

    require(
        sha256(model_path)
        == frozen_entry["artifacts"]["model"]["sha256"],
        "Model SHA does not match Phase-B manifest."
    )

    require(
        model_path.stat().st_size
        == int(
            frozen_entry["artifacts"]["model"]["bytes"]
        ),
        "Model byte count does not match Phase-B manifest."
    )

    require(
        Path(
            frozen_entry["artifacts"]
            ["validation_threshold"]["file"]
        ) == threshold_path,
        "Threshold path does not match Phase-B manifest."
    )

    require(
        sha256(threshold_path)
        == frozen_entry["artifacts"]
        ["validation_threshold"]["sha256"],
        "Threshold SHA does not match Phase-B manifest."
    )

    require(
        threshold_path.stat().st_size
        == int(
            frozen_entry["artifacts"]
            ["validation_threshold"]["bytes"]
        ),
        "Threshold byte count does not match Phase-B manifest."
    )

    threshold_record = json.loads(
        threshold_path.read_text(encoding="utf-8")
    )

    threshold = float(
        threshold_record["threshold"]
    )

    require(
        0.05 - 1e-12
        <= threshold
        <= 0.95 + 1e-12,
        "Frozen validation threshold outside allowed range."
    )

    grid_index = round(
        (threshold - 0.05) / 0.005
    )

    require(
        abs(
            threshold
            - (0.05 + grid_index * 0.005)
        ) <= 1e-9,
        "Frozen validation threshold is not on 0.005 grid."
    )

    # ----------------------------------------------------------
    # PHASE-C MATERIALIZED TEST ARTIFACTS
    # ----------------------------------------------------------

    C = (
        E6
        / "phaseC_materialized"
        / f"split_{seed}"
    )

    metadata_path = (
        C / "phaseC_test_materialization_metadata.json"
    )

    require(
        metadata_path.exists(),
        "Missing Phase-C materialization metadata."
    )

    meta = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    require(
        meta.get("status")
        == "TEST_FEATURES_MATERIALIZED_NO_PREDICTIONS",
        "Unexpected Phase-C materialization status."
    )

    for key in [
        "model_training_performed",
        "threshold_selection_performed",
        "test_predictions_generated",
        "test_metrics_computed",
        "scientific_protocol_changed",
    ]:
        require(
            meta.get(key) is False,
            f"Unsafe materialization metadata flag: {key}"
        )

    # Use metadata as the authoritative materialization manifest.
    test_X_path = C / "test_X.f32"
    test_y_path = C / "test_y.npy"
    test_idx_path = C / "test_sequence_indices.npy"

    for p in [
        test_X_path,
        test_y_path,
        test_idx_path,
    ]:
        require(
            p.exists(),
            f"Missing Phase-C test artifact: {p}"
        )

    # Re-hash the actual held-out artifacts immediately before inference.
    require(
        sha256(test_X_path)
        == meta["feature_file_sha256"],
        "TEST feature SHA256 mismatch."
    )

    require(
        sha256(test_y_path)
        == meta["label_file_sha256"],
        "TEST label SHA256 mismatch."
    )

    require(
        sha256(test_idx_path)
        == meta["sequence_index_sha256"],
        "TEST sequence-index SHA256 mismatch."
    )

    n = int(meta["n_sequences"])

    require(
        n > 0,
        "Invalid test row count."
    )

    require(
        int(meta["feature_width"]) == WIDTH,
        "Frozen Phase-C feature width mismatch."
    )

    require(
        meta["dtype"] == "float32",
        "Frozen Phase-C feature dtype mismatch."
    )

    require(
        meta["partition"] == "test",
        "Frozen Phase-C partition is not TEST."
    )

    require(
        int(meta["split_seed"]) == seed,
        "Phase-C materialization split seed mismatch."
    )

    require(
        meta["phaseB_freeze_sha256"]
        == actual_phaseb_sha,
        "Phase-C materialization references wrong Phase-B freeze."
    )

    expected_bytes = (
        n
        * WIDTH
        * np.dtype(np.float32).itemsize
    )

    require(
        test_X_path.stat().st_size == expected_bytes,
        "TEST feature byte-count mismatch."
    )

    y = np.load(
        test_y_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    require(
        y.shape == (n,),
        "TEST label shape mismatch."
    )

    require(
        np.all(
            (np.asarray(y) == 0)
            | (np.asarray(y) == 1)
        ),
        "TEST labels are not binary."
    )

    X = np.memmap(
        test_X_path,
        dtype=np.float32,
        mode="r",
        shape=(n, WIDTH),
    )

    # ----------------------------------------------------------
    # OUTPUT — refuse any rerun/overwrite
    # ----------------------------------------------------------

    OUT = (
        E6
        / "phaseC_results"
        / f"split_{seed}"
        / method
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    prob_path = OUT / "test_probabilities.npy"
    result_path = OUT / "test_result.json"

    for p in [
        prob_path,
        result_path,
    ]:
        require(
            not p.exists(),
            f"Refusing overwrite / rerun: {p}"
        )

    # ----------------------------------------------------------
    # LOAD FROZEN MODEL
    # ----------------------------------------------------------

    print("=" * 78)
    print("E6 PHASE C — HELD-OUT TEST EVALUATION")
    print("=" * 78)
    print("Split seed                  :", seed)
    print("Model                       :", method)
    print("Test rows                   :", n)
    print("Frozen threshold            :", threshold)
    print("Phase-B authorization       : PASS")
    print("Model SHA256                :", sha256(model_path))
    print("Threshold SHA256            :", sha256(threshold_path))
    print("Test feature integrity      : PASS")
    print()
    print("Loading frozen model...")

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # ----------------------------------------------------------
    # ONE HELD-OUT INFERENCE
    # ----------------------------------------------------------

    print("Generating held-out probabilities...")

    start = time.perf_counter()

    probs = model.predict_proba(
        X
    )[:, 1].astype(np.float32)

    prediction_seconds = (
        time.perf_counter() - start
    )

    require(
        probs.shape == (n,),
        "Test probability shape mismatch."
    )

    require(
        np.isfinite(probs).all(),
        "Non-finite test probabilities."
    )

    require(
        np.all(
            (probs >= 0.0)
            & (probs <= 1.0)
        ),
        "Test probabilities outside [0,1]."
    )

    # Save the single frozen prediction vector before metric calculation.
    np.save(
        prob_path,
        probs,
        allow_pickle=False,
    )

    prob_sha = sha256(prob_path)

    # ----------------------------------------------------------
    # FROZEN THRESHOLD + FROZEN METRIC DEFINITIONS
    # ----------------------------------------------------------

    labels = np.asarray(y)

    pred = (
        probs >= threshold
    ).astype(np.int8)

    metrics = {
        "pr_auc": float(
            average_precision_score(
                labels,
                probs,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                labels,
                probs,
            )
        ),
        "precision": float(
            precision_score(
                labels,
                pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                pred,
                zero_division=0,
            )
        ),
        "accuracy": float(
            accuracy_score(
                labels,
                pred,
            )
        ),
    }

    for name, value in metrics.items():
        require(
            math.isfinite(value),
            f"Non-finite test metric: {name}"
        )

    # ----------------------------------------------------------
    # IMMUTABLE RESULT RECORD
    # ----------------------------------------------------------

    result = {
        "phase": "E6_Phase_C",
        "status": "HELDOUT_TEST_EVALUATED_FROZEN",
        "split_seed": seed,
        "method": method,

        "test_rows": n,
        "test_positive": int(np.sum(labels)),
        "test_prevalence": float(np.mean(labels)),

        "threshold": threshold,
        "threshold_source": "validation_only_frozen_phaseA",
        "threshold_operator": ">=",
        "threshold_reselected_on_test": False,

        "metrics": metrics,

        "prediction_seconds": float(
            prediction_seconds
        ),

        "phaseB_freeze_file": str(PHASEB),
        "phaseB_freeze_sha256":
            actual_phaseb_sha,

        "phaseA_run_file": str(run_path),
        "phaseA_run_sha256":
            sha256(run_path),

        "model_file": str(model_path),
        "model_sha256":
            sha256(model_path),

        "validation_threshold_file":
            str(threshold_path),
        "validation_threshold_sha256":
            sha256(threshold_path),

        "test_materialization_metadata_file":
            str(metadata_path),
        "test_materialization_metadata_sha256":
            sha256(metadata_path),

        "test_feature_file":
            str(test_X_path),
        "test_feature_sha256":
            sha256(test_X_path),

        "test_label_file":
            str(test_y_path),
        "test_label_sha256":
            sha256(test_y_path),

        "test_sequence_index_file":
            str(test_idx_path),
        "test_sequence_index_sha256":
            sha256(test_idx_path),

        "test_probability_file":
            str(prob_path),
        "test_probability_sha256":
            prob_sha,

        "model_refit_after_test_unlock": False,
        "threshold_changed_after_test_unlock": False,
        "metric_driven_rerun": False,
        "split_dropped": False,
        "scientific_protocol_changed": False,
    }

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ----------------------------------------------------------
    # FINAL REPORT
    # ----------------------------------------------------------

    print()
    print("=" * 78)
    print("PHASE-C HELD-OUT TEST EVALUATION: PASS")
    print("=" * 78)

    print("Split seed       :", seed)
    print("Model            :", method)
    print("Threshold        :", threshold)

    for k in [
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]:
        print(
            f"{k:16s}: "
            f"{metrics[k]:.10f}"
        )

    print(
        "Prediction time  :",
        f"{prediction_seconds:.2f} s"
    )

    print(
        "Probability SHA  :",
        prob_sha
    )

    print(
        "Result SHA       :",
        sha256(result_path)
    )

    print()
    print("Model refit after unlock      : NO")
    print("Threshold reselection on test : NO")
    print("Metric-driven rerun           : NO")
    print("Scientific protocol changed   : NO")


if __name__ == "__main__":
    main()
