#!/usr/bin/env python3

from pathlib import Path
import subprocess
import sys
import json
import hashlib
import shutil
import time
from datetime import datetime, timezone

ROOT = Path.home() / "FLCODES" / "anchor-1" / "E6_classical_baselines"
MATERIALIZED = ROOT / "materialized"
PHASEA = ROOT / "phaseA"

SEEDS = list(range(101, 110))
MODELS = ("rf", "xgb")

REQUIRED_MODEL_FILES = (
    "model.pkl",
    "validation_probabilities.npy",
    "validation_threshold.json",
    "phaseA_run.json",
)

# Test-related names that must never appear during Phase A.
FORBIDDEN_PATTERNS = (
    "*test*pred*",
    "*test*metric*",
    "*test*prob*",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run(cmd):
    print("\n" + "=" * 78, flush=True)
    print("RUN:", " ".join(map(str, cmd)), flush=True)
    print("=" * 78, flush=True)

    subprocess.run(
        list(map(str, cmd)),
        cwd=ROOT,
        check=True
    )


def assert_test_sealed():
    hits = []

    for pattern in FORBIDDEN_PATTERNS:
        for p in ROOT.rglob(pattern):
            if p.is_file():
                hits.append(str(p))

    if hits:
        raise RuntimeError(
            "PHASE-A TEST-SEAL VIOLATION:\n" +
            "\n".join(sorted(set(hits)))
        )


def model_complete(seed, model):
    d = PHASEA / f"split_{seed}" / model

    if not d.is_dir():
        return False

    return all(
        (d / name).is_file() and
        (d / name).stat().st_size > 0
        for name in REQUIRED_MODEL_FILES
    )


def verify_model_artifacts(seed, model):
    d = PHASEA / f"split_{seed}" / model

    missing = [
        name for name in REQUIRED_MODEL_FILES
        if not (d / name).is_file()
    ]

    if missing:
        raise RuntimeError(
            f"Split {seed} {model}: missing artifacts: {missing}"
        )

    run_record = d / "phaseA_run.json"

    with run_record.open("r", encoding="utf-8") as f:
        rec = json.load(f)

    # Safety fields written by train_e6_phaseA.py.
    for key in (
        "test_features_accessed",
        "test_predictions_generated",
        "test_metrics_computed",
    ):
        if rec.get(key) is not False:
            raise RuntimeError(
                f"Split {seed} {model}: unsafe run record "
                f"{key}={rec.get(key)!r}"
            )

    hashes = {
        name: sha256(d / name)
        for name in REQUIRED_MODEL_FILES
    }

    return hashes


def materialization_ready(seed):
    d = MATERIALIZED / f"split_{seed}"

    # We deliberately avoid assuming filenames here.
    # Metadata is the authoritative completion indicator.
    metadata = d / "materialization_metadata.json"

    return metadata.is_file()


def materialize(seed):
    # Production materializer was validated/frozen in Gate 1F.
    #
    # IMPORTANT: only TRAIN and VAL.
    # Never pass TEST here.
    run([
        sys.executable,
        "materialize_e6_split.py",
        "--seed", str(seed),
        "--partitions", "train", "val",
    ])


def cleanup_large_features(seed):
    """
    Delete ONLY the two validated disposable engineered feature
    matrices after RF and XGB artifacts have both been verified.

    Retained:
      train_y.npy
      val_y.npy
      train_sequence_indices.npy
      val_sequence_indices.npy
      materialization_metadata.json

    Test-related files are prohibited.
    """
    d = MATERIALIZED / f"split_{seed}"

    if not d.exists():
        return []

    allowed = (
        "train_X.f32",
        "val_X.f32",
    )

    # Refuse cleanup if any test-related file somehow exists.
    for p in d.iterdir():
        if p.is_file() and "test" in p.name.lower():
            raise RuntimeError(
                f"Unexpected test-related materialization: {p}"
            )

    removed = []

    for name in allowed:
        p = d / name

        if not p.is_file():
            raise RuntimeError(
                f"Expected disposable feature matrix missing: {p}"
            )

        size = p.stat().st_size

        # Defensive check: these should be large engineered matrices,
        # not small metadata/control files.
        if size <= 500_000_000:
            raise RuntimeError(
                f"Refusing cleanup of unexpectedly small file: "
                f"{p} ({size} bytes)"
            )

        p.unlink()

        removed.append({
            "path": str(p),
            "bytes": size,
        })

    return removed

def write_checkpoint(seed, hashes, removed):
    d = PHASEA / f"split_{seed}"
    p = d / "split_phaseA_checkpoint.json"

    record = {
        "seed": seed,
        "completed_at_utc": now(),
        "status": "PHASE_A_COMPLETE",
        "rf_artifacts": hashes["rf"],
        "xgb_artifacts": hashes["xgb"],
        "test_accessed": False,
        "test_predictions_generated": False,
        "test_metrics_computed": False,
        "cleanup": removed,
    }

    p.write_text(
        json.dumps(record, indent=2),
        encoding="utf-8"
    )

    print("\nCheckpoint:", p)
    print("Checkpoint SHA256:", sha256(p))


def process_seed(seed):
    print("\n" + "#" * 78)
    print(f"E6 PHASE A | SPLIT {seed}")
    print("#" * 78)

    assert_test_sealed()

    rf_done = model_complete(seed, "rf")
    xgb_done = model_complete(seed, "xgb")

    if rf_done and xgb_done:
        print(
            f"Split {seed}: both models already exist; "
            "verifying rather than retraining."
        )

        hashes = {
            m: verify_model_artifacts(seed, m)
            for m in MODELS
        }

        removed = cleanup_large_features(seed)
        write_checkpoint(seed, hashes, removed)
        return

    if not materialization_ready(seed):
        materialize(seed)

    assert_test_sealed()

    if not model_complete(seed, "rf"):
        run([
            sys.executable,
            "train_e6_phaseA.py",
            "--seed", str(seed),
            "--model", "rf",
        ])

    rf_hashes = verify_model_artifacts(seed, "rf")
    assert_test_sealed()

    if not model_complete(seed, "xgb"):
        run([
            sys.executable,
            "train_e6_phaseA.py",
            "--seed", str(seed),
            "--model", "xgb",
        ])

    xgb_hashes = verify_model_artifacts(seed, "xgb")
    assert_test_sealed()

    hashes = {
        "rf": rf_hashes,
        "xgb": xgb_hashes,
    }

    removed = cleanup_large_features(seed)

    write_checkpoint(seed, hashes, removed)

    print(
        f"\nSPLIT {seed}: PHASE A COMPLETE / VERIFIED / TEST SEALED"
    )


def main():
    print("=" * 78)
    print("E6 PHASE A — REMAINING SPLITS 101–109")
    print("=" * 78)
    print("Test evaluation: PROHIBITED")
    print("Scientific configuration changes: PROHIBITED")
    print("Checkpoint/resume: ENABLED")
    print()

    assert_test_sealed()

    for seed in SEEDS:
        process_seed(seed)

    assert_test_sealed()

    print("\n" + "=" * 78)
    print("ALL REQUESTED PHASE-A SPLITS COMPLETED")
    print("=" * 78)
    print("Splits processed: 101–109")
    print("Test remains sealed: YES")
    print()
    print(
        "DO NOT RUN TEST EVALUATION. "
        "Phase-B global freeze must be created first."
    )


if __name__ == "__main__":
    main()
