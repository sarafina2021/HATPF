#!/usr/bin/env python3

from pathlib import Path
import subprocess
import hashlib
import json
import pandas as pd
import sys
import threading
import queue
import time

ROOT = Path(__file__).resolve().parent

MANIFEST = ROOT / "e5_protocol" / "E5_100run_manifest.csv"
EVALUATOR = ROOT / "evaluate_e5_heldout_test.py"
OUT_ROOT = ROOT / "e5_test_evaluation" / "runs"

EXPECTED_EVALUATOR_SHA256 = (
    "eeab32f04d6d5f90981a3ca6cc3239f13f4082e58c1c71ce6712e36e01f8252b"
)

EXPECTED_MANIFEST_SHA256 = (
    "596ecb4bfb0f839957eece208b657b0d20ab973f60bc49a962c9d2a771e3ad00"
)

GPUS = ["cuda:0", "cuda:1"]


def sha256(path, chunk=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def validate_completed_run(run_id):
    p = OUT_ROOT / run_id / "test_result.json"

    if not p.exists():
        return False

    try:
        obj = json.loads(p.read_text())
    except Exception:
        return False

    required = [
        "run_id",
        "architecture",
        "config_id",
        "split_seed",
        "model_seed",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "n_test_failed_drives",
        "n_test_positive_sequences",
        "evaluation_only",
        "test_used_for_training",
        "test_used_for_checkpoint_selection",
        "test_used_for_threshold_selection",
        "test_used_for_preprocessing_fit",
        "test_used_for_rerun_selection",
    ]

    if any(k not in obj for k in required):
        return False

    if obj["run_id"] != run_id:
        return False

    if obj["evaluation_only"] is not True:
        return False

    forbidden = [
        obj["test_used_for_training"],
        obj["test_used_for_checkpoint_selection"],
        obj["test_used_for_threshold_selection"],
        obj["test_used_for_preprocessing_fit"],
        obj["test_used_for_rerun_selection"],
    ]

    if any(forbidden):
        return False

    return True


def main():
    print("=" * 78)
    print("E5 HELD-OUT TEST LAUNCHER")
    print("=" * 78)

    if sha256(EVALUATOR) != EXPECTED_EVALUATOR_SHA256:
        raise SystemExit("ERROR: evaluator hash mismatch")

    if sha256(MANIFEST) != EXPECTED_MANIFEST_SHA256:
        raise SystemExit("ERROR: manifest hash mismatch")

    df = pd.read_csv(MANIFEST)

    if len(df) != 100:
        raise SystemExit(f"ERROR: expected 100 runs, found {len(df)}")

    run_ids = df["run_id"].astype(str).tolist()

    if len(set(run_ids)) != 100:
        raise SystemExit("ERROR: duplicate run IDs in manifest")

    completed = [r for r in run_ids if validate_completed_run(r)]
    pending = [r for r in run_ids if r not in completed]

    print("Evaluator SHA256:", EXPECTED_EVALUATOR_SHA256)
    print("Manifest SHA256:", EXPECTED_MANIFEST_SHA256)
    print("Planned runs:", len(run_ids))
    print("Valid completed runs:", len(completed))
    print("Pending runs:", len(pending))
    print("GPUs:", GPUS)
    print("Metric-based rerun logic: FORBIDDEN")
    print()

    q = queue.Queue()

    for r in pending:
        q.put(r)

    failures = []
    lock = threading.Lock()
    stop_event = threading.Event()

    log_dir = ROOT / "e5_test_evaluation" / "launcher_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    def worker(device):
        while not stop_event.is_set():
            try:
                run_id = q.get_nowait()
            except queue.Empty:
                return

            print(f"[{device}] START {run_id}", flush=True)

            log_path = log_dir / f"{run_id}.log"

            cmd = [
                sys.executable,
                str(EVALUATOR),
                "--run-id",
                run_id,
                "--device",
                device,
            ]

            t0 = time.time()

            with open(log_path, "w") as log:
                proc = subprocess.run(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

            elapsed = time.time() - t0

            if proc.returncode != 0:
                with lock:
                    failures.append(
                        {
                            "run_id": run_id,
                            "device": device,
                            "returncode": proc.returncode,
                            "log": str(log_path),
                        }
                    )

                print(
                    f"[{device}] FAIL {run_id} "
                    f"returncode={proc.returncode}",
                    flush=True,
                )

                stop_event.set()
                q.task_done()
                return

            if not validate_completed_run(run_id):
                with lock:
                    failures.append(
                        {
                            "run_id": run_id,
                            "device": device,
                            "returncode": 0,
                            "log": str(log_path),
                            "reason": "invalid result artifact",
                        }
                    )

                print(
                    f"[{device}] FAIL {run_id} "
                    f"invalid result artifact",
                    flush=True,
                )

                stop_event.set()
                q.task_done()
                return

            print(
                f"[{device}] COMPLETE {run_id} "
                f"{elapsed / 60:.2f} min",
                flush=True,
            )

            q.task_done()

    t0 = time.time()

    threads = [
        threading.Thread(target=worker, args=(gpu,), daemon=False)
        for gpu in GPUS
    ]

    for t in threads:
        t.start()

    for t in threads:
        t.join()

    elapsed = time.time() - t0

    final_completed = [r for r in run_ids if validate_completed_run(r)]
    remaining = [r for r in run_ids if r not in final_completed]

    summary = {
        "planned_runs": len(run_ids),
        "valid_completed_runs": len(final_completed),
        "remaining_runs": len(remaining),
        "failures": failures,
        "elapsed_seconds": elapsed,
        "elapsed_hours": elapsed / 3600.0,
        "evaluator_sha256": EXPECTED_EVALUATOR_SHA256,
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "metric_based_rerun_logic": False,
    }

    summary_path = (
        ROOT
        / "e5_test_evaluation"
        / "E5_test_launcher_summary.json"
    )

    summary_path.write_text(json.dumps(summary, indent=2))

    print()
    print("=" * 78)
    print("LAUNCHER SUMMARY")
    print("=" * 78)
    print("Valid completed runs:", len(final_completed))
    print("Remaining runs:", len(remaining))
    print("Failures:", len(failures))
    print("Elapsed hours:", elapsed / 3600.0)
    print("Metric-based rerun logic: NO")
    print("Summary:", summary_path)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
