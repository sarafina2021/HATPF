#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json
import queue
import subprocess
import threading
import time

import pandas as pd


ROOT = Path.cwd()

MANIFEST = (
    ROOT
    / "e5_protocol"
    / "E5_100run_manifest.csv"
)

HARNESS = (
    ROOT
    / "run_e5_production_trainval.py"
)

RUN_ROOT = (
    ROOT
    / "e5_training"
    / "runs"
)

LOG_ROOT = (
    ROOT
    / "e5_training"
    / "logs"
)

STATUS_ROOT = (
    ROOT
    / "e5_training"
    / "launcher"
)

LOG_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

STATUS_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


EXPECTED_MANIFEST_SHA = (
    "596ecb4bfb0f839957eece208b657b0d20ab973f60bc49a962c9d2a771e3ad00"
)

EXPECTED_HARNESS_SHA = (
    "8f32478fcb94ede913fb761329572e7e308fe1cc26c0949570f327cb8ad1eec2"
)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def production_paths(run_id):
    run_dir = RUN_ROOT / run_id

    return (
        run_dir / "selected_checkpoint.pt",
        run_dir / "trainval_result.json",
    )


def validate_existing_completion(run_id):
    checkpoint, result = production_paths(
        run_id
    )

    if not (
        checkpoint.exists()
        and result.exists()
    ):
        return False

    try:
        obj = json.loads(
            result.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        return False

    if obj.get("run_id") != run_id:
        return False

    if obj.get("mode") != "production":
        return False

    if obj.get("reportable") is not True:
        return False

    if obj.get(
        "test_loader_constructed"
    ) is not False:
        return False

    if obj.get(
        "test_predictions_computed"
    ) is not False:
        return False

    if obj.get(
        "test_metrics_computed"
    ) is not False:
        return False

    expected_checkpoint_sha = obj.get(
        "checkpoint_sha256"
    )

    if not expected_checkpoint_sha:
        return False

    if sha256(checkpoint) != expected_checkpoint_sha:
        return False

    return True


def worker(
    gpu,
    jobs,
    failures,
    lock,
):

    while True:

        if failures:
            return

        try:
            run_id = jobs.get_nowait()
        except queue.Empty:
            return

        try:

            if validate_existing_completion(
                run_id
            ):

                with lock:
                    print(
                        f"[GPU {gpu}] SKIP valid completed run: "
                        f"{run_id}",
                        flush=True,
                    )

                jobs.task_done()
                continue


            log_path = (
                LOG_ROOT
                / f"{run_id}.log"
            )

            command = [
                "python",
                str(HARNESS),
                "--run-id",
                run_id,
                "--mode",
                "production",
                "--device",
                f"cuda:{gpu}",
            ]

            with lock:
                print(
                    f"[GPU {gpu}] START {run_id}",
                    flush=True,
                )
                print(
                    "  log:",
                    log_path,
                    flush=True,
                )

            start = time.time()

            with log_path.open(
                "w",
                encoding="utf-8",
            ) as log:

                log.write(
                    "COMMAND:\n"
                    + " ".join(command)
                    + "\n\n"
                )

                log.flush()

                proc = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

            elapsed = time.time() - start

            if proc.returncode != 0:

                failure = {
                    "run_id": run_id,
                    "gpu": gpu,
                    "returncode":
                        proc.returncode,
                    "log":
                        str(log_path),
                    "elapsed_seconds":
                        elapsed,
                }

                failures.append(
                    failure
                )

                with lock:
                    print(
                        f"[GPU {gpu}] FAILED {run_id} "
                        f"returncode={proc.returncode}",
                        flush=True,
                    )
                    print(
                        f"STOPPING NEW LAUNCHES. "
                        f"Inspect {log_path}",
                        flush=True,
                    )

                jobs.task_done()
                return


            if not validate_existing_completion(
                run_id
            ):

                failure = {
                    "run_id": run_id,
                    "gpu": gpu,
                    "returncode": 0,
                    "log":
                        str(log_path),
                    "reason":
                        "post-run integrity validation failed",
                }

                failures.append(
                    failure
                )

                with lock:
                    print(
                        f"[GPU {gpu}] FAILED POST-RUN AUDIT "
                        f"{run_id}",
                        flush=True,
                    )

                jobs.task_done()
                return


            checkpoint, result = (
                production_paths(
                    run_id
                )
            )

            with lock:
                print(
                    f"[GPU {gpu}] COMPLETE {run_id} "
                    f"in {elapsed / 3600:.2f} h",
                    flush=True,
                )

                print(
                    "  checkpoint:",
                    sha256(checkpoint),
                    flush=True,
                )

                print(
                    "  result:",
                    sha256(result),
                    flush=True,
                )

        finally:
            #
            # If an exception escaped before task_done,
            # make sure queue bookkeeping is maintained.
            #
            pass

        jobs.task_done()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()


    print("=" * 78)
    print("E5 TWO-GPU TRAIN/VALIDATION LAUNCHER")
    print("=" * 78)


    actual_manifest = sha256(
        MANIFEST
    )

    actual_harness = sha256(
        HARNESS
    )

    print(
        "Manifest SHA256:",
        actual_manifest,
    )

    print(
        "Harness SHA256:",
        actual_harness,
    )


    if (
        actual_manifest
        != EXPECTED_MANIFEST_SHA
    ):
        raise RuntimeError(
            "Frozen manifest hash mismatch."
        )

    if (
        actual_harness
        != EXPECTED_HARNESS_SHA
    ):
        raise RuntimeError(
            "Frozen production harness hash mismatch."
        )


    manifest = pd.read_csv(
        MANIFEST
    )

    if len(manifest) != 100:
        raise RuntimeError(
            "Expected exactly 100 planned runs."
        )


    run_ids = (
        manifest["run_id"]
        .astype(str)
        .tolist()
    )


    completed = [
        r
        for r in run_ids
        if validate_existing_completion(r)
    ]

    pending = [
        r
        for r in run_ids
        if r not in completed
    ]


    print()
    print(
        "Planned runs:",
        len(run_ids),
    )

    print(
        "Already valid complete:",
        len(completed),
    )

    print(
        "Pending:",
        len(pending),
    )

    print(
        "GPU workers:",
        [0, 1],
    )

    print(
        "TEST EVALUATION:",
        "NOT PART OF THIS LAUNCHER",
    )


    if args.dry_run:

        print()
        print("=" * 78)
        print("DRY RUN ONLY")
        print("=" * 78)

        print(
            "No subprocesses will be launched."
        )

        print(
            "\nFirst 10 pending runs:"
        )

        for run_id in pending[:10]:
            print(
                " ",
                run_id,
            )

        print(
            "\nLast 5 pending runs:"
        )

        for run_id in pending[-5:]:
            print(
                " ",
                run_id,
            )

        print()
        print(
            "E5 GATE 5C DRY RUN: PASS"
        )

        return


    if not pending:

        print(
            "\nAll 100 production "
            "train/validation runs are already complete."
        )

        return


    jobs = queue.Queue()

    for run_id in pending:
        jobs.put(run_id)


    failures = []

    lock = threading.Lock()


    launch_start = time.time()


    threads = []

    for gpu in [0, 1]:

        t = threading.Thread(
            target=worker,
            args=(
                gpu,
                jobs,
                failures,
                lock,
            ),
            daemon=False,
        )

        threads.append(t)

        t.start()


    for t in threads:
        t.join()


    total_elapsed = (
        time.time()
        - launch_start
    )


    final_completed = [
        r
        for r in run_ids
        if validate_existing_completion(r)
    ]


    summary = {
        "planned_runs": 100,
        "valid_completed_runs":
            len(final_completed),
        "remaining_runs":
            100 - len(final_completed),
        "failures":
            failures,
        "elapsed_seconds":
            total_elapsed,
        "manifest_sha256":
            actual_manifest,
        "harness_sha256":
            actual_harness,
        "test_evaluation_performed":
            False,
    }


    summary_path = (
        STATUS_ROOT
        / "E5_trainval_launcher_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )


    print()
    print("=" * 78)
    print("LAUNCHER SUMMARY")
    print("=" * 78)

    print(
        "Valid completed runs:",
        len(final_completed),
    )

    print(
        "Remaining runs:",
        100 - len(final_completed),
    )

    print(
        "Failures:",
        len(failures),
    )

    print(
        "Elapsed hours:",
        total_elapsed / 3600,
    )

    print(
        "TEST EVALUATION PERFORMED: NO"
    )

    print(
        "Summary:",
        summary_path,
    )


    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
