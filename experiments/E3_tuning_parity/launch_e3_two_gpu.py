from pathlib import Path
import argparse
import json
import os
import queue
import subprocess
import threading
import time

import pandas as pd


ROOT = Path(__file__).resolve().parent

RUN_MANIFEST = ROOT / "E3_run_manifest.csv"
HARNESS = ROOT / "run_e3_tuning_production.py"
RESULT_DIR = ROOT / "tuning_results"
LOG_DIR = ROOT / "tuning_logs"
STATUS_PATH = ROOT / "E3_tuning_run_status.csv"

EXPECTED_RUNS = 72
EXPECTED_SEEDS = {42, 43, 44}


def normalize_architecture(value):
    value = str(value).strip().lower()

    aliases = {
        "lstm": "lstm",
        "specialized_lstm": "lstm",
        "specialized hardware lstm": "lstm",
        "transformer": "transformer",
        "homogeneous_transformer": "transformer",
        "homogeneous transformer": "transformer",
    }

    if value not in aliases:
        raise ValueError(
            f"Unrecognized architecture value: {value!r}"
        )

    return aliases[value]


def expected_result_path(config_id, seed):
    return RESULT_DIR / f"{config_id}_S{seed}_tuning.json"


def completed_result_is_valid(path, architecture, config_id, seed):
    if not path.exists():
        return False

    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return False

    required = {
        "architecture",
        "config_id",
        "seed",
        "best_val_pr_auc",
        "restored_val_pr_auc",
        "epochs_completed",
        "best_epoch",
        "test_access_during_tuning",
        "test_loader_constructed",
    }

    if not required.issubset(obj):
        return False

    if str(obj["architecture"]).lower() != architecture:
        return False

    if str(obj["config_id"]) != config_id:
        return False

    if int(obj["seed"]) != seed:
        return False

    if obj["test_access_during_tuning"] is not False:
        return False

    if obj["test_loader_constructed"] is not False:
        return False

    return True


def load_runs():
    df = pd.read_csv(RUN_MANIFEST)

    required = {
        "architecture",
        "config_id",
        "model_seed",
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"E3_run_manifest.csv missing columns: {sorted(missing)}\n"
            f"Available columns: {list(df.columns)}"
        )

    rows = []

    for row in df.itertuples(index=False):
        architecture = normalize_architecture(
            getattr(row, "architecture")
        )

        config_id = str(
            getattr(row, "config_id")
        ).strip()

        seed = int(
            getattr(row, "model_seed")
        )

        rows.append({
            "architecture": architecture,
            "config_id": config_id,
            "seed": seed,
        })

    if len(rows) != EXPECTED_RUNS:
        raise RuntimeError(
            f"Expected {EXPECTED_RUNS} frozen runs, found {len(rows)}."
        )

    keys = [
        (
            r["architecture"],
            r["config_id"],
            r["seed"],
        )
        for r in rows
    ]

    if len(set(keys)) != EXPECTED_RUNS:
        raise RuntimeError(
            "Duplicate architecture/config/seed rows detected."
        )

    seeds = {
        r["seed"]
        for r in rows
    }

    if seeds != EXPECTED_SEEDS:
        raise RuntimeError(
            f"Unexpected seed set: {sorted(seeds)}"
        )

    arch_counts = {}

    for r in rows:
        arch_counts[r["architecture"]] = (
            arch_counts.get(r["architecture"], 0)
            + 1
        )

    if arch_counts != {
        "lstm": 36,
        "transformer": 36,
    }:
        raise RuntimeError(
            f"Unexpected architecture counts: {arch_counts}"
        )

    return rows


def write_status(status_rows):
    columns = [
        "architecture",
        "config_id",
        "seed",
        "gpu",
        "status",
        "return_code",
        "elapsed_seconds",
        "result_path",
        "log_path",
    ]

    pd.DataFrame(
        status_rows,
        columns=columns,
    ).to_csv(
        STATUS_PATH,
        index=False,
    )


def worker(gpu_id, work_queue, status_rows, status_lock, dry_run):
    while True:
        try:
            run = work_queue.get_nowait()
        except queue.Empty:
            return

        architecture = run["architecture"]
        config_id = run["config_id"]
        seed = run["seed"]

        result_path = expected_result_path(
            config_id,
            seed,
        )

        log_path = (
            LOG_DIR
            / f"{config_id}_S{seed}_gpu{gpu_id}.log"
        )

        if completed_result_is_valid(
            result_path,
            architecture,
            config_id,
            seed,
        ):
            record = {
                **run,
                "gpu": gpu_id,
                "status": "SKIPPED_VALID_COMPLETED",
                "return_code": 0,
                "elapsed_seconds": 0.0,
                "result_path": str(result_path),
                "log_path": str(log_path),
            }

            with status_lock:
                status_rows.append(record)
                write_status(status_rows)

            print(
                f"[GPU {gpu_id}] SKIP "
                f"{config_id} S{seed} — valid completed result"
            )

            work_queue.task_done()
            continue

        command = [
            "python",
            str(HARNESS),
            "--architecture",
            architecture,
            "--config-id",
            config_id,
            "--seed",
            str(seed),
            "--epochs",
            "20",
            "--output-dir",
            str(RESULT_DIR),
        ]

        print(
            f"[GPU {gpu_id}] "
            f"{'DRY RUN' if dry_run else 'START'} "
            f"{architecture} {config_id} S{seed}"
        )

        if dry_run:
            print(
                "  CUDA_VISIBLE_DEVICES="
                f"{gpu_id} "
                + " ".join(command)
            )

            record = {
                **run,
                "gpu": gpu_id,
                "status": "DRY_RUN",
                "return_code": "",
                "elapsed_seconds": 0.0,
                "result_path": str(result_path),
                "log_path": str(log_path),
            }

            with status_lock:
                status_rows.append(record)
                write_status(status_rows)

            work_queue.task_done()
            continue

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        start = time.time()

        with log_path.open(
            "w",
            encoding="utf-8",
        ) as log:
            log.write(
                f"GPU_PHYSICAL_ID={gpu_id}\n"
            )

            log.write(
                "COMMAND="
                + " ".join(command)
                + "\n\n"
            )

            log.flush()

            process = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

        elapsed = time.time() - start

        valid = completed_result_is_valid(
            result_path,
            architecture,
            config_id,
            seed,
        )

        if process.returncode == 0 and valid:
            status = "PASS"
        elif process.returncode == 0:
            status = "INVALID_RESULT"
        else:
            status = "FAILED"

        record = {
            **run,
            "gpu": gpu_id,
            "status": status,
            "return_code": process.returncode,
            "elapsed_seconds": elapsed,
            "result_path": str(result_path),
            "log_path": str(log_path),
        }

        with status_lock:
            status_rows.append(record)
            write_status(status_rows)

        print(
            f"[GPU {gpu_id}] {status} "
            f"{config_id} S{seed} "
            f"({elapsed / 60:.1f} min)"
        )

        work_queue.task_done()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest and print commands without training.",
    )

    args = parser.parse_args()

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = load_runs()

    print("=" * 76)
    print("E3 TWO-GPU PRODUCTION LAUNCHER")
    print("=" * 76)
    print("Frozen runs:", len(rows))
    print("GPU workers: 2")
    print("Epoch cap: 20")
    print("Test access: prohibited by production harness")
    print("Resume: valid completed JSON files are skipped")
    print()

    work_queue = queue.Queue()

    for row in rows:
        work_queue.put(row)

    status_rows = []
    status_lock = threading.Lock()

    workers = []

    for gpu_id in (0, 1):
        thread = threading.Thread(
            target=worker,
            args=(
                gpu_id,
                work_queue,
                status_rows,
                status_lock,
                args.dry_run,
            ),
            daemon=False,
        )

        workers.append(thread)
        thread.start()

    for thread in workers:
        thread.join()

    counts = {}

    for row in status_rows:
        counts[row["status"]] = (
            counts.get(row["status"], 0)
            + 1
        )

    print()
    print("=" * 76)
    print("LAUNCHER SUMMARY")
    print("=" * 76)

    for key in sorted(counts):
        print(f"{key:28s}: {counts[key]}")

    print("Status file:", STATUS_PATH)

    if args.dry_run:
        print("\nDRY RUN COMPLETE — NO MODELS WERE TRAINED.")


if __name__ == "__main__":
    main()
