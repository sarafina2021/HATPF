from pathlib import Path
import subprocess
import queue
import threading
import hashlib
import json
import time

ROOT = Path(".")
SCRIPT = ROOT / "reconstruct_e5_bootstrap_predictions.py"
PRED_ROOT = ROOT / "e5_bootstrap_repair" / "predictions"
RESULT_ROOT = ROOT / "e5_bootstrap_repair" / "reconstruction_results"
LOG_ROOT = ROOT / "e5_bootstrap_repair" / "reconstruction_logs"
LOG_ROOT.mkdir(parents=True, exist_ok=True)

EXPECTED_ORIGINAL_SHA = (
    "eeab32f04d6d5f90981a3ca6cc3239f13f4082e58c1c71ce6712e36e01f8252b"
)

ORIGINAL = ROOT / "evaluate_e5_heldout_test.py"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert sha(ORIGINAL) == EXPECTED_ORIGINAL_SHA

runs = []

for seed in range(42, 47):
    runs.append(f"E5_S106_T{seed}_LSTM_03")

for seed in range(42, 47):
    runs.append(f"E5_S106_T{seed}_TR_12")

assert len(runs) == 10
assert len(set(runs)) == 10

def complete(run_id):
    pred = PRED_ROOT / f"{run_id}_test_predictions.npz"
    result = RESULT_ROOT / run_id / "test_result.json"

    if not (pred.exists() and result.exists()):
        return False

    try:
        obj = json.loads(result.read_text())
    except Exception:
        return False

    return (
        obj.get("run_id") == run_id
        and obj.get("evaluation_only") is True
        and obj.get("test_used_for_model_selection") is False
        and obj.get("test_used_for_checkpoint_selection") is False
        and obj.get("test_used_for_threshold_selection") is False
        and obj.get("test_used_for_preprocessing_fit") is False
        and obj.get("test_used_for_rerun_selection") is False
    )

completed_before = [r for r in runs if complete(r)]
pending = [r for r in runs if not complete(r)]

print("=" * 78)
print("E5 GATE 7B4 — SPLIT-106 RECONSTRUCTION")
print("=" * 78)

print("Planned:", len(runs))
print("Already complete:", len(completed_before))
print("Pending:", len(pending))
print("GPUs: [0, 1]")
print("Training: NO")
print("Selection: NO")
print()

q = queue.Queue()

for r in pending:
    q.put(r)

failures = []
lock = threading.Lock()

def worker(gpu):
    while True:
        try:
            run_id = q.get_nowait()
        except queue.Empty:
            return

        log = LOG_ROOT / f"{run_id}.log"

        cmd = [
            "python",
            str(SCRIPT),
            "--run-id",
            run_id,
            "--device",
            f"cuda:{gpu}",
        ]

        print(f"[GPU {gpu}] START {run_id}")

        with log.open("w") as f:
            proc = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                text=True,
            )

        if proc.returncode != 0:
            with lock:
                failures.append((run_id, proc.returncode))
            print(f"[GPU {gpu}] FAIL  {run_id}")
        elif complete(run_id):
            print(f"[GPU {gpu}] PASS  {run_id}")
        else:
            with lock:
                failures.append((run_id, "integrity"))
            print(f"[GPU {gpu}] FAIL-INTEGRITY {run_id}")

        q.task_done()

start = time.time()

threads = [
    threading.Thread(target=worker, args=(0,)),
    threading.Thread(target=worker, args=(1,)),
]

for t in threads:
    t.start()

for t in threads:
    t.join()

elapsed = time.time() - start

completed_after = [r for r in runs if complete(r)]
remaining = [r for r in runs if not complete(r)]

print()
print("=" * 78)
print("RECONSTRUCTION SUMMARY")
print("=" * 78)
print("Valid completed runs:", len(completed_after))
print("Remaining runs:", len(remaining))
print("Failures:", len(failures))
print("Elapsed minutes:", elapsed / 60)

if failures:
    print("\nFailures:")
    for x in failures:
        print(x)

if remaining:
    print("\nRemaining:")
    for x in remaining:
        print(x)

print("\nOriginal evaluator SHA256:")
print(sha(ORIGINAL))

print("\nOriginal evaluator modified: NO")
print("Training performed: NO")
print("Checkpoint selection performed: NO")
print("Threshold selection performed: NO")
print("Bootstrap performed: NO")

if len(completed_after) != 10 or failures or remaining:
    raise SystemExit("\nGATE 7B4 STATUS: FAIL")

print("\nGATE 7B4 STATUS: PASS")
