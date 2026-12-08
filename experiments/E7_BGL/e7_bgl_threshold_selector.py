#!/usr/bin/env python3

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score


ROOT = Path.home() / "FLCODES/anchor-1/E7_BGL"

NPZ = ROOT / "materialized/E7_BGL_shared_sequences.npz"
MODEL_FREEZE = ROOT / "protocol/E7_BGL_MODEL_PROTOCOL_FREEZE.json"
MANIFEST = ROOT / "protocol/E7_BGL_VALIDATION_EXECUTION_MANIFEST.json"
TRAIN_EXEC = ROOT / "code/e7_bgl_train_executor.py"

CHECKPOINTS = ROOT / "checkpoints_validation"
OUTPUT = ROOT / "thresholds_validation"

EXPECTED = {
    NPZ:
        "27a43fa74249e281af591002cb2cf50e75bcc46a6d8b006b2a10f0827e633578",
    MODEL_FREEZE:
        "ebf78b210e00ba239936fd5dc6cd1bad946f5a1c0e6bf55d6acf4bed5d1d9a90",
    MANIFEST:
        "7a011ab195e412063f6492a47b8c8abce801d60ac884f1c21061a77b4bdd95c9",
    TRAIN_EXEC:
        "30a56978a9a0b5c77fcb2b362a0ebc7a7af3535756da9a9d26f326392d6273cb",
}

CHECKPOINT_SHA = {
    ("lstm",42): "43f7bcd21431168b15e014759a44a3901ae69a8de4b87e699a22242b80f84a34",
    ("lstm",43): "e655a808824374f61a88e8650d033f1fe6990818326221e5ce994846821b5831",
    ("lstm",44): "ba225f5dad8bb63037483a77b4327fcad1f85fed434481fbce57a066e73efddc",
    ("lstm",45): "1ac9b05a4f6bdda870f8c57505bfeaeab65a1c486b3e20d42c7aaedc6bfc96e7",
    ("lstm",46): "2dd1160b4eef1da1b5ac41021d0fd0226269e08a8c9508d8dae9aeafea1e30e5",

    ("transformer",42): "20c14ee02871cec9ced4cfee6971075bacc40a6976d7817f1bca5c877244b5b9",
    ("transformer",43): "aa48fdb9f04490aec38d77105997c142f70d3d1ec559d9928b3ec74f857fd21a",
    ("transformer",44): "5dc0c1a4d0912a907944c8383487dadc032092364ec7ab87559d1ebdba25f756",
    ("transformer",45): "cdbea9b1657b8b30673141fdc7c6be6eb35af8c88e16fae1ac2b3936128fbeb4",
    ("transformer",46): "d9c52b7dc9769289e30c1b728e998a73bf7e4f1ddf2860e500358f652b7d660f",
}

SEEDS = [42,43,44,45,46]
MODELS = ["lstm","transformer"]

VAL_START = 576
VAL_END = 700

GRID = np.linspace(0.05, 0.95, 181)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def verify():
    for path, expected in EXPECTED.items():
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"Hash mismatch: {path}\n"
                f"expected={expected}\nactual={actual}"
            )

    for (model, seed), expected in CHECKPOINT_SHA.items():
        path = CHECKPOINTS / f"{model}_seed{seed}_best.pt"
        actual = sha256(path)

        if actual != expected:
            raise RuntimeError(
                f"Checkpoint hash mismatch: {path}"
            )


def load_executor_module():
    spec = importlib.util.spec_from_file_location(
        "e7_train_executor",
        TRAIN_EXEC
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def select_threshold(y_true, y_prob):
    scores = []

    for threshold in GRID:
        pred = (y_prob >= threshold).astype(np.uint8)

        f1 = f1_score(
            y_true,
            pred,
            zero_division=0
        )

        scores.append(float(f1))

    best = max(scores)

    # GRID is ascending, so first exact maximum implements
    # the frozen smallest-threshold tie rule.
    idx = next(
        i for i, score in enumerate(scores)
        if score == best
    )

    return (
        float(GRID[idx]),
        float(best)
    )


def audit():
    print("=" * 78)
    print("E7-D5-A — VALIDATION THRESHOLD SELECTOR AUDIT")
    print("=" * 78)
    print("NO CHECKPOINT INFERENCE")
    print("NO THRESHOLD SELECTION")
    print("NO TEST ACCESS")
    print("=" * 78)

    verify()

    with MODEL_FREEZE.open() as f:
        p = json.load(f)

    assert p["threshold"]["grid_start"] == 0.05
    assert p["threshold"]["grid_stop"] == 0.95
    assert p["threshold"]["grid_points"] == 181
    assert p["threshold"]["criterion"] == "maximum validation F1"
    assert p["threshold"]["selection_partition"] == "validation only"
    assert p["threshold"]["tie_rule"] == \
        "smallest threshold attaining maximum validation F1"

    assert len(GRID) == 181
    assert abs(GRID[0] - 0.05) < 1e-15
    assert abs(GRID[-1] - 0.95) < 1e-15

    print("FROZEN_PARENT_HASHES_PASS")
    print("TEN_CHECKPOINT_HASHES_PASS")
    print("threshold_grid_points =", len(GRID))
    print("threshold_grid_start =", GRID[0])
    print("threshold_grid_stop =", GRID[-1])
    print("criterion = maximum validation F1")
    print("tie_rule = smallest threshold attaining maximum validation F1")
    print("validation_indices = 576:700")
    print("test_indices = 700:824")
    print("checkpoint_inference = False")
    print("test_access = False")

    print("=" * 78)
    print("E7-D5-A AUDIT PASS")
    print("NO PERFORMANCE COMPUTED")
    print("TEST REMAINS SEALED")
    print("=" * 78)


def run(model, seed, device_name):
    if model not in MODELS or seed not in SEEDS:
        raise RuntimeError("Invalid frozen run identity")

    verify()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")

    device = torch.device(device_name)

    expected_device = (
        "cuda:0" if model == "lstm"
        else "cuda:1"
    )

    if device_name != expected_device:
        raise RuntimeError(
            f"Frozen device for {model} is {expected_device}"
        )

    module = load_executor_module()

    # Validation partition only.
    with np.load(NPZ) as d:
        X = d["X"][VAL_START:VAL_END].copy()
        y = d["y"][VAL_START:VAL_END].copy()
        lengths = d["lengths_after_cap"][VAL_START:VAL_END].copy()

    assert X.shape == (124, 2048)
    assert len(y) == 124
    assert int(y.sum()) == 85

    ds = module.SequenceDataset(X, y, lengths)
    loader = module.make_eval_loader(ds)

    net = module.build_model(model).to(device)

    ckpt_path = CHECKPOINTS / f"{model}_seed{seed}_best.pt"

    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False
    )

    assert ckpt["model"] == model
    assert ckpt["seed"] == seed

    net.load_state_dict(ckpt["state_dict"])

    y_true, y_prob = module.predict(
        net,
        loader,
        device
    )

    threshold, best_f1 = select_threshold(
        y_true,
        y_prob
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    out = OUTPUT / f"{model}_seed{seed}_threshold.json"

    if out.exists():
        raise RuntimeError(
            f"Refusing overwrite: {out}"
        )

    payload = {
        "experiment": "E7",
        "stage": "validation_threshold_selection",
        "model": model,
        "seed": seed,
        "checkpoint_sha256": CHECKPOINT_SHA[(model,seed)],
        "selection_partition": "validation",
        "validation_indices": [576,700],
        "grid_start": 0.05,
        "grid_stop": 0.95,
        "grid_points": 181,
        "criterion": "maximum validation F1",
        "tie_rule": "smallest threshold attaining maximum validation F1",
        "selected_threshold": threshold,
        "validation_f1_at_selected_threshold": best_f1,
        "test_accessed": False,
        "test_metrics_computed": False
    }

    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8"
    )

    print(
        f"model={model} seed={seed} "
        f"threshold={threshold:.6f} "
        f"validation_F1={best_f1:.10f}"
    )
    print("output =", out)
    print("output_sha256 =", sha256(out))
    print("TEST_ACCESSED = False")


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--run", action="store_true")

    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")

    args = parser.parse_args()

    if args.audit:
        if args.model is not None or \
           args.seed is not None or \
           args.device is not None:
            raise SystemExit("--audit takes no run arguments")

        audit()
        return

    if args.model is None or \
       args.seed is None or \
       args.device is None:
        raise SystemExit(
            "--run requires --model, --seed and --device"
        )

    run(
        args.model,
        args.seed,
        args.device
    )


if __name__ == "__main__":
    main()
