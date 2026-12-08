#!/usr/bin/env python3

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path.home() / "FLCODES/anchor-1/E7_BGL"

NPZ = ROOT / "materialized/E7_BGL_shared_sequences.npz"
TRAIN_EXEC = ROOT / "code/e7_bgl_train_executor.py"
TEST_UNLOCK = ROOT / "protocol/E7_BGL_TEST_UNLOCK_FREEZE.json"

CHECKPOINTS = ROOT / "checkpoints_validation"
THRESHOLDS = ROOT / "thresholds_validation"

OUTPUT = ROOT / "results_test"

EXPECTED = {
    NPZ:
        "27a43fa74249e281af591002cb2cf50e75bcc46a6d8b006b2a10f0827e633578",

    TRAIN_EXEC:
        "30a56978a9a0b5c77fcb2b362a0ebc7a7af3535756da9a9d26f326392d6273cb",

    TEST_UNLOCK:
        "b477852ae9e45326b18156f4de80e5ce885f699b28e19011be2ade3d4188473b",
}

SEEDS = [42,43,44,45,46]
MODELS = ["lstm","transformer"]

TEST_START = 700
TEST_END = 824


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def verify_parents():
    for path, expected in EXPECTED.items():
        actual = sha256(path)

        if actual != expected:
            raise RuntimeError(
                f"Frozen parent hash mismatch: {path}\n"
                f"expected={expected}\n"
                f"actual={actual}"
            )


def load_unlock():
    with TEST_UNLOCK.open() as f:
        unlock = json.load(f)

    assert unlock["status"] == \
        "FROZEN_TEST_UNLOCK_AUTHORIZED"

    assert unlock["test_partition"]["indices"] == [700,824]
    assert unlock["test_partition"]["windows"] == 124
    assert unlock["test_partition"]["positive_windows"] == 46
    assert unlock["test_partition"]["negative_windows"] == 78

    assert len(unlock["entries"]) == 10

    assert unlock["execution_policy"]["additional_training"] is False
    assert unlock["execution_policy"]["checkpoint_selection_changes"] is False
    assert unlock["execution_policy"]["threshold_changes"] is False
    assert unlock["execution_policy"]["test_driven_tuning"] is False
    assert unlock["execution_policy"]["discarding_frozen_seeds"] is False
    assert unlock["execution_policy"]["additional_runs_after_test"] is False

    return unlock


def entry_for(unlock, model, seed):
    matches = [
        e for e in unlock["entries"]
        if e["model"] == model
        and e["seed"] == seed
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one unlock entry for "
            f"{model}, seed={seed}"
        )

    return matches[0]


def verify_entry(entry):
    ckpt = ROOT / entry["checkpoint_path"]
    threshold_file = ROOT / entry["threshold_path"]

    if sha256(ckpt) != entry["checkpoint_sha256"]:
        raise RuntimeError(
            f"Checkpoint hash mismatch: {ckpt}"
        )

    if sha256(threshold_file) != entry["threshold_sha256"]:
        raise RuntimeError(
            f"Threshold hash mismatch: {threshold_file}"
        )

    td = json.loads(
        threshold_file.read_text()
    )

    threshold = float(
        td["selected_threshold"]
    )

    if abs(
        threshold
        - float(entry["selected_threshold"])
    ) > 1e-12:
        raise RuntimeError(
            "Threshold value differs from test-unlock freeze"
        )

    return ckpt, threshold_file, threshold


def load_executor_module():
    spec = importlib.util.spec_from_file_location(
        "e7_train_executor",
        TRAIN_EXEC
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def audit():
    print("=" * 80)
    print("E7-D7-A — HELD-OUT TEST EVALUATOR AUDIT")
    print("=" * 80)
    print("NO TEST ARRAY LOAD")
    print("NO CHECKPOINT INFERENCE")
    print("NO TEST METRICS")
    print("=" * 80)

    verify_parents()
    unlock = load_unlock()

    seen = []

    for seed in SEEDS:
        for model in MODELS:
            e = entry_for(
                unlock,
                model,
                seed
            )

            _, _, threshold = verify_entry(e)

            seen.append(
                (seed, model, threshold)
            )

    assert len(seen) == 10

    print("FROZEN_PARENT_HASHES_PASS")
    print("TEST_UNLOCK_STATUS_PASS")
    print("TEN_AUTHORIZED_ENTRIES_PASS")
    print("TEN_CHECKPOINT_THRESHOLD_HASH_PAIRS_PASS")

    print()
    print("Authorized evaluations:")

    for seed, model, threshold in seen:
        print(
            f"seed={seed} "
            f"model={model:11s} "
            f"threshold={threshold:.3f}"
        )

    print()
    print("test_indices = 700:824")
    print("test_windows = 124")
    print("test_positive = 46")
    print("test_negative = 78")

    print()
    print("primary_metric = PR-AUC")
    print(
        "secondary_metrics = "
        "ROC-AUC,F1,precision,recall,accuracy,Brier score"
    )

    print()
    print("training_code_present_in_evaluator = False")
    print("threshold_selection_code_present_in_evaluator = False")
    print("test_arrays_loaded = False")
    print("checkpoint_inference = False")
    print("test_metrics_computed = False")

    print("=" * 80)
    print("E7-D7-A AUDIT PASS")
    print("NO TEST PERFORMANCE OBSERVED")
    print("=" * 80)


def run(model, seed, device_name):
    if model not in MODELS:
        raise RuntimeError("Invalid model")

    if seed not in SEEDS:
        raise RuntimeError("Invalid seed")

    verify_parents()
    unlock = load_unlock()

    entry = entry_for(
        unlock,
        model,
        seed
    )

    ckpt_path, _, threshold = \
        verify_entry(entry)

    expected_device = (
        "cuda:0"
        if model == "lstm"
        else "cuda:1"
    )

    if device_name != expected_device:
        raise RuntimeError(
            f"Frozen device for {model} is {expected_device}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required"
        )

    device = torch.device(device_name)

    module = load_executor_module()

    # This is the only point at which the held-out
    # test arrays are loaded.
    with np.load(NPZ) as d:
        X = d["X"][TEST_START:TEST_END].copy()
        y = d["y"][TEST_START:TEST_END].copy()
        lengths = \
            d["lengths_after_cap"][TEST_START:TEST_END].copy()

    assert X.shape == (124, 2048)
    assert len(y) == 124
    assert int(y.sum()) == 46
    assert int((1-y).sum()) == 78

    ds = module.SequenceDataset(
        X,
        y,
        lengths
    )

    loader = module.make_eval_loader(ds)

    net = module.build_model(
        model
    ).to(device)

    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False
    )

    assert ckpt["model"] == model
    assert ckpt["seed"] == seed

    net.load_state_dict(
        ckpt["state_dict"]
    )

    y_true, y_prob = module.predict(
        net,
        loader,
        device
    )

    y_pred = (
        y_prob >= threshold
    ).astype(np.uint8)

    metrics = {
        "PR-AUC":
            float(
                average_precision_score(
                    y_true,
                    y_prob
                )
            ),

        "ROC-AUC":
            float(
                roc_auc_score(
                    y_true,
                    y_prob
                )
            ),

        "F1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

        "precision":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

        "recall":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
            ),

        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred
                )
            ),

        "Brier_score":
            float(
                brier_score_loss(
                    y_true,
                    y_prob
                )
            ),
    }

    # Useful fixed-threshold count evidence.
    tp = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 1)
        )
    )

    tn = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 0)
        )
    )

    fp = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 1)
        )
    )

    fn = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 0)
        )
    )

    assert tp + fn == 46
    assert tn + fp == 78
    assert tp + tn + fp + fn == 124

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    out = (
        OUTPUT /
        f"{model}_seed{seed}_test.json"
    )

    if out.exists():
        raise RuntimeError(
            f"Refusing overwrite: {out}"
        )

    payload = {
        "experiment": "E7",
        "stage": "held_out_test",
        "model": model,
        "seed": seed,

        "test_indices": [700,824],
        "test_windows": 124,
        "test_positive": 46,
        "test_negative": 78,

        "checkpoint_path":
            str(ckpt_path.relative_to(ROOT)),

        "checkpoint_sha256":
            entry["checkpoint_sha256"],

        "selected_threshold":
            threshold,

        "threshold_source":
            "frozen validation-only selection",

        "metrics":
            metrics,

        "confusion_counts": {
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
        },

        "additional_training":
            False,

        "threshold_reselected_on_test":
            False,

        "test_driven_tuning":
            False,
    }

    out.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )

    print("=" * 80)
    print("E7 HELD-OUT TEST RESULT")
    print("=" * 80)

    print("model =", model)
    print("seed =", seed)
    print("threshold =", threshold)

    print()

    for key in [
        "PR-AUC",
        "ROC-AUC",
        "F1",
        "precision",
        "recall",
        "accuracy",
        "Brier_score",
    ]:
        print(
            f"{key} = "
            f"{metrics[key]:.10f}"
        )

    print()
    print(
        f"TP={tp} TN={tn} "
        f"FP={fp} FN={fn}"
    )

    print()
    print("output =", out)
    print(
        "output_sha256 =",
        sha256(out)
    )

    print()
    print("ADDITIONAL_TRAINING = False")
    print("THRESHOLD_RESELECTED_ON_TEST = False")
    print("TEST_DRIVEN_TUNING = False")


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--audit",
        action="store_true"
    )

    mode.add_argument(
        "--run",
        action="store_true"
    )

    parser.add_argument(
        "--model",
        choices=MODELS
    )

    parser.add_argument(
        "--seed",
        type=int
    )

    parser.add_argument(
        "--device"
    )

    args = parser.parse_args()

    if args.audit:
        if (
            args.model is not None
            or args.seed is not None
            or args.device is not None
        ):
            raise SystemExit(
                "--audit accepts no run arguments"
            )

        audit()
        return

    if (
        args.model is None
        or args.seed is None
        or args.device is None
    ):
        raise SystemExit(
            "--run requires --model, --seed, --device"
        )

    run(
        args.model,
        args.seed,
        args.device
    )


if __name__ == "__main__":
    main()
