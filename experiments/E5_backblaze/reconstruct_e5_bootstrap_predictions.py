#!/usr/bin/env python3

"""
E5 held-out test evaluator.

IMPORTANT:
- Evaluation only.
- No training.
- No optimizer.
- No scheduler.
- No checkpoint selection.
- No threshold selection.
- No preprocessing fitting.
- No model/config selection.
- Threshold is read from the frozen production train/validation result.
- Test partition is defined only by the frozen split manifest.
"""

from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    brier_score_loss,
)


ROOT = Path.cwd()

PROTOCOL_MANIFEST = ROOT / "e5_protocol" / "E5_100run_manifest.csv"
RUN_ROOT = ROOT / "e5_training" / "runs"
SPLIT_ROOT = ROOT / "e5_splits"
PREPROC_ROOT = ROOT / "e5_preprocessing"

TRAIN_HARNESS = ROOT / "run_e5_production_trainval.py"

X_PATH = (
    Path("/home/ndennis/FLCODES/anchor-1/E3_tuning_parity")
    / "e3_memmap"
    / "X.npy"
)

NPZ_PATH = (
    Path("/home/ndennis/hatpf_rebuild_2016/rebuild_outputs")
    / "sequences_official_2016.npz"
)

OUT_ROOT = ROOT / "e5_bootstrap_repair" / "reconstruction_results"

EXPECTED_MANIFEST_SHA = (
    "596ecb4bfb0f839957eece208b657b0d20ab973f60bc49a962c9d2a771e3ad00"
)

EXPECTED_TRAIN_HARNESS_SHA = (
    "8f32478fcb94ede913fb761329572e7e308fe1cc26c0949570f327cb8ad1eec2"
)

EXPECTED_X_SHA = (
    "158106e1c77479b3251586bd0327c0bba735f4f6661336902482c0bb7956d705"
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def load_frozen_harness():
    spec = importlib.util.spec_from_file_location(
        "e5_frozen_trainval",
        TRAIN_HARNESS,
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def locate_split_manifest(split_seed):
    candidates = list(
        SPLIT_ROOT.rglob(f"*{split_seed}*.csv")
    )

    candidates = [
        p for p in candidates
        if "summary" not in p.name.lower()
        and "sha256" not in p.name.lower()
        and "account" not in p.name.lower()
    ]

    exact = [
        p for p in candidates
        if "manifest" in p.name.lower()
    ]

    if len(exact) == 1:
        return exact[0]

    if len(candidates) == 1:
        return candidates[0]

    raise RuntimeError(
        f"Could not uniquely locate frozen split manifest for seed "
        f"{split_seed}. Candidates: {candidates}"
    )


def locate_scaler(split_seed):
    candidates = list(
        PREPROC_ROOT.rglob(f"*{split_seed}*.npz")
    )

    candidates = [
        p for p in candidates
        if "scaler" in p.name.lower()
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Could not uniquely locate scaler for seed {split_seed}: "
            f"{candidates}"
        )

    return candidates[0]


def locate_medians(split_seed):
    candidates = list(
        PREPROC_ROOT.rglob(f"*{split_seed}*.csv")
    )

    candidates = [
        p for p in candidates
        if "median" in p.name.lower()
        and "variation" not in p.name.lower()
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Could not uniquely locate medians for seed {split_seed}: "
            f"{candidates}"
        )

    return candidates[0]


def load_test_drive_indices(path, unique_serials):
    df = pd.read_csv(path)

    require(
        "partition" in df.columns,
        f"{path}: missing partition column. "
        f"Columns={list(df.columns)}"
    )

    require(
        "serial_number" in df.columns,
        f"{path}: missing serial_number column. "
        f"Columns={list(df.columns)}"
    )

    test_df = df[
        df["partition"].astype(str).str.lower() == "test"
    ].copy()

    require(
        len(test_df) > 0,
        f"{path}: no test partition rows"
    )

    test_serials = (
        test_df["serial_number"]
        .astype(str)
        .tolist()
    )

    require(
        len(test_serials) == len(set(test_serials)),
        f"{path}: duplicate serial_number values in test partition"
    )

    serial_index = {
        str(serial): i
        for i, serial in enumerate(unique_serials)
    }

    require(
        len(serial_index) == len(unique_serials),
        "NPZ unique_serials contains duplicates."
    )

    missing = [
        serial
        for serial in test_serials
        if serial not in serial_index
    ]

    require(
        len(missing) == 0,
        f"{path}: {len(missing)} test serials absent from "
        f"NPZ unique_serials. First values={missing[:10]}"
    )

    indices = np.asarray(
        [serial_index[serial] for serial in test_serials],
        dtype=np.int32,
    )

    require(
        len(indices) == len(test_serials),
        "Test drive index mapping length mismatch."
    )

    require(
        len(np.unique(indices)) == len(indices),
        "Mapped test drive indices are not unique."
    )

    return indices


def load_medians(path):
    df = pd.read_csv(path)

    numeric_cols = [
        c for c in df.columns
        if c.lower() not in {
            "feature",
            "feature_name",
            "split_seed"
        }
    ]

    # Prefer explicit median column.
    median_cols = [
        c for c in df.columns
        if "median" in c.lower()
    ]

    require(
        len(median_cols) >= 1,
        f"{path}: no median column found"
    )

    values = df[median_cols[-1]].to_numpy(dtype=np.float32)

    require(
        len(values) == 23,
        f"{path}: expected 23 medians, got {len(values)}"
    )

    return values


def load_scaler(path):
    z = np.load(path)

    require(
        "mean" in z.files,
        f"{path}: scaler missing mean"
    )

    # Support the persisted StandardScaler-equivalent naming.
    if "scale" in z.files:
        scale_key = "scale"
    elif "std" in z.files:
        scale_key = "std"
    else:
        raise RuntimeError(
            f"{path}: scaler missing scale/std. Keys={z.files}"
        )

    mean = np.asarray(z["mean"], dtype=np.float32)
    scale = np.asarray(z[scale_key], dtype=np.float32)

    require(mean.shape == (23,), f"{path}: mean shape {mean.shape}")
    require(scale.shape == (23,), f"{path}: scale shape {scale.shape}")
    require(np.all(scale > 0), f"{path}: non-positive scale")

    return mean, scale


class TestDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        X,
        y,
        indices,
        medians,
        mean,
        scale,
    ):
        self.X = X
        self.y = y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.medians = medians
        self.mean = mean
        self.scale = scale

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]

        x = np.array(
            self.X[idx],
            dtype=np.float32,
            copy=True,
        )

        mask = np.isnan(x)

        if mask.any():
            x[mask] = np.broadcast_to(
                self.medians,
                x.shape,
            )[mask]

        x = (x - self.mean) / self.scale

        require(
            np.isfinite(x).all(),
            f"Non-finite transformed test sample at sequence {idx}"
        )

        return (
            torch.from_numpy(x),
            torch.tensor(
                float(self.y[idx]),
                dtype=torch.float32,
            ),
        )


def build_model(frozen, architecture):
    if architecture == "lstm":
        model = frozen.SpecializedLSTM(
            input_dim=23,
            hidden_size=128,
            num_layers=1,
            dropout=0.1,
        )
        expected_params = 78721

    elif architecture == "transformer":
        model = frozen.HomogeneousTransformer(
            input_dim=23,
            d_model=64,
            nhead=2,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.2,
        )
        expected_params = 68673

    else:
        raise RuntimeError(
            f"Unexpected architecture: {architecture}"
        )

    actual_params = sum(
        p.numel() for p in model.parameters()
    )

    require(
        actual_params == expected_params,
        f"Parameter count mismatch: "
        f"{actual_params} != {expected_params}"
    )

    return model, actual_params


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    args = parser.parse_args()

    run_id = args.run_id
    device = torch.device(args.device)

    print("=" * 78)
    print("E5 HELD-OUT TEST EVALUATOR")
    print("=" * 78)
    print("Run ID:", run_id)
    print("MODE: EVALUATION ONLY")
    print("TRAINING: FORBIDDEN")
    print("CHECKPOINT SELECTION: FORBIDDEN")
    print("THRESHOLD SELECTION: FORBIDDEN")
    print()

    require(
        sha256(PROTOCOL_MANIFEST) == EXPECTED_MANIFEST_SHA,
        "Frozen protocol manifest hash mismatch."
    )

    require(
        sha256(TRAIN_HARNESS) == EXPECTED_TRAIN_HARNESS_SHA,
        "Frozen train/validation harness hash mismatch."
    )

    # The 30GB X hash is intentionally checked here because this evaluator
    # will be frozen before the campaign. It establishes exact tensor identity.
    require(
        sha256(X_PATH) == EXPECTED_X_SHA,
        "Frozen sequence tensor hash mismatch."
    )

    manifest = pd.read_csv(PROTOCOL_MANIFEST)

    selected = manifest[
        manifest["run_id"].astype(str) == run_id
    ]

    require(
        len(selected) == 1,
        f"Expected exactly one manifest row for {run_id}"
    )

    m = selected.iloc[0]

    split_seed = int(m["split_seed"])
    # Frozen E5 manifest names the model/random seed "training_seed".
    # The production train/validation harness maps this field to its
    # internal variable model_seed.
    model_seed = int(m["training_seed"])

    architecture = str(
        m["architecture"]
    ).lower()

    config_id = str(
        m["config_id"]
    )

    expected_config = (
        "LSTM_03"
        if architecture == "lstm"
        else "TR_12"
    )

    require(
        config_id == expected_config,
        f"Unexpected config binding: {config_id}"
    )

    trainval_dir = RUN_ROOT / run_id
    trainval_result_path = (
        trainval_dir / "trainval_result.json"
    )
    checkpoint_path = (
        trainval_dir / "selected_checkpoint.pt"
    )

    require(
        trainval_result_path.exists(),
        "Missing frozen train/validation result."
    )

    require(
        checkpoint_path.exists(),
        "Missing frozen selected checkpoint."
    )

    trainval = json.loads(
        trainval_result_path.read_text(
            encoding="utf-8"
        )
    )

    require(
        trainval["run_id"] == run_id,
        "Train/validation result run_id mismatch."
    )

    require(
        int(trainval["split_seed"]) == split_seed,
        "Train/validation result split_seed mismatch."
    )

    require(
        int(trainval["model_seed"]) == model_seed,
        "Train/validation result model_seed mismatch."
    )

    require(
        str(trainval["architecture"]).lower() == architecture,
        "Train/validation result architecture mismatch."
    )

    require(
        str(trainval["config_id"]) == config_id,
        "Train/validation result config_id mismatch."
    )

    require(
        trainval["mode"] == "production",
        "Train/validation result is not production."
    )

    require(
        trainval["reportable"] is True,
        "Train/validation result not reportable."
    )

    require(
        trainval["test_loader_constructed"] is False,
        "Train/validation result previously constructed test loader."
    )

    require(
        trainval["test_predictions_computed"] is False,
        "Train/validation result previously computed test predictions."
    )

    require(
        trainval["test_metrics_computed"] is False,
        "Train/validation result previously computed test metrics."
    )

    require(
        sha256(checkpoint_path)
        == trainval["checkpoint_sha256"],
        "Selected checkpoint SHA mismatch."
    )

    threshold = float(
        trainval["validation_threshold"]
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
        "Frozen threshold is not on validation grid."
    )

    split_manifest = locate_split_manifest(
        split_seed
    )

    median_path = locate_medians(
        split_seed
    )

    scaler_path = locate_scaler(
        split_seed
    )

    medians = load_medians(
        median_path
    )

    scaler_mean, scaler_scale = load_scaler(
        scaler_path
    )

    seq = np.load(
        NPZ_PATH,
        mmap_mode="r",
    )

    drive_id = seq["drive_id"]
    unique_serials = seq["unique_serials"]
    y = seq["y"]

    test_drive_indices = load_test_drive_indices(
        split_manifest,
        unique_serials,
    )

    X = np.load(
        X_PATH,
        mmap_mode="r",
    )

    require(
        len(X) == len(y) == len(drive_id),
        "Sequence-array length mismatch."
    )

    require(
        len(unique_serials) == 81173,
        f"Expected 81,173 unique serials, got {len(unique_serials)}"
    )

    require(
        int(np.min(drive_id)) >= 0
        and int(np.max(drive_id)) < len(unique_serials),
        "NPZ drive_id is not compatible with unique_serials indexing."
    )

    test_mask = np.isin(
        drive_id,
        test_drive_indices,
    )

    test_indices = np.flatnonzero(
        test_mask
    )

    require(
        len(test_indices) > 0,
        "No test sequences."
    )

    y_test = np.asarray(
        y[test_indices],
        dtype=np.int8,
    )

    n_test_positive_sequences = int(
        y_test.sum()
    )

    # Official drive-level failed count is already frozen by the split
    # construction. We do NOT infer failed drives from sequence y.
    split_df = pd.read_csv(
        split_manifest
    )

    partition_col = next(
        c for c in ["partition", "split", "subset"]
        if c in split_df.columns
    )

    test_rows = split_df[
        split_df[partition_col]
        .astype(str)
        .str.lower()
        == "test"
    ]

    failed_col = next(
        (
            c for c in [
                "failed",
                "failure",
                "is_failed",
                "failure_label"
            ]
            if c in test_rows.columns
        ),
        None,
    )

    require(
        failed_col is not None,
        f"Cannot identify official failure-label column "
        f"in {split_manifest}"
    )

    n_test_failed_drives = int(
        test_rows[failed_col]
        .astype(int)
        .sum()
    )

    require(
        n_test_failed_drives == 214,
        f"Expected 214 failed test drives, got "
        f"{n_test_failed_drives}"
    )

    dataset = TestDataset(
        X=X,
        y=y,
        indices=test_indices,
        medians=medians,
        mean=scaler_mean,
        scale=scaler_scale,
    )

    loader = DataLoader(
        dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    frozen = load_frozen_harness()

    model, parameter_count = build_model(
        frozen,
        architecture,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        # Permit direct state_dict only.
        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(device)
    model.eval()

    probs = []
    labels = []

    torch.cuda.reset_peak_memory_stats(
        device
    )

    start = time.time()

    with torch.inference_mode():

        for xb, yb in loader:

            xb = xb.to(
                device,
                non_blocking=True,
            )

            logits = model(xb).view(-1)

            p = torch.sigmoid(
                logits
            )

            probs.append(
                p.detach()
                .cpu()
                .numpy()
            )

            labels.append(
                yb.numpy()
            )

    eval_seconds = (
        time.time() - start
    )

    probs = np.concatenate(probs)
    labels = np.concatenate(labels).astype(np.int8)

    require(
        len(probs) == len(test_indices),
        "Prediction count mismatch."
    )

    require(
        np.array_equal(labels, y_test),
        "Loader labels differ from frozen test labels."
    )

    require(
        np.isfinite(probs).all(),
        "Non-finite test probabilities."
    )

    require(
        np.all((probs >= 0) & (probs <= 1)),
        "Test probabilities outside [0,1]."
    )

    # ================================================================
    # E5 BOOTSTRAP REPAIR:
    # Persist evaluation-only held-out predictions.
    #
    # No model/checkpoint/threshold/preprocessing selection occurs here.
    # These arrays are written only after the original evaluator's
    # probability integrity checks have passed.
    # ================================================================
    bootstrap_dir = (
        ROOT
        / "e5_bootstrap_repair"
        / "predictions"
    )
    bootstrap_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    bootstrap_path = (
        bootstrap_dir
        / f"{run_id}_test_predictions.npz"
    )

    np.savez_compressed(
        bootstrap_path,
        test_indices=np.asarray(
            test_indices,
            dtype=np.int64
        ),
        drive_id=np.asarray(
            drive_id[test_indices],
            dtype=np.int32
        ),
        y_true=np.asarray(
            y[test_indices],
            dtype=np.uint8
        ),
        probs=np.asarray(
            probs,
            dtype=np.float32
        ),
    )

    print(
        "BOOTSTRAP PREDICTIONS:",
        bootstrap_path
    )
    print(
        "BOOTSTRAP PREDICTION SHA256:",
        sha256(bootstrap_path)
    )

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
        "brier": float(
            brier_score_loss(
                labels,
                probs,
            )
        ),
    }

    for k, v in metrics.items():
        require(
            math.isfinite(v),
            f"Non-finite test metric {k}"
        )

    out_dir = OUT_ROOT / run_id

    require(
        not out_dir.exists(),
        f"Test output already exists for {run_id}. "
        "Automatic overwrite/rerun is forbidden."
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    result = {
        "run_id": run_id,
        "architecture": architecture,
        "config_id": config_id,
        "split_seed": split_seed,
        "model_seed": model_seed,

        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "accuracy": metrics["accuracy"],
        "brier": metrics["brier"],

        "threshold": threshold,

        "n_test_sequences": int(
            len(test_indices)
        ),

        "n_test_failed_drives":
            n_test_failed_drives,

        "n_test_positive_sequences":
            n_test_positive_sequences,

        # Pure training-only wall-clock time was not persisted by the
        # frozen production harness. trainval_seconds includes training,
        # validation, checkpoint-selection work, checkpoint restoration,
        # validation-threshold selection, and final validation metrics.
        # Do not relabel it as train_seconds.
        "train_seconds": None,
        "train_seconds_available": False,
        "train_seconds_unavailable_reason":
            "Frozen production harness did not persist training-only "
            "wall-clock time; trainval_seconds includes validation and "
            "post-training validation-selection work.",

        "trainval_seconds": float(
            trainval["trainval_seconds"]
        ),

        "test_eval_seconds":
            float(eval_seconds),

        "parameter_count":
            int(parameter_count),

        "peak_gpu_memory_gib":
            float(
                torch.cuda.max_memory_allocated(device)
                / (1024 ** 3)
            ),

        "checkpoint_sha256":
            sha256(checkpoint_path),

        "trainval_result_sha256":
            sha256(trainval_result_path),

        "split_manifest_sha256":
            sha256(split_manifest),

        "median_file_sha256":
            sha256(median_path),

        "scaler_sha256":
            sha256(scaler_path),

        "test_used_for_training": False,
        "test_used_for_checkpoint_selection": False,
        "test_used_for_threshold_selection": False,
        "test_used_for_preprocessing_fit": False,
        "test_used_for_rerun_selection": False,

        "evaluation_only": True,
    }

    result_path = (
        out_dir / "test_result.json"
    )

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 78)
    print("HELD-OUT TEST EVALUATION COMPLETE")
    print("=" * 78)

    print("Architecture:", architecture)
    print("Split seed:", split_seed)
    print("Model seed:", model_seed)
    print("Test sequences:", len(test_indices))
    print("Test failed drives:", n_test_failed_drives)
    print("Test positive sequences:", n_test_positive_sequences)
    print("Frozen threshold:", threshold)
    print("PR-AUC:", metrics["pr_auc"])
    print("ROC-AUC:", metrics["roc_auc"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("F1:", metrics["f1"])
    print("Accuracy:", metrics["accuracy"])
    print("Brier:", metrics["brier"])
    print("Result SHA256:", sha256(result_path))
    print()
    print("MODEL UPDATED: NO")
    print("CHECKPOINT UPDATED: NO")
    print("THRESHOLD UPDATED: NO")
    print("PREPROCESSING UPDATED: NO")


if __name__ == "__main__":
    main()
