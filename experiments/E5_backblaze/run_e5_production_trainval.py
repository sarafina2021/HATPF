#!/usr/bin/env python3

from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    brier_score_loss,
)


# ======================================================================
# PATHS / FROZEN ARTIFACTS
# ======================================================================

ROOT = Path.cwd()

NPZ_PATH = (
    Path.home()
    / "hatpf_rebuild_2016"
    / "rebuild_outputs"
    / "sequences_official_2016.npz"
)

X_PATH = (
    Path.home()
    / "FLCODES"
    / "anchor-1"
    / "E3_tuning_parity"
    / "e3_memmap"
    / "X.npy"
)

MANIFEST_PATH = (
    ROOT
    / "e5_protocol"
    / "E5_100run_manifest.csv"
)

SCALER_ROOT = (
    ROOT
    / "e5_preprocessing"
    / "scalers"
)

OUT_ROOT = (
    ROOT
    / "e5_training"
    / "runs"
)

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


EXPECTED_MANIFEST_SHA = (
    "596ecb4bfb0f839957eece208b657b0d20ab973f60bc49a962c9d2a771e3ad00"
)

EXPECTED_X_SHA = (
    "158106e1c77479b3251586bd0327c0bba735f4f6661336902482c0bb7956d705"
)

CHECKPOINT_TOLERANCE = 1e-6
GRAD_CLIP = 1.0
EARLY_STOP_PATIENCE = 5

THRESHOLDS = np.linspace(
    0.05,
    0.95,
    181,
    dtype=np.float64,
)


# ======================================================================
# UTILITIES
# ======================================================================

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for b in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(b)

    return h.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def trailing3_score(values):
    if not values:
        raise RuntimeError(
            "Cannot compute trailing score from empty history."
        )

    return float(
        np.mean(values[-3:])
    )


# ======================================================================
# DATASET
# ======================================================================

class SequenceDataset(Dataset):

    def __init__(
        self,
        X,
        y,
        indices,
        median,
        mean,
        scale,
    ):
        self.X = X
        self.y = y
        self.indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        self.median = np.asarray(
            median,
            dtype=np.float32,
        )

        self.mean = np.asarray(
            mean,
            dtype=np.float32,
        )

        self.scale = np.asarray(
            scale,
            dtype=np.float32,
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):

        idx = int(
            self.indices[i]
        )

        x = np.asarray(
            self.X[idx],
            dtype=np.float32,
        ).copy()

        missing = np.isnan(x)

        if np.any(missing):
            r, c = np.where(missing)
            x[r, c] = self.median[c]

        x = (
            x
            - self.mean[None, :]
        ) / self.scale[None, :]

        if not np.all(
            np.isfinite(x)
        ):
            raise RuntimeError(
                f"Non-finite transformed sequence at index {idx}."
            )

        target = np.float32(
            self.y[idx]
        )

        return (
            torch.from_numpy(x),
            torch.tensor(
                target,
                dtype=torch.float32,
            ),
        )


# ======================================================================
# MODELS
# ======================================================================

class SpecializedLSTM(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_size,
        num_layers,
        dropout,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=(
                dropout
                if num_layers > 1
                else 0.0
            ),
        )

        self.norm = nn.LayerNorm(
            hidden_size
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            hidden_size,
            1,
        )

    def forward(self, x):

        _, (h_n, _) = self.lstm(x)

        h = h_n[-1]

        h = self.norm(h)

        h = self.dropout(h)

        return (
            self.classifier(h)
            .squeeze(-1)
        )


class SinusoidalPositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_len=512,
    ):
        super().__init__()

        pe = torch.zeros(
            max_len,
            d_model,
        )

        position = torch.arange(
            0,
            max_len,
            dtype=torch.float32,
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32,
            )
            * (
                -math.log(10000.0)
                / d_model
            )
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        self.register_buffer(
            "pe",
            pe.unsqueeze(0),
            persistent=False,
        )

    def forward(self, x):

        return (
            x
            + self.pe[
                :,
                :x.size(1),
                :
            ]
        )


class HomogeneousTransformer(nn.Module):

    def __init__(
        self,
        input_dim,
        d_model,
        nhead,
        num_layers,
        dim_feedforward,
        dropout,
    ):
        super().__init__()

        self.input_adapter = nn.Linear(
            input_dim,
            d_model,
        )

        self.positional = (
            SinusoidalPositionalEncoding(
                d_model=d_model,
                max_len=128,
            )
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(
            d_model
        )

        self.classifier = nn.Linear(
            d_model,
            1,
        )

    def forward(self, x):

        z = self.input_adapter(x)

        z = self.positional(z)

        z = self.encoder(z)

        z = z.mean(dim=1)

        z = self.norm(z)

        return (
            self.classifier(z)
            .squeeze(-1)
        )


# ======================================================================
# PREDICTION / METRICS
# ======================================================================

@torch.no_grad()
def predict(
    model,
    loader,
    device,
):

    model.eval()

    ys = []
    probs = []

    for x, y in loader:

        x = x.to(
            device,
            non_blocking=True,
        )

        logits = model(x)

        p = torch.sigmoid(
            logits
        )

        ys.append(
            y.numpy()
        )

        probs.append(
            p.cpu().numpy()
        )

    y = np.concatenate(ys)
    p = np.concatenate(probs)

    return y, p


def choose_threshold(
    y,
    p,
):

    best_threshold = None
    best_f1 = -1.0

    for threshold in THRESHOLDS:

        pred = (
            p >= threshold
        ).astype(np.uint8)

        f1 = f1_score(
            y,
            pred,
            zero_division=0,
        )

        if f1 > best_f1:
            best_f1 = float(f1)
            best_threshold = float(
                threshold
            )

    return (
        best_threshold,
        best_f1,
    )


def metric_bundle(
    y,
    p,
    threshold,
):

    pred = (
        p >= threshold
    ).astype(np.uint8)

    return {
        "pr_auc":
            float(
                average_precision_score(
                    y,
                    p,
                )
            ),

        "roc_auc":
            float(
                roc_auc_score(
                    y,
                    p,
                )
            ),

        "accuracy":
            float(
                accuracy_score(
                    y,
                    pred,
                )
            ),

        "precision":
            float(
                precision_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "recall":
            float(
                recall_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "f1":
            float(
                f1_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "brier":
            float(
                brier_score_loss(
                    y,
                    p,
                )
            ),
    }


# ======================================================================
# SMOKE SUBSET
# ======================================================================

def make_smoke_subset(
    indices,
    y,
    max_pos,
    max_neg,
):

    labels = y[indices]

    pos = indices[
        labels == 1
    ]

    neg = indices[
        labels == 0
    ]

    if len(pos) == 0:
        raise RuntimeError(
            "Smoke partition contains zero positives."
        )

    selected = np.concatenate([
        pos[:max_pos],
        neg[:max_neg],
    ])

    return np.sort(
        selected
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        required=True,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "smoke",
            "production",
        ],
        required=True,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    args = parser.parse_args()


    # ------------------------------------------------------------------
    # Frozen artifact integrity
    # ------------------------------------------------------------------

    if sha256(MANIFEST_PATH) != EXPECTED_MANIFEST_SHA:
        raise RuntimeError(
            "Frozen E5 manifest hash mismatch."
        )

    if sha256(X_PATH) != EXPECTED_X_SHA:
        raise RuntimeError(
            "Frozen sequence memmap hash mismatch."
        )


    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    selected = manifest[
        manifest["run_id"]
        == args.run_id
    ]

    if len(selected) != 1:
        raise RuntimeError(
            f"Expected exactly one manifest row for {args.run_id}."
        )

    row = selected.iloc[0]

    split_seed = int(
        row["split_seed"]
    )

    model_seed = int(
        row["training_seed"]
    )

    architecture = str(
        row["architecture"]
    )

    config_id = str(
        row["config_id"]
    )


    print("=" * 78)
    print("E5 TRAIN/VALIDATION HARNESS")
    print("=" * 78)

    print("Run ID:", args.run_id)
    print("Mode:", args.mode)
    print("Split seed:", split_seed)
    print("Model seed:", model_seed)
    print("Architecture:", architecture)
    print("Config:", config_id)

    print(
        "TEST ACCESS:",
        "FORBIDDEN / NOT CONSTRUCTED",
    )


    # ------------------------------------------------------------------
    # Reproducibility
    # ------------------------------------------------------------------

    seed_everything(
        model_seed
    )


    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------

    if (
        args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    device = torch.device(
        args.device
    )

    if device.type == "cuda":
        torch.cuda.set_device(
            device
        )

        torch.cuda.reset_peak_memory_stats(
            device
        )

        print(
            "GPU:",
            torch.cuda.get_device_name(
                device
            ),
        )


    # ------------------------------------------------------------------
    # Load source arrays
    # ------------------------------------------------------------------

    X = np.load(
        X_PATH,
        mmap_mode="r",
    )

    z = np.load(
        NPZ_PATH,
        allow_pickle=True,
    )

    y = np.asarray(
        z["y"],
        dtype=np.uint8,
    )

    drive_id = np.asarray(
        z["drive_id"],
        dtype=np.int32,
    )

    serials = np.asarray(
        z["unique_serials"]
    ).astype(str)


    # ------------------------------------------------------------------
    # Build train/validation sequence membership
    #
    # Deliberately no test index is constructed.
    # ------------------------------------------------------------------

    split_path = (
        ROOT
        / "e5_splits"
        / f"drive_split_seed_{split_seed}.csv"
    )

    split = pd.read_csv(
        split_path,
        dtype={
            "serial_number": str,
            "partition": str,
        },
    )

    serial_to_id = {
        s: i
        for i, s
        in enumerate(serials)
    }

    split["drive_id"] = (
        split["serial_number"]
        .map(serial_to_id)
    )

    if split["drive_id"].isna().any():
        raise RuntimeError(
            "Unmapped drive serial."
        )

    train_drive_mask = np.zeros(
        len(serials),
        dtype=bool,
    )

    val_drive_mask = np.zeros(
        len(serials),
        dtype=bool,
    )

    train_ids = (
        split.loc[
            split["partition"] == "train",
            "drive_id",
        ]
        .astype(int)
        .to_numpy()
    )

    val_ids = (
        split.loc[
            split["partition"] == "val",
            "drive_id",
        ]
        .astype(int)
        .to_numpy()
    )

    train_drive_mask[
        train_ids
    ] = True

    val_drive_mask[
        val_ids
    ] = True

    train_indices = np.flatnonzero(
        train_drive_mask[
            drive_id
        ]
    )

    val_indices = np.flatnonzero(
        val_drive_mask[
            drive_id
        ]
    )


    expected_train = int(
        row["train_sequences"]
    )

    expected_val = int(
        row["val_sequences"]
    )

    if len(train_indices) != expected_train:
        raise RuntimeError(
            f"Train sequence mismatch: "
            f"{len(train_indices):,} != {expected_train:,}"
        )

    if len(val_indices) != expected_val:
        raise RuntimeError(
            f"Validation sequence mismatch: "
            f"{len(val_indices):,} != {expected_val:,}"
        )


    # ------------------------------------------------------------------
    # Smoke mode reduces train / validation only.
    # Never a reportable performance experiment.
    # ------------------------------------------------------------------

    if args.mode == "smoke":

        train_indices = (
            make_smoke_subset(
                train_indices,
                y,
                max_pos=4096,
                max_neg=65536,
            )
        )

        val_indices = (
            make_smoke_subset(
                val_indices,
                y,
                max_pos=1024,
                max_neg=16384,
            )
        )

        max_epochs = 1

        print(
            "SMOKE MODE: NON-REPORTABLE SUBSETS"
        )

    else:

        max_epochs = int(
            row["max_epochs"]
        )


    print(
        "Train sequences:",
        f"{len(train_indices):,}",
    )

    print(
        "Validation sequences:",
        f"{len(val_indices):,}",
    )

    print(
        "Train positives:",
        f"{int(y[train_indices].sum()):,}",
    )

    print(
        "Validation positives:",
        f"{int(y[val_indices].sum()):,}",
    )


    # ------------------------------------------------------------------
    # Frozen split-local scaler
    # ------------------------------------------------------------------

    scaler_path = (
        SCALER_ROOT
        / f"scaler_seed_{split_seed}.npz"
    )

    scaler = np.load(
        scaler_path
    )

    median = np.asarray(
        scaler["median"],
        dtype=np.float32,
    )

    mean = np.asarray(
        scaler["mean"],
        dtype=np.float32,
    )

    scale = np.asarray(
        scaler["scale"],
        dtype=np.float32,
    )


    # ------------------------------------------------------------------
    # Datasets/loaders
    # ------------------------------------------------------------------

    train_ds = SequenceDataset(
        X,
        y,
        train_indices,
        median,
        mean,
        scale,
    )

    val_ds = SequenceDataset(
        X,
        y,
        val_indices,
        median,
        mean,
        scale,
    )


    batch_size = int(
        row["batch_size"]
    )

    loader_generator = (
        torch.Generator()
    )

    loader_generator.manual_seed(
        model_seed
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=max(
            batch_size,
            1024,
        ),
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )


    # ------------------------------------------------------------------
    # Exact E3-selected architecture
    # ------------------------------------------------------------------

    if architecture == "lstm":

        model = SpecializedLSTM(
            input_dim=23,
            hidden_size=int(
                row["hidden_size"]
            ),
            num_layers=int(
                row["num_layers"]
            ),
            dropout=float(
                row["dropout"]
            ),
        )

    elif architecture == "transformer":

        model = HomogeneousTransformer(
            input_dim=23,
            d_model=int(
                row["d_model"]
            ),
            nhead=int(
                row["nhead"]
            ),
            num_layers=int(
                row["num_layers"]
            ),
            dim_feedforward=int(
                row["dim_feedforward"]
            ),
            dropout=float(
                row["dropout"]
            ),
        )

    else:
        raise RuntimeError(
            f"Unknown architecture: {architecture}"
        )

    model = model.to(
        device
    )


    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "Parameters:",
        f"{parameter_count:,}",
    )


    # ------------------------------------------------------------------
    # Frozen training semantics
    # ------------------------------------------------------------------

    pos_weight = float(
        row["pos_weight"]
    )

    criterion = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                [pos_weight],
                dtype=torch.float32,
                device=device,
            )
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(
            row["learning_rate"]
        ),
        weight_decay=float(
            row["weight_decay"]
        ),
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
        )
    )


    # ------------------------------------------------------------------
    # Run directories
    # ------------------------------------------------------------------

    run_dir = (
        OUT_ROOT
        / (
            args.run_id
            + (
                "_SMOKE"
                if args.mode == "smoke"
                else ""
            )
        )
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        run_dir
        / "selected_checkpoint.pt"
    )

    result_path = (
        run_dir
        / "trainval_result.json"
    )


    # ------------------------------------------------------------------
    # Train + validation
    # ------------------------------------------------------------------

    raw_val_history = []

    best_smoothed = -float(
        "inf"
    )

    best_state = None
    best_epoch = None
    best_raw_val_pr_auc = None

    epochs_without_improvement = 0

    history = []

    run_start = time.time()

    for epoch in range(
        1,
        max_epochs + 1,
    ):

        epoch_start = time.time()

        model.train()

        running_loss = 0.0
        seen = 0

        for x, target in train_loader:

            x = x.to(
                device,
                non_blocking=True,
            )

            target = target.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(x)

            loss = criterion(
                logits,
                target,
            )

            if not torch.isfinite(
                loss
            ):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP,
            )

            optimizer.step()

            n = int(
                target.size(0)
            )

            running_loss += (
                float(loss.item())
                * n
            )

            seen += n


        train_loss = (
            running_loss
            / seen
        )


        val_y, val_prob = predict(
            model,
            val_loader,
            device,
        )

        raw_val_pr_auc = float(
            average_precision_score(
                val_y,
                val_prob,
            )
        )

        raw_val_history.append(
            raw_val_pr_auc
        )

        smoothed_score = (
            trailing3_score(
                raw_val_history
            )
        )


        # Scheduler preserves E3 semantics:
        # RAW validation PR-AUC.
        scheduler.step(
            raw_val_pr_auc
        )


        improved = (
            smoothed_score
            > best_smoothed
            + CHECKPOINT_TOLERANCE
        )


        if improved:

            best_smoothed = float(
                smoothed_score
            )

            best_raw_val_pr_auc = float(
                raw_val_pr_auc
            )

            best_epoch = int(
                epoch
            )

            best_state = {
                k:
                    v.detach()
                    .cpu()
                    .clone()

                for k, v
                in model.state_dict().items()
            }

            torch.save(
                {
                    "run_id":
                        args.run_id,

                    "mode":
                        args.mode,

                    "epoch":
                        best_epoch,

                    "best_smoothed_score":
                        best_smoothed,

                    "raw_val_pr_auc_at_selection":
                        best_raw_val_pr_auc,

                    "model_state_dict":
                        best_state,
                },
                checkpoint_path,
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1


        epoch_seconds = (
            time.time()
            - epoch_start
        )


        history.append({
            "epoch":
                epoch,

            "train_loss":
                float(train_loss),

            "raw_val_pr_auc":
                raw_val_pr_auc,

            "trailing3_score":
                smoothed_score,

            "checkpoint_improved":
                bool(improved),

            "learning_rate":
                float(
                    optimizer.param_groups[
                        0
                    ]["lr"]
                ),

            "epoch_seconds":
                float(
                    epoch_seconds
                ),
        })


        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_loss:.6f} | "
            f"raw val PR-AUC={raw_val_pr_auc:.8f} | "
            f"S_e={smoothed_score:.8f} | "
            f"improved={improved} | "
            f"lr={optimizer.param_groups[0]['lr']:.8g}"
        )


        if (
            epochs_without_improvement
            >= EARLY_STOP_PATIENCE
        ):
            print(
                "Early stopping."
            )
            break


    # ------------------------------------------------------------------
    # Restore selected checkpoint
    # ------------------------------------------------------------------

    if best_state is None:
        raise RuntimeError(
            "No selected checkpoint produced."
        )

    model.load_state_dict(
        best_state
    )


    # ------------------------------------------------------------------
    # Final validation / threshold selection
    #
    # Still NO test access.
    # ------------------------------------------------------------------

    selected_val_y, selected_val_prob = (
        predict(
            model,
            val_loader,
            device,
        )
    )

    restored_val_pr_auc = float(
        average_precision_score(
            selected_val_y,
            selected_val_prob,
        )
    )

    threshold, selected_val_f1 = (
        choose_threshold(
            selected_val_y,
            selected_val_prob,
        )
    )

    val_metrics = metric_bundle(
        selected_val_y,
        selected_val_prob,
        threshold,
    )


    elapsed = (
        time.time()
        - run_start
    )


    if device.type == "cuda":

        peak_gpu_gib = float(
            torch.cuda.max_memory_allocated(
                device
            )
            / (1024 ** 3)
        )

    else:

        peak_gpu_gib = 0.0


    result = {
        "run_id":
            args.run_id,

        "mode":
            args.mode,

        "reportable":
            False
            if args.mode == "smoke"
            else True,

        "architecture":
            architecture,

        "config_id":
            config_id,

        "split_seed":
            split_seed,

        "model_seed":
            model_seed,

        "train_sequences_used":
            int(
                len(train_indices)
            ),

        "validation_sequences_used":
            int(
                len(val_indices)
            ),

        "epochs_requested":
            int(
                max_epochs
            ),

        "epochs_completed":
            int(
                len(history)
            ),

        "selected_epoch":
            int(
                best_epoch
            ),

        "best_trailing3_score":
            float(
                best_smoothed
            ),

        "raw_val_pr_auc_at_selected_epoch":
            float(
                best_raw_val_pr_auc
            ),

        "restored_val_pr_auc":
            float(
                restored_val_pr_auc
            ),

        "validation_threshold":
            float(
                threshold
            ),

        "validation_metrics":
            val_metrics,

        "pos_weight":
            pos_weight,

        "parameter_count":
            int(
                parameter_count
            ),

        "trainval_seconds":
            float(
                elapsed
            ),

        "peak_gpu_memory_gib":
            peak_gpu_gib,

        "checkpoint_file":
            str(
                checkpoint_path
            ),

        "checkpoint_sha256":
            sha256(
                checkpoint_path
            ),

        "test_loader_constructed":
            False,

        "test_predictions_computed":
            False,

        "test_metrics_computed":
            False,

        "history":
            history,
    }


    result_path.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )


    print("\n" + "=" * 78)
    print("TRAIN/VALIDATION PHASE COMPLETE")
    print("=" * 78)

    print(
        "Selected epoch:",
        best_epoch,
    )

    print(
        "Selected trailing-3 score:",
        f"{best_smoothed:.10f}",
    )

    print(
        "Restored validation PR-AUC:",
        f"{restored_val_pr_auc:.10f}",
    )

    print(
        "Validation threshold:",
        threshold,
    )

    print(
        "Checkpoint SHA256:",
        sha256(
            checkpoint_path
        ),
    )

    print(
        "Result SHA256:",
        sha256(
            result_path
        ),
    )

    print(
        "TEST LOADER CONSTRUCTED:",
        "NO",
    )

    print(
        "TEST PREDICTIONS:",
        "NO",
    )

    print(
        "TEST METRICS:",
        "NO",
    )


if __name__ == "__main__":
    main()
