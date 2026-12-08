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
    f1_score,
)


# ============================================================
# FROZEN PATHS
# ============================================================

X_PATH = Path(
    "e3_memmap/X.npy"
)

NPZ_PATH = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

MANIFEST_PATH = Path(
    "drive_split_manifest.csv"
)

PROXY_PATH = Path(
    "E3_tuning_proxy_indices.npz"
)

SCALER_PATH = Path(
    "E3_train_only_scaler.npz"
)

CONFIG_PATH = Path(
    "E3_config_manifest.csv"
)

PROTOCOL_PATH = Path(
    "E3_training_protocol.csv"
)

OUTPUT_DIR = Path(
    "smoke_results"
)


# ============================================================
# FROZEN HASHES
# ============================================================

EXPECTED_MANIFEST_SHA256 = (
    "e517776af45d70c965043335cee945bb43c45db345f6fe632aa5a4417afcdb89"
)

EXPECTED_PROXY_SHA256 = (
    "a23ca57c5d38bda3909c50cb07f3546aafe80303f37d413d445c4ff12203f96b"
)

EXPECTED_SCALER_SHA256 = (
    "271b6f1332e992b87154b50f60a4556e43f234cd7b986f0324e14e8b6976c82e"
)

EXPECTED_CONFIG_SHA256 = (
    "c7d63c3fd1b7ca8a655cebbff8c04c954549e81913d534e6f606687e4888e843"
)

EXPECTED_PROTOCOL_SHA256 = (
    "7f8ee48919ec579dd8697471aab9c248d4e2c284834d9cba878bc94c6655021b"
)

EXPECTED_X_RECORDED_SHA256 = (
    "158106e1c77479b3251586bd0327c0bba735f4f6661336902482c0bb7956d705"
)


# ============================================================
# FROZEN POPULATION COUNTS
# ============================================================

EXPECTED_TOTAL = 23_249_497

EXPECTED_PROXY_TOTAL = 323_493
EXPECTED_PROXY_POSITIVES = 6_343
EXPECTED_PROXY_NEGATIVES = 317_150

EXPECTED_VAL_TOTAL = 3_481_480
EXPECTED_VAL_POSITIVES = 1_375
EXPECTED_VAL_NEGATIVES = 3_480_105

POS_WEIGHT = 50.0

WINDOW_LENGTH = 14
FEATURE_COUNT = 23

EARLY_STOP_PATIENCE = 5
GRAD_CLIP_NORM = 1.0

CHECKPOINT_TOLERANCE = 1e-6


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def seed_everything(seed: int):
    """
    Historical reproducibility semantics.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ[
        "PYTHONHASHSEED"
    ] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_threshold_by_validation_f1(
    y_true,
    y_prob,
):
    """
    Historical validation-F1 operating-threshold rule.
    """

    thresholds = np.linspace(
        0.05,
        0.95,
        181,
    )

    scores = [
        f1_score(
            y_true,
            (y_prob >= t).astype(int),
            zero_division=0,
        )
        for t in thresholds
    ]

    return float(
        thresholds[
            int(np.argmax(scores))
        ]
    )


# ============================================================
# DATASET
# ============================================================

class FrozenSequenceDataset(Dataset):
    """
    Reads raw E1 sequences from read-only X.npy memmap.

    Per sample:
      1. copy raw float32 [14,23] sequence
      2. replace NaN using train-drive-only medians
      3. apply frozen train-sequence-only StandardScaler
      4. return float32 tensor and frozen label

    No transformed validation or training tensor is materialized.
    """

    def __init__(
        self,
        x_memmap,
        labels,
        indices,
        medians,
        scaler_mean,
        scaler_scale,
    ):
        self.x = x_memmap
        self.y = labels
        self.indices = np.asarray(
            indices,
            dtype=np.int64,
        )

        # StandardScaler historically transformed float32
        # sequence tensors. Use float32 working parameters so
        # arithmetic remains in the same representation.
        self.medians = np.asarray(
            medians,
            dtype=np.float32,
        )

        self.mean = np.asarray(
            scaler_mean,
            dtype=np.float32,
        )

        self.scale = np.asarray(
            scaler_scale,
            dtype=np.float32,
        )

        assert self.medians.shape == (
            FEATURE_COUNT,
        )

        assert self.mean.shape == (
            FEATURE_COUNT,
        )

        assert self.scale.shape == (
            FEATURE_COUNT,
        )

        assert np.all(
            np.isfinite(self.medians)
        )

        assert np.all(
            np.isfinite(self.mean)
        )

        assert np.all(
            np.isfinite(self.scale)
        )

        assert np.all(
            self.scale > 0
        )

    def __len__(self):
        return len(
            self.indices
        )

    def __getitem__(self, item):
        source_idx = int(
            self.indices[item]
        )

        # Explicit writable float32 copy from read-only memmap.
        arr = np.array(
            self.x[source_idx],
            dtype=np.float32,
            copy=True,
        )

        if arr.shape != (
            WINDOW_LENGTH,
            FEATURE_COUNT,
        ):
            raise RuntimeError(
                f"Unexpected sequence shape: {arr.shape}"
            )

        nan_mask = np.isnan(
            arr
        )

        if nan_mask.any():
            rows, cols = np.where(
                nan_mask
            )

            arr[
                rows,
                cols,
            ] = self.medians[
                cols
            ]

        # Preserve historical feature-wise StandardScaler
        # semantics while operating on float32 sequence data.
        arr -= self.mean
        arr /= self.scale

        if not np.all(
            np.isfinite(arr)
        ):
            raise RuntimeError(
                f"Non-finite transformed sequence at source index "
                f"{source_idx}"
            )

        label = np.float32(
            self.y[source_idx]
        )

        return (
            torch.from_numpy(arr),
            torch.tensor(
                label,
                dtype=torch.float32,
            ),
        )


# ============================================================
# HISTORICAL HARDWARE LSTM
# ============================================================

class HardwareLSTM(nn.Module):
    """
    Historical Backblaze category-specific LSTM semantics.

    E3 freezes:
      bidirectional=False
    """

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        num_layers=2,
        dropout=0.2,
        bidirectional=False,
    ):
        super().__init__()

        self.bidirectional = (
            bidirectional
        )

        lstm_dropout = (
            dropout
            if num_layers > 1
            else 0.0
        )

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
            bidirectional=bidirectional,
        )

        output_dim = (
            hidden_dim
            * (
                2
                if bidirectional
                else 1
            )
        )

        self.norm = nn.LayerNorm(
            output_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            output_dim,
            1,
        )

    def forward(self, x):
        output, (h_n, c_n) = (
            self.lstm(x)
        )

        if self.bidirectional:
            h = torch.cat(
                (
                    h_n[-2],
                    h_n[-1],
                ),
                dim=1,
            )
        else:
            h = h_n[-1]

        h = self.norm(h)
        h = self.dropout(h)

        return self.classifier(
            h
        ).squeeze(-1)


# ============================================================
# HISTORICAL TRANSFORMER
# ============================================================

class SinusoidalPositionalEncoding(
    nn.Module
):
    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
    ):
        super().__init__()

        position = torch.arange(
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
            )
            * (
                -math.log(10000.0)
                / d_model
            )
        )

        pe = torch.zeros(
            max_len,
            d_model,
        )

        pe[:, 0::2] = torch.sin(
            position
            * div_term
        )

        pe[:, 1::2] = torch.cos(
            position
            * div_term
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
            ]
        )


class HomogeneousTransformer(
    nn.Module
):
    """
    Historical homogeneous Transformer semantics for numeric
    Backblaze SMART sequences.
    """

    def __init__(
        self,
        numeric_dim,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_len=128,
    ):
        super().__init__()

        self.input_adapter = (
            nn.Linear(
                numeric_dim,
                d_model,
            )
        )

        self.positional = (
            SinusoidalPositionalEncoding(
                d_model=d_model,
                max_len=max_len,
            )
        )

        encoder_layer = (
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=
                    dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
        )

        self.encoder = (
            nn.TransformerEncoder(
                encoder_layer,
                num_layers=num_layers,
            )
        )

        self.norm = nn.LayerNorm(
            d_model
        )

        self.classifier = nn.Linear(
            d_model,
            1,
        )

    def forward(self, x):
        x = self.input_adapter(
            x
        )

        x = self.positional(
            x
        )

        x = self.encoder(
            x,
            src_key_padding_mask=None,
        )

        pooled = x.mean(
            dim=1
        )

        pooled = self.norm(
            pooled
        )

        return self.classifier(
            pooled
        ).squeeze(-1)


# ============================================================
# PREDICTION
# ============================================================

def predict(
    model,
    loader,
    device,
):
    model.eval()

    all_labels = []
    all_probs = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(
                device,
                non_blocking=True,
            )

            logits = model(
                x
            )

            probs = torch.sigmoid(
                logits
            )

            all_probs.append(
                probs
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32,
                    copy=False,
                )
            )

            all_labels.append(
                y
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.uint8,
                    copy=False,
                )
            )

    y_true = np.concatenate(
        all_labels
    )

    y_prob = np.concatenate(
        all_probs
    )

    return (
        y_true,
        y_prob,
    )


# ============================================================
# LOAD FROZEN ARTIFACTS
# ============================================================

def load_frozen_inputs():
    print(
        "\nVerifying frozen artifacts..."
    )

    checks = {
        "manifest":
            (
                MANIFEST_PATH,
                EXPECTED_MANIFEST_SHA256,
            ),

        "proxy":
            (
                PROXY_PATH,
                EXPECTED_PROXY_SHA256,
            ),

        "scaler":
            (
                SCALER_PATH,
                EXPECTED_SCALER_SHA256,
            ),

        "config":
            (
                CONFIG_PATH,
                EXPECTED_CONFIG_SHA256,
            ),

        "protocol":
            (
                PROTOCOL_PATH,
                EXPECTED_PROTOCOL_SHA256,
            ),
    }

    for name, (
        path,
        expected,
    ) in checks.items():

        actual = sha256_file(
            path
        )

        print(
            f"  {name:10s}: {actual}"
        )

        if actual != expected:
            raise RuntimeError(
                f"Frozen hash mismatch: {name}"
            )

    # We do not re-hash the 27.9 GiB X.npy on every run.
    # Its recorded frozen hash was established at Gate 4C.
    print(
        "  X.npy recorded:",
        EXPECTED_X_RECORDED_SHA256,
    )

    x_memmap = np.load(
        X_PATH,
        mmap_mode="r",
        allow_pickle=False,
    )

    assert isinstance(
        x_memmap,
        np.memmap,
    )

    assert x_memmap.shape == (
        EXPECTED_TOTAL,
        WINDOW_LENGTH,
        FEATURE_COUNT,
    )

    assert x_memmap.dtype == (
        np.float32
    )

    with np.load(
        NPZ_PATH,
        allow_pickle=False,
    ) as z:

        labels = np.asarray(
            z["y"],
            dtype=np.uint8,
        )

        drive_id = np.asarray(
            z["drive_id"],
            dtype=np.int32,
        )

        feature_names = np.asarray(
            z["feature_names"],
        )

    assert len(labels) == (
        EXPECTED_TOTAL
    )

    assert len(drive_id) == (
        EXPECTED_TOTAL
    )

    with np.load(
        PROXY_PATH,
        allow_pickle=False,
    ) as z:

        proxy_indices = np.asarray(
            z["proxy_indices"],
            dtype=np.int64,
        )

        proxy_labels_saved = np.asarray(
            z["proxy_labels"],
            dtype=np.uint8,
        )

    assert len(proxy_indices) == (
        EXPECTED_PROXY_TOTAL
    )

    assert int(
        proxy_labels_saved.sum()
    ) == EXPECTED_PROXY_POSITIVES

    assert np.array_equal(
        labels[
            proxy_indices
        ],
        proxy_labels_saved,
    )

    with np.load(
        SCALER_PATH,
        allow_pickle=False,
    ) as z:

        medians = np.asarray(
            z["median"]
        )

        scaler_mean = np.asarray(
            z["mean"]
        )

        scaler_scale = np.asarray(
            z["scale"]
        )

        scaler_features = np.asarray(
            z["feature_names"]
        )

        scaler_n = np.asarray(
            z["n_samples_seen"]
        ).reshape(-1)

    if len(scaler_n) != 1:
        raise RuntimeError(
            "Unexpected scaler n_samples_seen shape."
        )

    assert int(
        scaler_n[0]
    ) == 228_065_936

    assert np.array_equal(
        feature_names.astype(str),
        scaler_features.astype(str),
    )

    return (
        x_memmap,
        labels,
        drive_id,
        proxy_indices,
        medians,
        scaler_mean,
        scaler_scale,
    )


# ============================================================
# VALIDATION INDEX CONSTRUCTION
# ============================================================

def build_validation_indices(
    drive_id,
    labels,
    proxy_indices,
):
    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    manifest = (
        manifest
        .sort_values("drive_id")
        .reset_index(drop=True)
    )

    expected_ids = np.arange(
        len(manifest)
    )

    if not np.array_equal(
        manifest[
            "drive_id"
        ].to_numpy(),
        expected_ids,
    ):
        raise RuntimeError(
            "drive_id ordering mismatch."
        )

    split_by_drive = (
        manifest[
            "split"
        ]
        .astype(str)
        .to_numpy()
    )

    is_train_drive = (
        split_by_drive
        == "train"
    )

    is_val_drive = (
        split_by_drive
        == "val"
    )

    # Deliberately no test-drive mask is constructed.
    # E3 tuning does not need or access a test partition.

    if not np.all(
        is_train_drive[
            drive_id[
                proxy_indices
            ]
        ]
    ):
        raise RuntimeError(
            "Proxy contains a non-training drive."
        )

    sequence_is_val = (
        is_val_drive[
            drive_id
        ]
    )

    val_indices = np.flatnonzero(
        sequence_is_val
    ).astype(
        np.int64
    )

    val_y = labels[
        val_indices
    ]

    print(
        "\nValidation population:"
    )

    print(
        "  sequences:",
        f"{len(val_indices):,}",
    )

    print(
        "  positives:",
        f"{int(val_y.sum()):,}",
    )

    print(
        "  negatives:",
        f"{int((val_y == 0).sum()):,}",
    )

    assert len(
        val_indices
    ) == EXPECTED_VAL_TOTAL

    assert int(
        val_y.sum()
    ) == EXPECTED_VAL_POSITIVES

    assert int(
        (val_y == 0).sum()
    ) == EXPECTED_VAL_NEGATIVES

    return val_indices


# ============================================================
# CONFIGURATION
# ============================================================

def load_config(
    architecture,
    config_id,
):
    configs = pd.read_csv(
        CONFIG_PATH
    )

    selected = configs[
        (
            configs[
                "architecture"
            ]
            == architecture
        )
        &
        (
            configs[
                "config_id"
            ]
            == config_id
        )
    ]

    if len(selected) != 1:
        raise RuntimeError(
            f"Expected exactly one row for "
            f"{architecture}/{config_id}; "
            f"found {len(selected)}."
        )

    return selected.iloc[0]


# ============================================================
# TRAIN ONE E3 RUN
# ============================================================

def train_one_run(
    architecture,
    config_id,
    seed,
    epochs,
    x_memmap,
    labels,
    proxy_indices,
    val_indices,
    medians,
    scaler_mean,
    scaler_scale,
):
    seed_everything(
        seed
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for the E3 GPU smoke test."
        )

    device = torch.device(
        "cuda"
    )

    config = load_config(
        architecture,
        config_id,
    )

    lr = float(
        config[
            "learning_rate"
        ]
    )

    weight_decay = float(
        config[
            "weight_decay"
        ]
    )

    dropout = float(
        config[
            "dropout"
        ]
    )

    batch_size = int(
        config[
            "batch_size"
        ]
    )

    train_ds = FrozenSequenceDataset(
        x_memmap=x_memmap,
        labels=labels,
        indices=proxy_indices,
        medians=medians,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
    )

    val_ds = FrozenSequenceDataset(
        x_memmap=x_memmap,
        labels=labels,
        indices=val_indices,
        medians=medians,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
    )

    assert len(
        train_ds
    ) == EXPECTED_PROXY_TOTAL

    assert len(
        val_ds
    ) == EXPECTED_VAL_TOTAL

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    # We can use a larger validation batch because no gradients
    # or activations for backward are retained.
    validation_batch_size = max(
        batch_size,
        1024,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=validation_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    if architecture == "lstm":

        hidden_dim = int(
            config[
                "hidden_size"
            ]
        )

        num_layers = int(
            config[
                "num_layers"
            ]
        )

        model = HardwareLSTM(
            input_dim=FEATURE_COUNT,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=False,
        ).to(
            device
        )

    elif architecture == "transformer":

        d_model = int(
            config[
                "d_model"
            ]
        )

        num_layers = int(
            config[
                "num_layers"
            ]
        )

        nhead = int(
            config[
                "nhead"
            ]
        )

        ffn_ratio = int(
            config[
                "ffn_ratio"
            ]
        )

        if (
            d_model
            % nhead
            != 0
        ):
            raise RuntimeError(
                "Invalid Transformer head/d_model combination."
            )

        model = HomogeneousTransformer(
            numeric_dim=FEATURE_COUNT,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=(
                ffn_ratio
                * d_model
            ),
            dropout=dropout,
            max_len=128,
        ).to(
            device
        )

    else:
        raise ValueError(
            architecture
        )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    criterion = (
        nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                [POS_WEIGHT],
                dtype=torch.float32,
                device=device,
            )
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
        )
    )

    best_state = None
    best_val_pr_auc = -float(
        "inf"
    )

    best_epoch = None
    epochs_without_improvement = 0

    history = []

    run_start = time.time()

    print(
        "\n"
        + "=" * 76
    )

    print(
        f"E3 RUN: {architecture} | "
        f"{config_id} | seed={seed}"
    )

    print(
        "=" * 76
    )

    print(
        "Device:",
        device,
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(
            device
        ),
    )

    print(
        "Parameters:",
        f"{parameter_count:,}",
    )

    print(
        "Train proxy:",
        f"{len(train_ds):,}",
    )

    print(
        "Validation:",
        f"{len(val_ds):,}",
    )

    print(
        "Batch size:",
        batch_size,
    )

    print(
        "Validation batch size:",
        validation_batch_size,
    )

    print(
        "pos_weight:",
        POS_WEIGHT,
    )

    print(
        "Test access:",
        "FORBIDDEN / NOT CONSTRUCTED",
    )

    for epoch in range(
        1,
        epochs + 1,
    ):
        epoch_start = time.time()

        model.train()

        running_loss = 0.0
        seen = 0

        for x, y in train_loader:

            x = x.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                x
            )

            loss = criterion(
                logits,
                y,
            )

            if not torch.isfinite(
                loss
            ):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch}."
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP_NORM,
            )

            optimizer.step()

            n = int(
                y.size(0)
            )

            running_loss += (
                float(
                    loss.item()
                )
                * n
            )

            seen += n

        if seen != (
            EXPECTED_PROXY_TOTAL
        ):
            raise RuntimeError(
                f"Training epoch saw {seen:,} sequences; "
                f"expected {EXPECTED_PROXY_TOTAL:,}."
            )

        train_loss = (
            running_loss
            / seen
        )

        validation_start = (
            time.time()
        )

        val_y, val_prob = predict(
            model,
            val_loader,
            device,
        )

        validation_seconds = (
            time.time()
            - validation_start
        )

        if len(
            val_y
        ) != EXPECTED_VAL_TOTAL:
            raise RuntimeError(
                "Full validation population was not evaluated."
            )

        if int(
            val_y.sum()
        ) != EXPECTED_VAL_POSITIVES:
            raise RuntimeError(
                "Validation positive count mismatch."
            )

        val_pr_auc = float(
            average_precision_score(
                val_y,
                val_prob,
            )
        )

        scheduler.step(
            val_pr_auc
        )

        current_lr = float(
            optimizer.param_groups[
                0
            ][
                "lr"
            ]
        )

        improved = (
            val_pr_auc
            > best_val_pr_auc
            + CHECKPOINT_TOLERANCE
        )

        if improved:

            best_val_pr_auc = (
                val_pr_auc
            )

            best_epoch = (
                epoch
            )

            best_state = {
                k:
                    v
                    .detach()
                    .cpu()
                    .clone()

                for k, v
                in model
                .state_dict()
                .items()
            }

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        epoch_seconds = (
            time.time()
            - epoch_start
        )

        history.append({
            "epoch":
                int(epoch),

            "train_loss":
                float(train_loss),

            "val_pr_auc":
                float(val_pr_auc),

            "learning_rate":
                current_lr,

            "validation_seconds":
                float(
                    validation_seconds
                ),

            "epoch_seconds":
                float(
                    epoch_seconds
                ),

            "checkpoint_improved":
                bool(improved),
        })

        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_loss:.6f} | "
            f"val PR-AUC={val_pr_auc:.6f} | "
            f"lr={current_lr:.8f} | "
            f"val={validation_seconds:.1f}s | "
            f"epoch={epoch_seconds:.1f}s"
        )

        if (
            epochs_without_improvement
            >= EARLY_STOP_PATIENCE
        ):
            print(
                "Early stopping."
            )
            break

    if best_state is None:
        raise RuntimeError(
            "No valid checkpoint produced."
        )

    model.load_state_dict(
        best_state
    )

    # ========================================================
    # FINAL VALIDATION OF SELECTED CHECKPOINT
    #
    # This is where operating threshold is chosen.
    # There is deliberately no test prediction.
    # ========================================================

    selected_val_y, selected_val_prob = (
        predict(
            model,
            val_loader,
            device,
        )
    )

    selected_checkpoint_pr_auc = float(
        average_precision_score(
            selected_val_y,
            selected_val_prob,
        )
    )

    threshold = (
        choose_threshold_by_validation_f1(
            selected_val_y,
            selected_val_prob,
        )
    )

    selected_val_pred = (
        selected_val_prob
        >= threshold
    ).astype(
        np.uint8
    )

    selected_val_f1 = float(
        f1_score(
            selected_val_y,
            selected_val_pred,
            zero_division=0,
        )
    )

    if not np.isclose(
        selected_checkpoint_pr_auc,
        best_val_pr_auc,
        atol=1e-10,
        rtol=1e-7,
    ):
        raise RuntimeError(
            "Restored checkpoint validation PR-AUC "
            "does not reproduce stored best PR-AUC."
        )

    elapsed = (
        time.time()
        - run_start
    )

    max_gpu_memory = float(
        torch.cuda.max_memory_allocated(
            device
        )
        / (1024 ** 3)
    )

    result = {
        "architecture":
            architecture,

        "config_id":
            config_id,

        "seed":
            int(seed),

        "epochs_requested":
            int(epochs),

        "epochs_completed":
            int(
                len(history)
            ),

        "best_epoch":
            int(best_epoch),

        "best_val_pr_auc":
            float(
                best_val_pr_auc
            ),

        "restored_val_pr_auc":
            float(
                selected_checkpoint_pr_auc
            ),

        "selected_val_threshold":
            float(
                threshold
            ),

        "selected_val_f1":
            float(
                selected_val_f1
            ),

        "parameter_count":
            int(
                parameter_count
            ),

        "training_proxy_sequences":
            EXPECTED_PROXY_TOTAL,

        "training_proxy_positives":
            EXPECTED_PROXY_POSITIVES,

        "training_proxy_negatives":
            EXPECTED_PROXY_NEGATIVES,

        "validation_sequences":
            EXPECTED_VAL_TOTAL,

        "validation_positives":
            EXPECTED_VAL_POSITIVES,

        "validation_negatives":
            EXPECTED_VAL_NEGATIVES,

        "pos_weight":
            POS_WEIGHT,

        "test_access_during_tuning":
            False,

        "test_loader_constructed":
            False,

        "elapsed_seconds":
            float(
                elapsed
            ),

        "max_gpu_memory_gib":
            max_gpu_memory,

        "history":
            history,
    }

    return result


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--architecture",
        required=True,
        choices=[
            "lstm",
            "transformer",
        ],
    )

    parser.add_argument(
        "--config-id",
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    args = parser.parse_args()

    print("=" * 76)
    print("E3 GATE 5D — GPU SMOKE TEST HARNESS")
    print("=" * 76)

    if args.epochs < 1:
        raise ValueError(
            "--epochs must be >= 1"
        )

    (
        x_memmap,
        labels,
        drive_id,
        proxy_indices,
        medians,
        scaler_mean,
        scaler_scale,
    ) = load_frozen_inputs()

    print(
        "\nX metadata:"
    )

    print(
        "  shape:",
        x_memmap.shape,
    )

    print(
        "  dtype:",
        x_memmap.dtype,
    )

    print(
        "  class:",
        type(
            x_memmap
        ).__name__,
    )

    val_indices = (
        build_validation_indices(
            drive_id=drive_id,
            labels=labels,
            proxy_indices=
                proxy_indices,
        )
    )

    result = train_one_run(
        architecture=
            args.architecture,

        config_id=
            args.config_id,

        seed=
            args.seed,

        epochs=
            args.epochs,

        x_memmap=
            x_memmap,

        labels=
            labels,

        proxy_indices=
            proxy_indices,

        val_indices=
            val_indices,

        medians=
            medians,

        scaler_mean=
            scaler_mean,

        scaler_scale=
            scaler_scale,
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_path = (
        args.output_dir
        / (
            f"{args.config_id}"
            f"_S{args.seed}"
            f"_smoke.json"
        )
    )

    with open(
        out_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    out_sha = sha256_file(
        out_path
    )

    print(
        "\n"
        + "=" * 76
    )

    print(
        "SMOKE TEST RESULT"
    )

    print(
        "=" * 76
    )

    for key in [
        "architecture",
        "config_id",
        "seed",
        "epochs_completed",
        "best_epoch",
        "best_val_pr_auc",
        "restored_val_pr_auc",
        "selected_val_threshold",
        "selected_val_f1",
        "parameter_count",
        "training_proxy_sequences",
        "validation_sequences",
        "pos_weight",
        "test_access_during_tuning",
        "test_loader_constructed",
        "elapsed_seconds",
        "max_gpu_memory_gib",
    ]:
        print(
            f"{key:30s}: "
            f"{result[key]}"
        )

    print(
        "\nResult:"
    )

    print(
        out_path.resolve()
    )

    print(
        "SHA256:",
        out_sha,
    )

    print(
        "\nE3 GATE 5D RUN STATUS: PASS"
    )


if __name__ == "__main__":
    main()
