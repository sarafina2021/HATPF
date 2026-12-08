
#!/usr/bin/env python3
"""
hdfs_specialized_logbert_lstm.py

Specialized HDFS software pipeline for HATPF RQ2/RQ3:
    LogBERT-style contextual log representation + LSTM classifier.

IMPORTANT TERMINOLOGY
---------------------
This script implements the LogBERT REPRESENTATION PRINCIPLE from scratch:
  1) a two-layer BERT/Transformer encoder for log-key sequences,
  2) self-supervised pretraining on NORMAL HDFS training sequences using:
       - Masked Log Key Prediction (MLKP)
       - Volume of Hypersphere Minimization (VHM)
  3) contextual token embeddings from the pretrained encoder,
  4) an LSTM classifier over those contextual embeddings.

It is therefore appropriate to describe this experiment as:
    "LogBERT-style contextual representations + LSTM"
or
    "LogBERT encoder + LSTM classifier"

It does NOT call or copy the original authors' implementation.

Frozen HDFS protocol (same samples/split as homogeneous Transformer):
  - HDFS_v1 Event_traces.csv + anomaly_label.csv
  - one labeled BlockId = one sample
  - k = 20 event keys
  - shorter sequences padded; longer sequences truncated
  - ordered 70/15/15 split
  - seeds 42-46 by default
  - threshold selected ONLY on validation set
  - metrics: Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC, Brier

LogBERT-style pretraining:
  - normal sequences ONLY from the training split
  - default sample size = 5,000 normal sequences
  - MLKP + alpha * VHM
  - two Transformer encoder layers by default

Run:
    python hdfs_specialized_logbert_lstm.py

Quick smoke test:
    python hdfs_specialized_logbert_lstm.py \
        --runs 1 --pretrain-epochs 1 --epochs 2

Full default:
    python hdfs_specialized_logbert_lstm.py \
        --runs 5 --pretrain-epochs 5 --epochs 20
"""

import argparse
import ast
import json
import math
import os
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import kagglehub
except ImportError as exc:
    raise SystemExit(
        "kagglehub is required. Install it with:\n"
        "  python -m pip install kagglehub"
    ) from exc

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, Subset
except ImportError as exc:
    raise SystemExit(
        "PyTorch is required. Install the correct build for your system/GPU."
    ) from exc

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError as exc:
    raise SystemExit(
        "scikit-learn is required. Install it with:\n"
        "  python -m pip install scikit-learn"
    ) from exc


# =====================================================================
# Reproducibility
# =====================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================================
# HDFS parsing
# =====================================================================

def parse_feature_list(value):
    if isinstance(value, list):
        return value

    if value is None:
        return []

    if isinstance(value, float) and np.isnan(value):
        return []

    text = str(value).strip()

    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return list(parsed)
        except Exception:
            pass

    text = (
        text.replace("[", " ")
        .replace("]", " ")
        .replace(",", " ")
        .replace("'", " ")
        .replace('"', " ")
    )

    return [tok.strip() for tok in text.split() if tok.strip()]


def normalize_event_token(token):
    if isinstance(token, (int, np.integer)):
        return int(token)

    s = str(token).strip()

    if s.lower().startswith("e") and s[1:].isdigit():
        return int(s[1:])

    if s.isdigit():
        return int(s)

    return s


class HDFSDataset(Dataset):
    def __init__(self, x, y, padding_mask):
        self.x = x
        self.y = y
        self.padding_mask = padding_mask

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            self.x[idx],
            self.y[idx],
            self.padding_mask[idx],
        )


def prepare_hdfs(k=20):
    dataset_path = Path(
        kagglehub.dataset_download(
            "ayenuryrr/loghub-hdfs-hadoop-distributed-file-system-data"
        )
    )

    traces_path = (
        dataset_path
        / "HDFS_v1"
        / "preprocessed"
        / "Event_traces.csv"
    )

    labels_path = (
        dataset_path
        / "HDFS_v1"
        / "preprocessed"
        / "anomaly_label.csv"
    )

    if not traces_path.exists():
        raise FileNotFoundError(traces_path)

    if not labels_path.exists():
        raise FileNotFoundError(labels_path)

    print("=" * 80)
    print("HDFS LOGBERT-STYLE + LSTM - DATA PREPARATION")
    print("=" * 80)
    print("Dataset path:", dataset_path)

    traces = pd.read_csv(traces_path)
    labels = pd.read_csv(labels_path)

    merged = traces.merge(
        labels[["BlockId", "Label"]],
        on="BlockId",
        how="inner",
        suffixes=("_trace", "_label"),
    )

    if "Features" not in merged.columns:
        raise KeyError(
            "'Features' not found in Event_traces.csv. "
            f"Columns={list(merged.columns)}"
        )

    label_col = (
        "Label_label"
        if "Label_label" in merged.columns
        else "Label"
    )

    y_series = (
        merged[label_col]
        .astype(str)
        .str.lower()
        .map(
            {
                "normal": 0,
                "success": 0,
                "anomaly": 1,
                "fail": 1,
            }
        )
    )

    valid = y_series.notna()

    merged = merged.loc[valid].reset_index(drop=True)
    y = y_series.loc[valid].astype(np.float32).to_numpy()

    sequences = [
        [
            normalize_event_token(tok)
            for tok in parse_feature_list(value)
        ]
        for value in merged["Features"]
    ]

    lengths = np.asarray(
        [len(seq) for seq in sequences],
        dtype=np.int64,
    )

    # Build event-key vocabulary from the complete structural vocabulary.
    # This does not use anomaly labels.
    event_tokens = sorted(
        {tok for seq in sequences for tok in seq},
        key=lambda z: str(z),
    )

    # Reserved IDs
    PAD_ID = 0

    token_to_id = {
        tok: idx + 1
        for idx, tok in enumerate(event_tokens)
    }

    EVENT_VOCAB_SIZE = len(token_to_id) + 1  # includes PAD

    DIST_ID = EVENT_VOCAB_SIZE
    MASK_ID = EVENT_VOCAB_SIZE + 1

    TOTAL_VOCAB_SIZE = EVENT_VOCAB_SIZE + 2

    x = np.zeros(
        (len(sequences), k),
        dtype=np.int64,
    )

    padding_mask = np.ones(
        (len(sequences), k),
        dtype=bool,
    )

    for i, seq in enumerate(sequences):
        ids = [token_to_id[tok] for tok in seq[:k]]

        if ids:
            x[i, : len(ids)] = ids
            padding_mask[i, : len(ids)] = False

    n = len(y)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, n)

    train_ds = HDFSDataset(
        torch.from_numpy(x[train_slice]),
        torch.from_numpy(y[train_slice]),
        torch.from_numpy(padding_mask[train_slice]),
    )

    val_ds = HDFSDataset(
        torch.from_numpy(x[val_slice]),
        torch.from_numpy(y[val_slice]),
        torch.from_numpy(padding_mask[val_slice]),
    )

    test_ds = HDFSDataset(
        torch.from_numpy(x[test_slice]),
        torch.from_numpy(y[test_slice]),
        torch.from_numpy(padding_mask[test_slice]),
    )

    print(f"\nTotal labeled blocks : {len(y):,}")
    print(f"Normal               : {int((y == 0).sum()):,}")
    print(f"Anomalous            : {int((y == 1).sum()):,}")
    print(f"Anomaly rate         : {100*y.mean():.4f}%")
    print(f"k                    : {k}")
    print(f"Mean sequence length : {lengths.mean():.4f}")
    print(f"Median length        : {np.median(lengths):.0f}")
    print(f"Event keys           : {len(event_tokens)}")
    print(f"Total vocab + specials: {TOTAL_VOCAB_SIZE}")

    print("\nOrdered split:")
    for name, ds in [
        ("train", train_ds),
        ("validation", val_ds),
        ("test", test_ds),
    ]:
        yy = ds.y.numpy()
        pos = int(yy.sum())

        print(
            f" {name:>10}: "
            f"n={len(yy):,}, "
            f"normal={len(yy)-pos:,}, "
            f"anomaly={pos:,}, "
            f"rate={100*yy.mean():.4f}%"
        )

    metadata = {
        "dataset": "HDFS_v1",
        "dataset_path": str(dataset_path),
        "experimental_unit": "one labeled HDFS BlockId",
        "k": int(k),
        "sequence_rule": (
            "pad if shorter than k; truncate if longer than k"
        ),
        "total_samples": int(len(y)),
        "normal_samples": int((y == 0).sum()),
        "anomalous_samples": int((y == 1).sum()),
        "anomaly_rate": float(y.mean()),
        "event_key_count": int(len(event_tokens)),
        "event_vocab_including_pad": int(EVENT_VOCAB_SIZE),
        "dist_id": int(DIST_ID),
        "mask_id": int(MASK_ID),
        "total_vocab_size": int(TOTAL_VOCAB_SIZE),
        "train_samples": int(len(train_ds)),
        "val_samples": int(len(val_ds)),
        "test_samples": int(len(test_ds)),
        "train_anomalies": int(train_ds.y.sum().item()),
        "val_anomalies": int(val_ds.y.sum().item()),
        "test_anomalies": int(test_ds.y.sum().item()),
        "split": "ordered 70/15/15",
    }

    specials = {
        "PAD_ID": PAD_ID,
        "DIST_ID": DIST_ID,
        "MASK_ID": MASK_ID,
        "EVENT_VOCAB_SIZE": EVENT_VOCAB_SIZE,
        "TOTAL_VOCAB_SIZE": TOTAL_VOCAB_SIZE,
    }

    return train_ds, val_ds, test_ds, specials, metadata


# =====================================================================
# Positional encoding
# =====================================================================

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)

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
        return x + self.pe[:, : x.size(1)]


# =====================================================================
# LogBERT-style encoder
# =====================================================================

class LogBERTStyleEncoder(nn.Module):
    """
    Two-layer bidirectional Transformer encoder for log-key sequences.

    Input:
      [DIST] + k event positions

    Outputs:
      contextual embeddings for every position
    """

    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        ff_dim=256,
        dropout=0.1,
        max_len=64,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=0,
        )

        self.positional = SinusoidalPositionalEncoding(
            d_model=d_model,
            max_len=max_len,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        token_ids,
        padding_mask,
    ):
        x = self.embedding(token_ids)
        x = self.positional(x)

        h = self.encoder(
            x,
            src_key_padding_mask=padding_mask,
        )

        return self.norm(h)


class LogBERTPretrainer(nn.Module):
    def __init__(
        self,
        encoder,
        d_model,
        event_vocab_size,
    ):
        super().__init__()

        self.encoder = encoder

        # Predict only PAD/event-key ID range.
        # PAD is never a target, but keeping index alignment simplifies CE.
        self.mlkp_head = nn.Linear(
            d_model,
            event_vocab_size,
        )

    def forward(
        self,
        token_ids,
        padding_mask,
    ):
        h = self.encoder(
            token_ids,
            padding_mask,
        )

        logits = self.mlkp_head(h)

        return h, logits


# =====================================================================
# LogBERT-style masking and center
# =====================================================================

def add_dist_token(
    event_ids,
    event_padding_mask,
    dist_id,
):
    batch = event_ids.size(0)

    dist = torch.full(
        (batch, 1),
        fill_value=dist_id,
        dtype=event_ids.dtype,
        device=event_ids.device,
    )

    token_ids = torch.cat(
        [dist, event_ids],
        dim=1,
    )

    dist_mask = torch.zeros(
        (batch, 1),
        dtype=torch.bool,
        device=event_padding_mask.device,
    )

    padding_mask = torch.cat(
        [dist_mask, event_padding_mask],
        dim=1,
    )

    return token_ids, padding_mask


def mask_log_keys(
    token_ids,
    padding_mask,
    mask_id,
    mask_ratio=0.15,
):
    """
    Mask event-key positions only.
    Position 0 is DIST and is never masked.
    PAD positions are never masked.

    Returns:
      corrupted_ids
      target_ids with -100 at non-masked positions
    """
    corrupted = token_ids.clone()

    targets = torch.full_like(
        token_ids,
        fill_value=-100,
    )

    eligible = ~padding_mask
    eligible[:, 0] = False  # DIST

    random_scores = torch.rand(
        token_ids.shape,
        device=token_ids.device,
    )

    mask_positions = (
        eligible
        & (random_scores < mask_ratio)
    )

    # Ensure at least one masked event per non-empty sequence when possible.
    for i in range(token_ids.size(0)):
        if (
            eligible[i].any()
            and not mask_positions[i].any()
        ):
            idxs = torch.where(
                eligible[i]
            )[0]

            chosen = idxs[
                torch.randint(
                    len(idxs),
                    size=(1,),
                    device=token_ids.device,
                )
            ]

            mask_positions[i, chosen] = True

    targets[mask_positions] = token_ids[
        mask_positions
    ]

    corrupted[mask_positions] = mask_id

    return corrupted, targets


@torch.no_grad()
def compute_hypersphere_center(
    encoder,
    normal_loader,
    device,
    dist_id,
):
    encoder.eval()

    total = None
    count = 0

    for event_ids, _, event_padding_mask in normal_loader:
        event_ids = event_ids.to(device)
        event_padding_mask = event_padding_mask.to(device)

        token_ids, padding_mask = add_dist_token(
            event_ids,
            event_padding_mask,
            dist_id=dist_id,
        )

        h = encoder(
            token_ids,
            padding_mask,
        )

        dist_h = h[:, 0, :]

        batch_sum = dist_h.sum(dim=0)

        if total is None:
            total = batch_sum
        else:
            total += batch_sum

        count += dist_h.size(0)

    if count == 0:
        raise RuntimeError(
            "No normal sequences available for center computation."
        )

    return total / count


# =====================================================================
# Pretraining
# =====================================================================

def get_normal_pretrain_subset(
    train_ds,
    max_normal_samples,
    seed,
):
    y = train_ds.y.numpy()

    normal_idx = np.where(
        y == 0
    )[0]

    rng = np.random.default_rng(seed)

    if len(normal_idx) > max_normal_samples:
        chosen = rng.choice(
            normal_idx,
            size=max_normal_samples,
            replace=False,
        )
    else:
        chosen = normal_idx

    return Subset(
        train_ds,
        chosen.tolist(),
    )


def pretrain_logbert(
    train_ds,
    specials,
    args,
    seed,
    device,
):
    normal_subset = get_normal_pretrain_subset(
        train_ds=train_ds,
        max_normal_samples=args.pretrain_normal_samples,
        seed=seed,
    )

    normal_loader = DataLoader(
        normal_subset,
        batch_size=args.pretrain_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    print(
        f"\nLogBERT-style pretraining normal sequences: "
        f"{len(normal_subset):,}"
    )

    encoder = LogBERTStyleEncoder(
        vocab_size=specials["TOTAL_VOCAB_SIZE"],
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.bert_layers,
        ff_dim=args.ff_dim,
        dropout=args.bert_dropout,
        max_len=args.k + 1,
    ).to(device)

    pretrainer = LogBERTPretrainer(
        encoder=encoder,
        d_model=args.d_model,
        event_vocab_size=specials["EVENT_VOCAB_SIZE"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        pretrainer.parameters(),
        lr=args.pretrain_lr,
        weight_decay=args.weight_decay,
    )

    center = compute_hypersphere_center(
        encoder=encoder,
        normal_loader=normal_loader,
        device=device,
        dist_id=specials["DIST_ID"],
    ).detach()

    for epoch in range(
        1,
        args.pretrain_epochs + 1,
    ):
        pretrainer.train()

        total_loss = 0.0
        total_mlkp = 0.0
        total_vhm = 0.0
        total_seen = 0

        for (
            event_ids,
            _,
            event_padding_mask,
        ) in normal_loader:
            event_ids = event_ids.to(device)
            event_padding_mask = event_padding_mask.to(device)

            token_ids, padding_mask = add_dist_token(
                event_ids,
                event_padding_mask,
                dist_id=specials["DIST_ID"],
            )

            corrupted_ids, targets = mask_log_keys(
                token_ids=token_ids,
                padding_mask=padding_mask,
                mask_id=specials["MASK_ID"],
                mask_ratio=args.mask_ratio,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            h, mlkp_logits = pretrainer(
                corrupted_ids,
                padding_mask,
            )

            mlkp_loss = F.cross_entropy(
                mlkp_logits.reshape(
                    -1,
                    mlkp_logits.size(-1),
                ),
                targets.reshape(-1),
                ignore_index=-100,
            )

            dist_h = h[:, 0, :]

            vhm_loss = (
                (dist_h - center.unsqueeze(0))
                .pow(2)
                .sum(dim=1)
                .mean()
            )

            loss = (
                mlkp_loss
                + args.vhm_alpha * vhm_loss
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                pretrainer.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            n = event_ids.size(0)

            total_loss += float(
                loss.item()
            ) * n

            total_mlkp += float(
                mlkp_loss.item()
            ) * n

            total_vhm += float(
                vhm_loss.item()
            ) * n

            total_seen += n

        # Recompute center with updated encoder for next epoch.
        center = compute_hypersphere_center(
            encoder=encoder,
            normal_loader=normal_loader,
            device=device,
            dist_id=specials["DIST_ID"],
        ).detach()

        print(
            f"Pretrain epoch {epoch:02d} | "
            f"loss={total_loss/total_seen:.6f} | "
            f"MLKP={total_mlkp/total_seen:.6f} | "
            f"VHM={total_vhm/total_seen:.6f}"
        )

    return encoder


# =====================================================================
# Specialized LogBERT-context + LSTM classifier
# =====================================================================

class LogBERTLSTMClassifier(nn.Module):
    def __init__(
        self,
        encoder,
        dist_id,
        d_model=128,
        lstm_hidden=128,
        lstm_layers=2,
        lstm_dropout=0.2,
        freeze_encoder=True,
    ):
        super().__init__()

        self.encoder = encoder
        self.dist_id = dist_id
        self.freeze_encoder = freeze_encoder

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        effective_dropout = (
            lstm_dropout
            if lstm_layers > 1
            else 0.0
        )

        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=effective_dropout,
            bidirectional=False,
        )

        self.norm = nn.LayerNorm(
            lstm_hidden
        )

        self.dropout = nn.Dropout(
            lstm_dropout
        )

        self.classifier = nn.Linear(
            lstm_hidden,
            1,
        )

    def forward(
        self,
        event_ids,
        event_padding_mask,
    ):
        token_ids, padding_mask = add_dist_token(
            event_ids,
            event_padding_mask,
            dist_id=self.dist_id,
        )

        if self.freeze_encoder:
            self.encoder.eval()

            with torch.no_grad():
                h = self.encoder(
                    token_ids,
                    padding_mask,
                )
        else:
            h = self.encoder(
                token_ids,
                padding_mask,
            )

        # Remove DIST; retain contextual embedding sequence for LSTM.
        event_h = h[:, 1:, :]

        # Pack-free approach because k=20 is short.
        # Padding vectors are explicitly zeroed before LSTM.
        event_h = event_h.masked_fill(
            event_padding_mask.unsqueeze(-1),
            0.0,
        )

        out, (h_n, _) = self.lstm(
            event_h
        )

        final_h = h_n[-1]

        final_h = self.norm(
            final_h
        )

        final_h = self.dropout(
            final_h
        )

        return self.classifier(
            final_h
        ).squeeze(-1)


# =====================================================================
# Metrics
# =====================================================================

def compute_metrics(
    y_true,
    y_prob,
    threshold,
):
    y_true = np.asarray(
        y_true
    ).astype(int)

    y_prob = np.asarray(
        y_prob
    ).astype(float)

    y_pred = (
        y_prob >= threshold
    ).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                y_prob,
            )
        ),
        "brier": float(
            brier_score_loss(
                y_true,
                y_prob,
            )
        ),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(
                y_true,
                y_prob,
            )
        )
    else:
        metrics["roc_auc"] = float(
            "nan"
        )

    return metrics


def choose_threshold_by_validation_f1(
    y_true,
    y_prob,
):
    thresholds = np.linspace(
        0.05,
        0.95,
        181,
    )

    scores = [
        f1_score(
            y_true,
            (
                y_prob >= threshold
            ).astype(int),
            zero_division=0,
        )
        for threshold in thresholds
    ]

    return float(
        thresholds[
            int(np.argmax(scores))
        ]
    )


# =====================================================================
# Training/evaluation
# =====================================================================

def make_loader(
    dataset,
    batch_size,
    shuffle,
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def predict(
    model,
    loader,
    device,
):
    model.eval()

    probs = []
    labels = []

    with torch.no_grad():
        for (
            event_ids,
            y,
            padding_mask,
        ) in loader:
            event_ids = event_ids.to(
                device
            )

            y = y.float().to(
                device
            )

            padding_mask = padding_mask.to(
                device
            )

            logits = model(
                event_ids,
                padding_mask,
            )

            p = torch.sigmoid(
                logits
            )

            probs.extend(
                p.detach()
                .cpu()
                .numpy()
                .tolist()
            )

            labels.extend(
                y.detach()
                .cpu()
                .numpy()
                .tolist()
            )

    return (
        np.asarray(labels),
        np.asarray(probs),
    )


def train_classifier_run(
    train_ds,
    val_ds,
    test_ds,
    encoder,
    specials,
    args,
    seed,
    device,
):
    model = LogBERTLSTMClassifier(
        encoder=encoder,
        dist_id=specials["DIST_ID"],
        d_model=args.d_model,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        lstm_dropout=args.lstm_dropout,
        freeze_encoder=not args.finetune_encoder,
    ).to(device)

    train_loader = make_loader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    val_loader = make_loader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
    )

    test_loader = make_loader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
    )

    train_labels = (
        train_ds.y
        .detach()
        .cpu()
        .numpy()
        .astype(int)
    )

    positives = max(
        int((train_labels == 1).sum()),
        1,
    )

    negatives = max(
        int((train_labels == 0).sum()),
        1,
    )

    pos_weight_value = (
        negatives / positives
    )

    print(
        f"\nClassifier class counts: "
        f"normal={negatives:,}, "
        f"anomaly={positives:,}"
    )

    print(
        f"Classifier positive weight: "
        f"{pos_weight_value:.4f}"
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [pos_weight_value],
            dtype=torch.float32,
            device=device,
        )
    )

    trainable_params = [
        p
        for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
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
    best_val_pr_auc = -np.inf
    no_improvement = 0
    history = []

    for epoch in range(
        1,
        args.epochs + 1,
    ):
        model.train()

        # Keep frozen encoder deterministic/eval even while LSTM trains.
        if not args.finetune_encoder:
            model.encoder.eval()

        total_loss = 0.0
        total_seen = 0

        for (
            event_ids,
            y,
            padding_mask,
        ) in train_loader:
            event_ids = event_ids.to(
                device
            )

            y = y.float().to(
                device
            )

            padding_mask = padding_mask.to(
                device
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                event_ids,
                padding_mask,
            )

            loss = criterion(
                logits,
                y,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                max_norm=1.0,
            )

            optimizer.step()

            n = y.size(0)

            total_loss += (
                float(loss.item()) * n
            )

            total_seen += n

        train_loss = (
            total_loss
            / max(total_seen, 1)
        )

        val_y, val_prob = predict(
            model,
            val_loader,
            device,
        )

        val_pr_auc = (
            average_precision_score(
                val_y,
                val_prob,
            )
        )

        val_threshold = (
            choose_threshold_by_validation_f1(
                val_y,
                val_prob,
            )
        )

        val_metrics = compute_metrics(
            val_y,
            val_prob,
            val_threshold,
        )

        scheduler.step(
            val_pr_auc
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_pr_auc": float(
                    val_pr_auc
                ),
                "val_f1": val_metrics["f1"],
                "val_threshold": float(
                    val_threshold
                ),
            }
        )

        print(
            f"Classifier epoch {epoch:02d} | "
            f"loss={train_loss:.6f} | "
            f"val PR-AUC={val_pr_auc:.6f} | "
            f"val F1={val_metrics['f1']:.6f} | "
            f"thr={val_threshold:.3f}"
        )

        if (
            val_pr_auc
            > best_val_pr_auc + 1e-6
        ):
            best_val_pr_auc = float(
                val_pr_auc
            )

            best_state = {
                key: value
                .detach()
                .cpu()
                .clone()
                for key, value
                in model.state_dict().items()
            }

            no_improvement = 0
        else:
            no_improvement += 1

            if (
                no_improvement
                >= args.patience
            ):
                print(
                    "Classifier early stopping."
                )
                break

    if best_state is None:
        raise RuntimeError(
            "No classifier checkpoint produced."
        )

    model.load_state_dict(
        best_state
    )

    val_y, val_prob = predict(
        model,
        val_loader,
        device,
    )

    threshold = (
        choose_threshold_by_validation_f1(
            val_y,
            val_prob,
        )
    )

    test_y, test_prob = predict(
        model,
        test_loader,
        device,
    )

    metrics = compute_metrics(
        test_y,
        test_prob,
        threshold,
    )

    return {
        "seed": int(seed),
        "best_val_pr_auc": float(
            best_val_pr_auc
        ),
        "selected_threshold": float(
            threshold
        ),
        "test_metrics": metrics,
        "history": history,
    }


# =====================================================================
# Reporting
# =====================================================================

def summarize_runs(
    results,
):
    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "brier",
        "roc_auc",
    ]

    summary = {}

    for metric in metric_names:
        values = np.asarray(
            [
                r["test_metrics"][metric]
                for r in results
            ],
            dtype=float,
        )

        summary[metric] = {
            "mean": float(
                np.nanmean(values)
            ),
            "std": (
                float(
                    np.nanstd(
                        values,
                        ddof=1,
                    )
                )
                if len(values) > 1
                else 0.0
            ),
            "values": values.tolist(),
        }

    return summary


def save_results(
    results,
    metadata,
    args,
):
    out_dir = Path(
        args.output_dir
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    for run in results:
        row = {
            "seed": run["seed"],
            "threshold": run[
                "selected_threshold"
            ],
        }

        row.update(
            run["test_metrics"]
        )

        rows.append(
            row
        )

    csv_path = (
        out_dir
        / "specialized_logbert_lstm_hdfs_runs.csv"
    )

    pd.DataFrame(
        rows
    ).to_csv(
        csv_path,
        index=False,
    )

    summary = summarize_runs(
        results
    )

    payload = {
        "experiment": (
            "HATPF specialized software pipeline: "
            "LogBERT-style encoder + LSTM"
        ),
        "data_metadata": metadata,
        "configuration": vars(args),
        "summary": summary,
        "runs": results,
    }

    json_path = (
        out_dir
        / "specialized_logbert_lstm_hdfs.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            payload,
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("FINAL HDFS LOGBERT-STYLE + LSTM RESULTS")
    print("=" * 80)

    for metric, stats in summary.items():
        print(
            f"{metric:>10}: "
            f"{stats['mean']:.6f} "
            f"± {stats['std']:.6f}"
        )

    print("\nSaved:")
    print(" ", csv_path)
    print(" ", json_path)


# =====================================================================
# CLI
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Specialized HDFS LogBERT-style contextual encoder "
            "+ LSTM classifier for HATPF."
        )
    )

    parser.add_argument(
        "--k",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    # LogBERT-style encoder
    parser.add_argument(
        "--d-model",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--nhead",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--bert-layers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--ff-dim",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--bert-dropout",
        type=float,
        default=0.1,
    )

    # Self-supervised pretraining
    parser.add_argument(
        "--pretrain-normal-samples",
        type=int,
        default=5000,
        help=(
            "Normal HDFS training sequences used for LogBERT-style "
            "self-supervised pretraining."
        ),
    )

    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--pretrain-batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--pretrain-lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--mask-ratio",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--vhm-alpha",
        type=float,
        default=0.1,
    )

    # LSTM
    parser.add_argument(
        "--lstm-hidden",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--lstm-layers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--lstm-dropout",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--finetune-encoder",
        action="store_true",
        help=(
            "Fine-tune LogBERT encoder jointly with LSTM. "
            "Default freezes encoder after self-supervised pretraining."
        ),
    )

    # Classifier training
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--output-dir",
        default="rq3_hdfs_logbert_lstm_results",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
    )

    return parser.parse_args()


def main():
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
    )

    args = parse_args()

    print("=" * 80)
    print("RQ2/RQ3 - HDFS LOGBERT-STYLE CONTEXTUAL ENCODER + LSTM")
    print("=" * 80)

    (
        train_ds,
        val_ds,
        test_ds,
        specials,
        metadata,
    ) = prepare_hdfs(
        k=args.k
    )

    results = []

    for run_idx in range(
        args.runs
    ):
        seed = (
            args.seed + run_idx
        )

        seed_everything(
            seed
        )

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            and not args.cpu
            else "cpu"
        )

        print(
            "\n"
            + "#" * 80
            + f"\nRUN {run_idx+1}/{args.runs} | seed={seed}"
            + f"\nDevice: {device}"
            + "\n"
            + "#" * 80
        )

        encoder = pretrain_logbert(
            train_ds=train_ds,
            specials=specials,
            args=args,
            seed=seed,
            device=device,
        )

        result = train_classifier_run(
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            encoder=encoder,
            specials=specials,
            args=args,
            seed=seed,
            device=device,
        )

        results.append(
            result
        )

        print("\nTest metrics:")

        for key, value in (
            result[
                "test_metrics"
            ].items()
        ):
            print(
                f"  {key}: {value:.6f}"
            )

        # Free GPU memory before next seed.
        del encoder
        torch.cuda.empty_cache()

    save_results(
        results=results,
        metadata=metadata,
        args=args,
    )


if __name__ == "__main__":
    main()
