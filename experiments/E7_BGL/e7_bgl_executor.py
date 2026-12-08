#!/usr/bin/env python3

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


ROOT = Path.home() / "FLCODES/anchor-1/E7_BGL"

NPZ = ROOT / "materialized/E7_BGL_shared_sequences.npz"
MODEL_FREEZE = ROOT / "protocol/E7_BGL_MODEL_PROTOCOL_FREEZE.json"
REP_FREEZE = ROOT / "protocol/E7_BGL_REPRESENTATION_FREEZE.json"
SPLIT_FREEZE = ROOT / "protocol/E7_BGL_SPLIT_FREEZE.json"
EXEC_FREEZE = ROOT / "protocol/E7_BGL_EXECUTION_FREEZE.json"

EXPECTED_SHA = {
    NPZ:
        "27a43fa74249e281af591002cb2cf50e75bcc46a6d8b006b2a10f0827e633578",
    MODEL_FREEZE:
        "ebf78b210e00ba239936fd5dc6cd1bad946f5a1c0e6bf55d6acf4bed5d1d9a90",
    REP_FREEZE:
        "ff355144f8f089d320add8e7a70c52c84a19f22b69b96ca90dd84383cc5f9ab7",
    SPLIT_FREEZE:
        "f635a4ab0c841fc9aae7d91682197ed257eb2571dd4c4a0c91254871674cd107",
    EXEC_FREEZE:
        "af2d94c7d65dd4d0ff40e02479184b8df3fcc0b10478bfc7e7f43ef4e076327c",
}

TRAIN = slice(0, 576)
VAL = slice(576, 700)
TEST = slice(700, 824)

VOCAB_SIZE = 36995
MAX_LEN = 2048
PAD_ID = 0

SEEDS = [42, 43, 44, 45, 46]

MICRO_BATCH = 8
ACCUM_STEPS = 32
EFFECTIVE_BATCH = 256


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_hashes():
    print("\n[1] Frozen artifact verification")

    for path, expected in EXPECTED_SHA.items():
        actual = sha256(path)

        print(path.name)
        print("  expected =", expected)
        print("  actual   =", actual)

        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {path}"
            )

    print("FROZEN_ARTIFACT_HASHES_PASS")


def load_protocol():
    with MODEL_FREEZE.open() as f:
        p = json.load(f)

    assert p["training"]["batch_size"] == 256
    assert p["training"]["maximum_epochs"] == 20
    assert p["training"]["early_stopping_patience"] == 5
    assert p["training"]["learning_rate"] == 0.001
    assert p["training"]["weight_decay"] == 0.0001
    assert p["training"]["optimizer"] == "AdamW"
    assert p["training"]["loss"] == "BCEWithLogitsLoss"
    assert p["training"]["model_selection"] == \
        "maximum validation PR-AUC"

    assert p["paired_runs"]["seeds"] == SEEDS
    assert p["paired_runs"]["runs_per_model"] == 5

    assert p["lstm"]["embedding_dim"] == 128
    assert p["lstm"]["hidden_size"] == 128
    assert p["lstm"]["num_layers"] == 2
    assert p["lstm"]["dropout"] == 0.2
    assert p["lstm"]["bidirectional"] is False

    assert p["transformer"]["d_model"] == 128
    assert p["transformer"]["nhead"] == 4
    assert p["transformer"]["num_layers"] == 2
    assert p["transformer"]["dim_feedforward"] == 256
    assert p["transformer"]["dropout"] == 0.1
    assert p["transformer"]["activation"] == "gelu"
    assert p["transformer"]["pooling"] == \
        "padding-aware mean pooling"
    assert p["transformer"]["positional_encoding"] == \
        "sinusoidal"

    assert p["threshold"]["grid_start"] == 0.05
    assert p["threshold"]["grid_stop"] == 0.95
    assert p["threshold"]["grid_points"] == 181
    assert p["threshold"]["criterion"] == \
        "maximum validation F1"
    assert p["threshold"]["tie_rule"] == \
        "smallest threshold attaining maximum validation F1"

    print("MODEL_PROTOCOL_ASSERTIONS_PASS")

    return p


def load_shared_dataset(allow_test=False):
    d = np.load(NPZ)

    X = d["X"]
    y = d["y"]
    lengths = d["lengths_after_cap"]

    assert X.shape == (824, 2048)
    assert y.shape == (824,)
    assert lengths.shape == (824,)

    assert X.dtype == np.int32
    assert y.dtype == np.uint8

    assert int(y[:576].sum()) == 351
    assert int(y[576:700].sum()) == 85
    assert int(y[700:].sum()) == 46

    assert np.all(lengths >= 1)
    assert np.all(lengths <= 2048)

    # Training-only quantities are safe for dry-run.
    train_y = y[TRAIN]

    pos = int(train_y.sum())
    neg = int(len(train_y) - pos)

    assert pos == 351
    assert neg == 225

    pos_weight = neg / pos

    print("\n[2] Shared representation")
    print("X_shape =", X.shape)
    print("train_windows =", len(train_y))
    print("train_positive =", pos)
    print("train_negative =", neg)
    print("positive_class_weight =", pos_weight)

    if not allow_test:
        # Return no test arrays.
        return (
            X[:700],
            y[:700],
            lengths[:700],
            pos_weight
        )

    return X, y, lengths, pos_weight


class SequenceDataset(Dataset):
    def __init__(self, X, y, lengths):
        self.X = X
        self.y = y
        self.lengths = lengths

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(
                self.X[idx].astype(np.int64, copy=False)
            ),
            torch.tensor(
                self.y[idx],
                dtype=torch.float32
            ),
            torch.tensor(
                self.lengths[idx],
                dtype=torch.long
            )
        )


class LSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            128,
            padding_idx=PAD_ID
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            dropout=0.2,
            batch_first=True,
            bidirectional=False
        )

        self.norm = nn.LayerNorm(128)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(128, 1)

    def forward(self, x, lengths):
        emb = self.embedding(x)

        packed = pack_padded_sequence(
            emb,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (h_n, _) = self.lstm(packed)

        # Final valid hidden state from final LSTM layer.
        h = h_n[-1]

        h = self.norm(h)
        h = self.dropout(h)

        return self.classifier(h).squeeze(-1)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model=128, max_len=2048):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            0,
            max_len,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32
            )
            * (-math.log(10000.0) / d_model)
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
            persistent=True
        )

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            VOCAB_SIZE,
            128,
            padding_idx=PAD_ID
        )

        self.position = SinusoidalPositionalEncoding(
            d_model=128,
            max_len=2048
        )

        layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=2
        )

        self.classifier = nn.Linear(128, 1)

    def forward(self, x, lengths):
        pad_mask = x.eq(PAD_ID)

        z = self.embedding(x)
        z = self.position(z)

        z = self.encoder(
            z,
            src_key_padding_mask=pad_mask
        )

        valid = (~pad_mask).unsqueeze(-1)
        valid_f = valid.to(z.dtype)

        summed = (
            z * valid_f
        ).sum(dim=1)

        denom = valid_f.sum(dim=1).clamp_min(1.0)

        pooled = summed / denom

        return self.classifier(
            pooled
        ).squeeze(-1)


def count_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def deterministic_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dry_run():
    print("=" * 78)
    print("E7-D2-A — EXECUTOR DRY RUN")
    print("=" * 78)
    print("NO TRAINING")
    print("NO VALIDATION METRIC COMPUTATION")
    print("NO THRESHOLD SELECTION")
    print("NO TEST ARRAY RETURNED TO EXECUTION LOGIC")
    print("=" * 78)

    verify_hashes()
    p = load_protocol()

    X, y, lengths, pos_weight = \
        load_shared_dataset(allow_test=False)

    assert X.shape == (700, 2048)
    assert len(y) == 700
    assert len(lengths) == 700

    assert MICRO_BATCH * ACCUM_STEPS == \
        EFFECTIVE_BATCH

    assert EFFECTIVE_BATCH == \
        p["training"]["batch_size"]

    print("\n[3] Batch implementation")
    print("micro_batch =", MICRO_BATCH)
    print("accumulation_steps =", ACCUM_STEPS)
    print("effective_batch =", EFFECTIVE_BATCH)
    print("BATCH_PARITY_PASS")

    deterministic_seed(42)

    lstm = LSTMClassifier()
    transformer = TransformerClassifier()

    print("\n[4] Architecture construction")
    print(
        "LSTM_trainable_parameters =",
        count_parameters(lstm)
    )
    print(
        "Transformer_trainable_parameters =",
        count_parameters(transformer)
    )

    # ----------------------------------------------------------
    # Structural forward checks use synthetic data ONLY.
    # No validation/test sample is fed through either model.
    # ----------------------------------------------------------

    synthetic = torch.tensor(
        [
            [2, 3, 4, 0, 0, 0, 0, 0],
            [5, 6, 7, 8, 9, 0, 0, 0]
        ],
        dtype=torch.long
    )

    synthetic_lengths = torch.tensor(
        [3, 5],
        dtype=torch.long
    )

    lstm.eval()
    transformer.eval()

    with torch.no_grad():
        lout = lstm(
            synthetic,
            synthetic_lengths
        )

        tout = transformer(
            synthetic,
            synthetic_lengths
        )

    assert lout.shape == (2,)
    assert tout.shape == (2,)
    assert torch.isfinite(lout).all()
    assert torch.isfinite(tout).all()

    print("synthetic_LSTM_output_shape =", tuple(lout.shape))
    print(
        "synthetic_Transformer_output_shape =",
        tuple(tout.shape)
    )
    print("SYNTHETIC_FORWARD_PASS")

    print("\n[5] Frozen paired execution plan")

    plan = []

    for seed in SEEDS:
        for model in ["lstm", "transformer"]:
            entry = {
                "seed": seed,
                "model": model,
                "input_sha256":
                    EXPECTED_SHA[NPZ],
                "effective_batch": 256,
                "micro_batch": 8,
                "accumulation_steps": 32,
                "maximum_epochs": 20,
                "patience": 5,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "optimizer": "AdamW",
                "selection":
                    "maximum validation PR-AUC"
            }

            plan.append(entry)

            print(
                f"seed={seed} | "
                f"model={model} | "
                f"input={EXPECTED_SHA[NPZ][:16]}..."
            )

    assert len(plan) == 10

    print("\nplanned_runs =", len(plan))
    print("paired_seeds =", SEEDS)

    print("\n[6] Test-seal assertion")
    print("test_indices = 700:824")
    print("test_arrays_returned = False")
    print("test_model_metrics_computed = False")
    print("TEST_SEAL_PASS")

    print("\n" + "=" * 78)
    print("E7-D2-A DRY RUN PASS")
    print("EXECUTOR CONSTRUCTION VERIFIED")
    print("NO MODEL TRAINING OCCURRED")
    print("NO VALIDATION PERFORMANCE OBSERVED")
    print("NO TEST PERFORMANCE OBSERVED")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    args = parser.parse_args()

    if not args.dry_run:
        raise SystemExit(
            "Training mode intentionally unavailable at E7-D2-A. "
            "Run with --dry-run only."
        )

    dry_run()


if __name__ == "__main__":
    main()
