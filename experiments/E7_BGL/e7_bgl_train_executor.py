#!/usr/bin/env python3

import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


ROOT = Path.home() / "FLCODES/anchor-1/E7_BGL"

NPZ = ROOT / "materialized/E7_BGL_shared_sequences.npz"
MODEL_FREEZE = ROOT / "protocol/E7_BGL_MODEL_PROTOCOL_FREEZE.json"
REP_FREEZE = ROOT / "protocol/E7_BGL_REPRESENTATION_FREEZE.json"
SPLIT_FREEZE = ROOT / "protocol/E7_BGL_SPLIT_FREEZE.json"
EXEC_FREEZE = ROOT / "protocol/E7_BGL_EXECUTION_FREEZE.json"
SKELETON = ROOT / "code/e7_bgl_executor.py"

RESULTS = ROOT / "results_validation"
CHECKPOINTS = ROOT / "checkpoints_validation"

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
    SKELETON:
        "40eddadcc50061f8259f4f30c367299177e776b06cd56ed40d8114eb893e2a66",
}

TRAIN_END = 576
VAL_END = 700

VOCAB_SIZE = 36995
MAX_LEN = 2048
PAD_ID = 0

SEEDS = [42, 43, 44, 45, 46]

MICRO_BATCH = 8
ACCUM_STEPS = 32
EFFECTIVE_BATCH = 256

MAX_EPOCHS = 20
PATIENCE = 5
LR = 0.001
WEIGHT_DECAY = 0.0001


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def verify_frozen_inputs():
    for path, expected in EXPECTED_SHA.items():
        actual = sha256(path)

        if actual != expected:
            raise RuntimeError(
                f"Frozen artifact hash mismatch: {path}\n"
                f"expected={expected}\n"
                f"actual={actual}"
            )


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

    assert p["training"]["positive_class_weight"] == \
        "computed from training-window labels only as negatives/positives"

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

    assert MICRO_BATCH * ACCUM_STEPS == EFFECTIVE_BATCH
    assert EFFECTIVE_BATCH == p["training"]["batch_size"]

    return p


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(
        True,
        warn_only=True
    )


class SequenceDataset(Dataset):
    def __init__(self, X, y, lengths):
        self.X = X
        self.y = y
        self.lengths = lengths

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.from_numpy(
            self.X[idx].astype(
                np.int64,
                copy=False
            )
        )

        y = torch.tensor(
            float(self.y[idx]),
            dtype=torch.float32
        )

        length = torch.tensor(
            int(self.lengths[idx]),
            dtype=torch.long
        )

        return x, y, length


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

        h = h_n[-1]
        h = self.norm(h)
        h = self.dropout(h)

        return self.classifier(h).squeeze(-1)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(
        self,
        d_model=128,
        max_len=2048
    ):
        super().__init__()

        pe = torch.zeros(
            max_len,
            d_model
        )

        position = torch.arange(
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
            128,
            MAX_LEN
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
        valid = valid.to(z.dtype)

        pooled = (
            (z * valid).sum(dim=1)
            / valid.sum(dim=1).clamp_min(1.0)
        )

        return self.classifier(
            pooled
        ).squeeze(-1)


def build_model(name):
    if name == "lstm":
        return LSTMClassifier()

    if name == "transformer":
        return TransformerClassifier()

    raise ValueError(name)


def parameter_count(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def load_train_validation():
    with np.load(NPZ) as d:
        # Explicit copies ensure the NPZ can close.
        X_train = d["X"][:TRAIN_END].copy()
        y_train = d["y"][:TRAIN_END].copy()
        l_train = d["lengths_after_cap"][:TRAIN_END].copy()

        X_val = d["X"][TRAIN_END:VAL_END].copy()
        y_val = d["y"][TRAIN_END:VAL_END].copy()
        l_val = d["lengths_after_cap"][TRAIN_END:VAL_END].copy()

    assert X_train.shape == (576, 2048)
    assert X_val.shape == (124, 2048)

    assert int(y_train.sum()) == 351
    assert int((1 - y_train).sum()) == 225

    assert int(y_val.sum()) == 85
    assert int((1 - y_val).sum()) == 39

    # No test arrays are returned.
    return (
        X_train,
        y_train,
        l_train,
        X_val,
        y_val,
        l_val
    )


def make_train_loader(
    dataset,
    seed
):
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=MICRO_BATCH,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False
    )


def make_eval_loader(dataset):
    return DataLoader(
        dataset,
        batch_size=MICRO_BATCH,
        shuffle=False,
        num_workers=0,
        drop_last=False
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss_sum = 0.0
    running_examples = 0

    group_examples = 0
    group_micro_batches = 0

    optimizer_steps = 0

    total_micro_batches = len(loader)

    for mb_idx, (x, y, lengths) in enumerate(
        loader,
        start=1
    ):
        x = x.to(
            device,
            non_blocking=False
        )

        y = y.to(
            device,
            non_blocking=False
        )

        lengths = lengths.to(
            device,
            non_blocking=False
        )

        logits = model(
            x,
            lengths
        )

        # criterion reduction='sum':
        # gradients are accumulated as sums over examples.
        loss_sum = criterion(
            logits,
            y
        )

        loss_sum.backward()

        n = y.numel()

        running_loss_sum += float(
            loss_sum.detach().cpu()
        )

        running_examples += n
        group_examples += n
        group_micro_batches += 1

        boundary = (
            group_micro_batches == ACCUM_STEPS
            or mb_idx == total_micro_batches
        )

        if boundary:
            if group_examples <= 0:
                raise RuntimeError(
                    "Invalid accumulation group"
                )

            # Convert summed-example gradient to mean-example
            # gradient for THIS actual accumulation group.
            scale = 1.0 / group_examples

            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(scale)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            optimizer_steps += 1
            group_examples = 0
            group_micro_batches = 0

    if running_examples != len(loader.dataset):
        raise RuntimeError(
            "Training example-count mismatch"
        )

    # 576 examples -> 72 micro-batches -> 3 optimizer steps.
    if optimizer_steps != 3:
        raise RuntimeError(
            f"Expected 3 optimizer steps, got {optimizer_steps}"
        )

    return (
        running_loss_sum / running_examples,
        optimizer_steps
    )


@torch.no_grad()
def predict(
    model,
    loader,
    device
):
    model.eval()

    ys = []
    probs = []

    for x, y, lengths in loader:
        x = x.to(device)
        lengths = lengths.to(device)

        logits = model(
            x,
            lengths
        )

        p = torch.sigmoid(logits)

        ys.append(
            y.numpy()
        )

        probs.append(
            p.cpu().numpy()
        )

    y_true = np.concatenate(ys)
    y_prob = np.concatenate(probs)

    assert len(y_true) == len(loader.dataset)
    assert len(y_prob) == len(loader.dataset)

    return y_true, y_prob


def validation_pr_auc(
    model,
    loader,
    device
):
    y_true, y_prob = predict(
        model,
        loader,
        device
    )

    score = average_precision_score(
        y_true,
        y_prob
    )

    if not np.isfinite(score):
        raise RuntimeError(
            "Non-finite validation PR-AUC"
        )

    return float(score)


def audit():
    print("=" * 80)
    print("E7-D2-B — TRAINING EXECUTOR AUDIT")
    print("=" * 80)
    print("NO OPTIMIZER STEP")
    print("NO TRAINING DATA FORWARD PASS")
    print("NO VALIDATION DATA FORWARD PASS")
    print("NO VALIDATION PERFORMANCE")
    print("NO TEST DATA ACCESS")
    print("=" * 80)

    verify_frozen_inputs()
    protocol = load_protocol()

    print("\n[1] Frozen parents")
    for path, expected in EXPECTED_SHA.items():
        print(
            path.name,
            "=",
            expected
        )

    print("\n[2] Frozen training protocol")
    print("maximum_epochs =", MAX_EPOCHS)
    print("patience =", PATIENCE)
    print("learning_rate =", LR)
    print("weight_decay =", WEIGHT_DECAY)
    print("micro_batch =", MICRO_BATCH)
    print("accumulation_steps =", ACCUM_STEPS)
    print("effective_batch =", EFFECTIVE_BATCH)

    # Structural model creation only.
    set_seed(42)

    lstm = build_model("lstm")
    transformer = build_model("transformer")

    print("\n[3] Architecture")
    print(
        "LSTM_parameters =",
        parameter_count(lstm)
    )
    print(
        "Transformer_parameters =",
        parameter_count(transformer)
    )

    assert parameter_count(lstm) == 4999937
    assert parameter_count(transformer) == 5000449

    # Training-label class weight is a frozen, already-audited
    # training-only quantity. No validation/test content needed.
    train_pos = 351
    train_neg = 225
    pos_weight = train_neg / train_pos

    print("\n[4] Training-only class weight")
    print("positive =", train_pos)
    print("negative =", train_neg)
    print("pos_weight =", pos_weight)

    assert abs(
        pos_weight
        - 0.6410256410256411
    ) < 1e-15

    print("\n[5] Accumulation semantics")
    print("training_examples = 576")
    print("physical_micro_batch = 8")
    print("micro_batches_per_epoch = 72")
    print("full_group_1_examples = 256")
    print("full_group_2_examples = 256")
    print("partial_group_3_examples = 64")
    print("optimizer_steps_per_epoch = 3")
    print(
        "gradient_rule = "
        "sum example losses within group, "
        "then divide gradients by actual "
        "group example count"
    )

    print("\n[6] Model selection")
    print(
        "early_stopping_monitor = "
        "validation PR-AUC"
    )
    print(
        "best_checkpoint = "
        "maximum validation PR-AUC"
    )
    print("patience = 5")
    print(
        "threshold_selection = "
        "validation-only after best checkpoint"
    )

    print("\n[7] Test seal")
    print(
        "load_train_validation() returns "
        "indices 0:700 only"
    )
    print("test_indices = 700:824")
    print("test_loader_defined = False")
    print("test_metric_function_invoked = False")
    print("TEST_SEAL_PASS")

    assert protocol["metrics"]["primary"] == \
        "PR-AUC"

    print("\n" + "=" * 80)
    print("E7-D2-B AUDIT PASS")
    print("NO MODEL TRAINING OCCURRED")
    print("NO VALIDATION PERFORMANCE OBSERVED")
    print("NO TEST PERFORMANCE OBSERVED")
    print("=" * 80)


def run_validation_training(
    model_name,
    seed,
    device_name
):
    if seed not in SEEDS:
        raise ValueError(
            f"Seed must be one of {SEEDS}"
        )

    if model_name not in {
        "lstm",
        "transformer"
    }:
        raise ValueError(model_name)

    verify_frozen_inputs()
    load_protocol()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA required for frozen E7 execution"
        )

    device = torch.device(device_name)

    if device.type != "cuda":
        raise RuntimeError(
            "Frozen E7 execution requires CUDA"
        )

    set_seed(seed)

    (
        X_train,
        y_train,
        l_train,
        X_val,
        y_val,
        l_val
    ) = load_train_validation()

    train_ds = SequenceDataset(
        X_train,
        y_train,
        l_train
    )

    val_ds = SequenceDataset(
        X_val,
        y_val,
        l_val
    )

    train_loader = make_train_loader(
        train_ds,
        seed
    )

    val_loader = make_eval_loader(
        val_ds
    )

    model = build_model(
        model_name
    ).to(device)

    pos_weight_value = (
        int((1 - y_train).sum())
        / int(y_train.sum())
    )

    pos_weight = torch.tensor(
        [pos_weight_value],
        dtype=torch.float32,
        device=device
    )

    # SUM reduction enables exact example-count normalization
    # for both complete and final partial accumulation groups.
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight,
        reduction="sum"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    best_pr = -float("inf")
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0

    history = []

    print("=" * 80)
    print("E7 VALIDATION-STAGE TRAINING")
    print("=" * 80)
    print("model =", model_name)
    print("seed =", seed)
    print("device =", device)
    print("TEST ACCESS = DISABLED")
    print("=" * 80)

    start = time.time()

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):
        train_loss, optimizer_steps = \
            train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device
            )

        val_pr = validation_pr_auc(
            model,
            val_loader,
            device
        )

        improved = val_pr > best_pr

        if improved:
            best_pr = val_pr
            best_epoch = epoch

            best_state = copy.deepcopy(
                {
                    k: v.detach().cpu()
                    for k, v
                    in model.state_dict().items()
                }
            )

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_pr_auc": val_pr,
                "optimizer_steps": optimizer_steps,
                "improved": improved
            }
        )

        print(
            f"epoch={epoch:02d} "
            f"| train_loss={train_loss:.8f} "
            f"| val_PR_AUC={val_pr:.8f} "
            f"| best={best_pr:.8f} "
            f"| stale={epochs_without_improvement}/{PATIENCE}"
        )

        if epochs_without_improvement >= PATIENCE:
            print(
                "EARLY_STOPPING_TRIGGERED"
            )
            break

    if best_state is None:
        raise RuntimeError(
            "No best checkpoint captured"
        )

    elapsed = time.time() - start

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINTS.mkdir(
        parents=True,
        exist_ok=True
    )

    run_id = f"{model_name}_seed{seed}"

    ckpt_path = (
        CHECKPOINTS
        / f"{run_id}_best.pt"
    )

    result_path = (
        RESULTS
        / f"{run_id}_validation.json"
    )

    if ckpt_path.exists() or result_path.exists():
        raise RuntimeError(
            f"Refusing overwrite for {run_id}"
        )

    torch.save(
        {
            "model": model_name,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_validation_pr_auc": best_pr,
            "state_dict": best_state,
            "input_sha256": EXPECTED_SHA[NPZ],
        },
        ckpt_path
    )

    result = {
        "experiment": "E7",
        "stage": "validation_training",
        "model": model_name,
        "seed": seed,

        "input_sha256":
            EXPECTED_SHA[NPZ],

        "best_epoch":
            best_epoch,

        "best_validation_pr_auc":
            best_pr,

        "epochs_executed":
            len(history),

        "elapsed_seconds":
            elapsed,

        "history":
            history,

        "test_accessed":
            False,

        "test_metrics_computed":
            False
    }

    result_path.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )

    print("\nBEST_VALIDATION_CHECKPOINT")
    print("best_epoch =", best_epoch)
    print(
        "best_validation_pr_auc =",
        best_pr
    )
    print("checkpoint =", ckpt_path)
    print("result =", result_path)
    print(
        "checkpoint_sha256 =",
        sha256(ckpt_path)
    )
    print(
        "result_sha256 =",
        sha256(result_path)
    )

    print("\nTEST_ACCESSED = False")
    print("TEST_METRICS_COMPUTED = False")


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
        choices=[
            "lstm",
            "transformer"
        ]
    )

    parser.add_argument(
        "--seed",
        type=int
    )

    parser.add_argument(
        "--device",
        default="cuda:0"
    )

    args = parser.parse_args()

    if args.audit:
        if (
            args.model is not None
            or args.seed is not None
        ):
            raise SystemExit(
                "--audit accepts no model/seed"
            )

        audit()
        return

    if args.model is None:
        raise SystemExit(
            "--run requires --model"
        )

    if args.seed is None:
        raise SystemExit(
            "--run requires --seed"
        )

    run_validation_training(
        args.model,
        args.seed,
        args.device
    )


if __name__ == "__main__":
    main()
