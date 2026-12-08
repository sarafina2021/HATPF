
#!/usr/bin/env python3
"""
hdfs_homogeneous_transformer.py

Standalone homogeneous Transformer control for HATPF RQ3 on HDFS_v1.

Experimental unit:
    one labeled HDFS block sequence = one sample

Sequence construction:
    k = 20 events
    - shorter sequences are PADDED
    - longer sequences are TRUNCATED
    - no sliding-window expansion is used

Dataset:
    kagglehub.dataset_download(
        "ayenuryrr/loghub-hdfs-hadoop-distributed-file-system-data"
    )

Expected files:
    HDFS_v1/preprocessed/Event_traces.csv
    HDFS_v1/preprocessed/anomaly_label.csv

Default split:
    ordered 70/15/15
    train      : first 70%
    validation : next 15%
    test       : final 15%

Default homogeneous Transformer:
    d_model = 128
    heads = 4
    layers = 2
    feed-forward dim = 256
    dropout = 0.1

Default training:
    weighted BCE
    AdamW
    5 independent seeds
    threshold selected on validation set by best F1
    primary metrics include PR-AUC and F1

Run:
    python hdfs_homogeneous_transformer.py

Optional:
    python hdfs_homogeneous_transformer.py --epochs 20 --batch-size 256 --runs 5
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
    from torch.utils.data import DataLoader, Dataset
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


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------
# Sequence parsing
# ---------------------------------------------------------------------

def parse_feature_list(value):
    """
    Parse HDFS Event_traces.csv 'Features' column into a list.

    Handles examples such as:
      [1, 2, 3]
      ['E1', 'E2', 'E3']
      E1 E2 E3
    """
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
    """
    Normalize common event representations:
      E12 -> 12
      '12' -> 12
      otherwise keep as string
    """
    if isinstance(token, (int, np.integer)):
        return int(token)

    s = str(token).strip()

    if s.lower().startswith("e") and s[1:].isdigit():
        return int(s[1:])

    if s.isdigit():
        return int(s)

    return s


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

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
        raise FileNotFoundError(f"Missing: {traces_path}")

    if not labels_path.exists():
        raise FileNotFoundError(f"Missing: {labels_path}")

    print("=" * 76)
    print("HDFS HOMOGENEOUS TRANSFORMER - DATA PREPARATION")
    print("=" * 76)
    print("Dataset path:", dataset_path)
    print("Trace file:", traces_path)
    print("Label file:", labels_path)

    traces = pd.read_csv(traces_path)
    labels = pd.read_csv(labels_path)

    print(f"\nRaw Event_traces rows : {len(traces):,}")
    print(f"Raw label rows        : {len(labels):,}")

    merged = traces.merge(
        labels[["BlockId", "Label"]],
        on="BlockId",
        how="inner",
        suffixes=("_trace", "_label"),
    )

    if "Features" not in merged.columns:
        raise KeyError(
            "'Features' column not found in Event_traces.csv. "
            f"Columns: {list(merged.columns)}"
        )

    label_col = "Label_label"
    if label_col not in merged.columns:
        if "Label" in merged.columns:
            label_col = "Label"
        else:
            raise KeyError("Could not locate merged label column.")

    y_series = (
        merged[label_col]
        .astype(str)
        .str.lower()
        .map({
            "normal": 0,
            "success": 0,
            "anomaly": 1,
            "fail": 1,
        })
    )

    valid = y_series.notna()
    if not valid.all():
        print(
            f"WARNING: dropping {(~valid).sum():,} rows "
            "with unrecognized labels."
        )
        merged = merged.loc[valid].reset_index(drop=True)
        y_series = y_series.loc[valid].reset_index(drop=True)

    y = y_series.astype(np.float32).to_numpy()

    # ---------------------------------------------------------------
    # Parse block-level event sequences
    # ---------------------------------------------------------------

    sequences = [
        [normalize_event_token(tok) for tok in parse_feature_list(value)]
        for value in merged["Features"]
    ]

    lengths = np.asarray([len(seq) for seq in sequences], dtype=np.int64)

    print("\nBlock sequence statistics:")
    print(f" Total blocks       : {len(sequences):,}")
    print(f" Normal             : {int((y == 0).sum()):,}")
    print(f" Anomalous          : {int((y == 1).sum()):,}")
    print(f" Anomaly rate       : {100*y.mean():.4f}%")
    print(f" Mean events/block  : {lengths.mean():.4f}")
    print(f" Median             : {np.median(lengths):.0f}")
    print(f" Minimum            : {lengths.min()}")
    print(f" Maximum            : {lengths.max()}")
    print(f" Length <  {k:<3}      : {int((lengths < k).sum()):,}")
    print(f" Length == {k:<3}      : {int((lengths == k).sum()):,}")
    print(f" Length >  {k:<3}      : {int((lengths > k).sum()):,}")

    # ---------------------------------------------------------------
    # Vocabulary
    # 0 = PAD
    # ---------------------------------------------------------------

    unique_tokens = sorted(
        {tok for seq in sequences for tok in seq},
        key=lambda z: str(z),
    )

    token_to_id = {
        tok: idx + 1
        for idx, tok in enumerate(unique_tokens)
    }

    vocab_size = len(token_to_id) + 1

    print(f"\nVocabulary size including PAD: {vocab_size:,}")

    # ---------------------------------------------------------------
    # One sample per block:
    # truncate/pad to exactly k events
    # ---------------------------------------------------------------

    x = np.zeros((len(sequences), k), dtype=np.int64)
    padding_mask = np.ones((len(sequences), k), dtype=bool)

    for i, seq in enumerate(sequences):
        ids = [token_to_id[tok] for tok in seq[:k]]

        if ids:
            x[i, :len(ids)] = ids
            padding_mask[i, :len(ids)] = False

    # ---------------------------------------------------------------
    # Ordered 70/15/15 split
    # ---------------------------------------------------------------

    n = len(y)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_slice = slice(0, n_train)
    val_slice = slice(n_train, n_train + n_val)
    test_slice = slice(n_train + n_val, n)

    x_train = x[train_slice]
    y_train = y[train_slice]
    m_train = padding_mask[train_slice]

    x_val = x[val_slice]
    y_val = y[val_slice]
    m_val = padding_mask[val_slice]

    x_test = x[test_slice]
    y_test = y[test_slice]
    m_test = padding_mask[test_slice]

    print("\nOrdered 70/15/15 split:")
    for name, yy in [
        ("train", y_train),
        ("validation", y_val),
        ("test", y_test),
    ]:
        positives = int(yy.sum())
        print(
            f" {name:>10}: n={len(yy):,}, "
            f"normal={len(yy)-positives:,}, "
            f"anomaly={positives:,}, "
            f"rate={100*yy.mean():.4f}%"
        )

    metadata = {
        "dataset": "HDFS_v1",
        "dataset_path": str(dataset_path),
        "experimental_unit": "one labeled HDFS block sequence",
        "sequence_length_k": int(k),
        "sequence_rule": (
            "pad if shorter than k; truncate if longer than k; "
            "no sliding-window expansion"
        ),
        "total_samples": int(len(y)),
        "normal_samples": int((y == 0).sum()),
        "anomalous_samples": int((y == 1).sum()),
        "anomaly_rate": float(y.mean()),
        "mean_sequence_length": float(lengths.mean()),
        "median_sequence_length": float(np.median(lengths)),
        "min_sequence_length": int(lengths.min()),
        "max_sequence_length": int(lengths.max()),
        "shorter_than_k": int((lengths < k).sum()),
        "equal_to_k": int((lengths == k).sum()),
        "longer_than_k": int((lengths > k).sum()),
        "vocab_size_including_pad": int(vocab_size),
        "split": {
            "type": "ordered 70/15/15",
            "train_samples": int(len(y_train)),
            "train_anomalies": int(y_train.sum()),
            "validation_samples": int(len(y_val)),
            "validation_anomalies": int(y_val.sum()),
            "test_samples": int(len(y_test)),
            "test_anomalies": int(y_test.sum()),
        },
    }

    return (
        HDFSDataset(
            torch.from_numpy(x_train),
            torch.from_numpy(y_train),
            torch.from_numpy(m_train),
        ),
        HDFSDataset(
            torch.from_numpy(x_val),
            torch.from_numpy(y_val),
            torch.from_numpy(m_val),
        ),
        HDFSDataset(
            torch.from_numpy(x_test),
            torch.from_numpy(y_test),
            torch.from_numpy(m_test),
        ),
        vocab_size,
        metadata,
    )


# ---------------------------------------------------------------------
# Shared homogeneous Transformer
# ---------------------------------------------------------------------

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer(
            "pe",
            pe.unsqueeze(0),
            persistent=False,
        )

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class HomogeneousTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_len=128,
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
            dim_feedforward=dim_feedforward,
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
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x, padding_mask):
        x = self.embedding(x)
        x = self.positional(x)

        x = self.encoder(
            x,
            src_key_padding_mask=padding_mask,
        )

        valid = (~padding_mask).float().unsqueeze(-1)

        pooled = (
            (x * valid).sum(dim=1)
            / valid.sum(dim=1).clamp_min(1.0)
        )

        pooled = self.norm(pooled)

        return self.classifier(pooled).squeeze(-1)


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def compute_metrics(y_true, y_prob, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y_true, y_prob)
        ),
        "brier": float(
            brier_score_loss(y_true, y_prob)
        ),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, y_prob)
        )
    else:
        metrics["roc_auc"] = float("nan")

    return metrics


def choose_threshold_by_validation_f1(y_true, y_prob):
    thresholds = np.linspace(0.05, 0.95, 181)

    scores = [
        f1_score(
            y_true,
            (y_prob >= t).astype(int),
            zero_division=0,
        )
        for t in thresholds
    ]

    return float(thresholds[int(np.argmax(scores))])


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

def make_loader(dataset, batch_size, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def unpack_batch(batch, device):
    x, y, mask = batch

    return (
        x.to(device),
        y.float().to(device),
        mask.to(device),
    )


def predict(model, loader, device):
    model.eval()

    probs = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            x, y, mask = unpack_batch(batch, device)

            logits = model(
                x,
                padding_mask=mask,
            )

            p = torch.sigmoid(logits)

            probs.extend(
                p.detach().cpu().numpy().tolist()
            )
            labels.extend(
                y.detach().cpu().numpy().tolist()
            )

    return np.asarray(labels), np.asarray(probs)


def train_one_run(
    train_ds,
    val_ds,
    test_ds,
    vocab_size,
    args,
    seed,
):
    seed_everything(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and not args.cpu
        else "cpu"
    )

    print("\nDevice:", device)

    model = HomogeneousTransformer(
        vocab_size=vocab_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.layers,
        dim_feedforward=args.ff_dim,
        dropout=args.dropout,
        max_len=max(args.k, 64),
    ).to(device)

    train_loader = make_loader(
        train_ds,
        args.batch_size,
        shuffle=True,
    )
    val_loader = make_loader(
        val_ds,
        args.batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_ds,
        args.batch_size,
        shuffle=False,
    )

    train_labels = train_ds.y.detach().cpu().numpy().astype(int)
    positives = max(int((train_labels == 1).sum()), 1)
    negatives = max(int((train_labels == 0).sum()), 1)

    pos_weight_value = negatives / positives

    print(
        f"Training class counts: "
        f"normal={negatives:,}, anomaly={positives:,}"
    )
    print(
        f"Positive-class weight: {pos_weight_value:.4f}"
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [pos_weight_value],
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_state = None
    best_val_pr_auc = -np.inf
    no_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_seen = 0

        for batch in train_loader:
            x, y, mask = unpack_batch(batch, device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(
                x,
                padding_mask=mask,
            )

            loss = criterion(logits, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            n = y.size(0)
            total_loss += float(loss.item()) * n
            total_seen += n

        train_loss = total_loss / max(total_seen, 1)

        val_y, val_prob = predict(
            model,
            val_loader,
            device,
        )

        val_pr_auc = average_precision_score(
            val_y,
            val_prob,
        )

        val_threshold = choose_threshold_by_validation_f1(
            val_y,
            val_prob,
        )

        val_metrics = compute_metrics(
            val_y,
            val_prob,
            val_threshold,
        )

        scheduler.step(val_pr_auc)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_pr_auc": float(val_pr_auc),
            "val_f1": val_metrics["f1"],
            "val_threshold": float(val_threshold),
        })

        print(
            f"Epoch {epoch:02d} | "
            f"loss={train_loss:.6f} | "
            f"val PR-AUC={val_pr_auc:.6f} | "
            f"val F1={val_metrics['f1']:.6f} | "
            f"thr={val_threshold:.3f}"
        )

        if val_pr_auc > best_val_pr_auc + 1e-6:
            best_val_pr_auc = float(val_pr_auc)

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            no_improvement = 0
        else:
            no_improvement += 1

            if no_improvement >= args.patience:
                print("Early stopping.")
                break

    if best_state is None:
        raise RuntimeError(
            "Training finished without a valid checkpoint."
        )

    model.load_state_dict(best_state)

    # Threshold is selected ONLY using validation predictions
    # from the best checkpoint.
    val_y, val_prob = predict(
        model,
        val_loader,
        device,
    )

    threshold = choose_threshold_by_validation_f1(
        val_y,
        val_prob,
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
        "best_val_pr_auc": float(best_val_pr_auc),
        "selected_threshold": float(threshold),
        "test_metrics": metrics,
        "history": history,
    }


# ---------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------

def summarize_runs(results):
    names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "brier",
        "roc_auc",
    ]

    summary = {}

    for name in names:
        values = np.asarray(
            [r["test_metrics"][name] for r in results],
            dtype=float,
        )

        summary[name] = {
            "mean": float(np.nanmean(values)),
            "std": (
                float(np.nanstd(values, ddof=1))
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
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for run in results:
        row = {
            "seed": run["seed"],
            "threshold": run["selected_threshold"],
        }
        row.update(run["test_metrics"])
        rows.append(row)

    runs_csv = (
        out_dir
        / "homogeneous_transformer_hdfs_runs.csv"
    )

    pd.DataFrame(rows).to_csv(
        runs_csv,
        index=False,
    )

    summary = summarize_runs(results)

    payload = {
        "experiment": (
            "RQ3 homogeneous Transformer control - HDFS"
        ),
        "data_metadata": metadata,
        "configuration": vars(args),
        "summary": summary,
        "runs": results,
    }

    json_path = (
        out_dir
        / "homogeneous_transformer_hdfs.json"
    )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 76)
    print("FINAL HDFS HOMOGENEOUS CONTROL RESULTS")
    print("=" * 76)

    for metric, stats in summary.items():
        print(
            f"{metric:>10}: "
            f"{stats['mean']:.6f} "
            f"± {stats['std']:.6f}"
        )

    print("\nSaved:")
    print(" ", runs_csv)
    print(" ", json_path)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Standalone HDFS homogeneous Transformer control for HATPF RQ3."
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
        "--layers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--ff-dim",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--output-dir",
        default="rq3_hdfs_results",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
    )

    return parser.parse_args()


def main():
    warnings.filterwarnings("ignore", category=UserWarning)

    args = parse_args()

    print("=" * 76)
    print("RQ3 - HDFS HOMOGENEOUS TRANSFORMER CONTROL")
    print("=" * 76)

    train_ds, val_ds, test_ds, vocab_size, metadata = prepare_hdfs(
        k=args.k
    )

    results = []

    for run_idx in range(args.runs):
        seed = args.seed + run_idx

        print(
            "\n"
            + "#" * 76
            + f"\nRUN {run_idx+1}/{args.runs} | seed={seed}"
            + "\n"
            + "#" * 76
        )

        result = train_one_run(
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
            vocab_size=vocab_size,
            args=args,
            seed=seed,
        )

        results.append(result)

        print("\nTest metrics:")
        for key, value in result["test_metrics"].items():
            print(f"  {key}: {value:.6f}")

    save_results(
        results=results,
        metadata=metadata,
        args=args,
    )


if __name__ == "__main__":
    main()
