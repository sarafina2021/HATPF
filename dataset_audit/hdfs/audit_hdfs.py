
#!/usr/bin/env python3
"""
audit_hdfs.py

Audit the exact HDFS LogHub dataset used for the HATPF software pipeline.
This script does NOT train a model.

It reports:
- Exact dataset path/version
- Available HDFS sub-datasets
- HDFS_v1 labeled block counts
- Normal/anomaly counts and anomaly rate
- Event_traces.csv schema
- Parsed feature-sequence length statistics
- Number of unique event IDs
- How many block sequences are shorter/equal/longer than k=20
- Candidate sample counts under:
    A) one sample per block with truncate/pad to k=20
    B) sliding windows of length k=20 within each block sequence, stride=1
- Ordered 70/15/15 split class distributions
- Useful CSV/JSON summaries saved to disk

Run:
    python audit_hdfs.py

Optional:
    python audit_hdfs.py --k 20 --output-dir hdfs_audit
"""

import argparse
import ast
import json
from collections import Counter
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


def parse_feature_list(value):
    """
    Parse Event_traces.csv Features into a Python list.

    Handles:
      [1, 2, 3]
      ['E1', 'E2', 'E3']
      E1 E2 E3
      comma-separated strings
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

    cleaned = (
        text.replace("[", " ")
        .replace("]", " ")
        .replace(",", " ")
        .replace("'", " ")
        .replace('"', " ")
    )

    return [tok for tok in cleaned.split() if tok]


def normalize_event_token(token):
    if isinstance(token, (np.integer, int)):
        return int(token)

    s = str(token).strip()

    if s.lower().startswith("e") and s[1:].isdigit():
        return int(s[1:])

    if s.isdigit():
        return int(s)

    return s


def summarize_split(labels, start, end, name):
    arr = labels[start:end]
    n = len(arr)
    pos = int(arr.sum())
    neg = n - pos
    rate = pos / n if n else float("nan")

    return {
        "split": name,
        "start_index": int(start),
        "end_index_exclusive": int(end),
        "samples": int(n),
        "normal": int(neg),
        "anomaly": int(pos),
        "anomaly_rate": float(rate),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--output-dir", default="hdfs_audit")
    args = parser.parse_args()

    k = args.k
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = Path(
        kagglehub.dataset_download(
            "ayenuryrr/loghub-hdfs-hadoop-distributed-file-system-data"
        )
    )

    print("=" * 80)
    print("HDFS DATASET AUDIT")
    print("=" * 80)
    print("Dataset path:", path)
    print("Kaggle version directory:", path.name)

    top_level = sorted([p.name for p in path.iterdir()])
    print("\nTop-level contents:")
    for name in top_level:
        print(" -", name)

    hdfs_v1 = path / "HDFS_v1"
    traces_path = hdfs_v1 / "preprocessed" / "Event_traces.csv"
    labels_path = hdfs_v1 / "preprocessed" / "anomaly_label.csv"
    occurrence_path = hdfs_v1 / "preprocessed" / "Event_occurrence_matrix.csv"
    template_path = hdfs_v1 / "preprocessed" / "HDFS.log_templates.csv"

    required = [traces_path, labels_path]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    print("\nCore files:")
    for p in [traces_path, labels_path, occurrence_path, template_path]:
        print(" -", p.relative_to(path), "| exists =", p.exists())

    print("\nLoading labels...")
    labels = pd.read_csv(labels_path)
    print("Label rows:", len(labels))
    print("Label columns:", list(labels.columns))

    label_map = (
        labels["Label"]
        .astype(str)
        .str.lower()
        .map({
            "normal": 0,
            "success": 0,
            "anomaly": 1,
            "fail": 1,
        })
    )

    if label_map.isna().any():
        unknown = labels.loc[label_map.isna(), "Label"].value_counts()
        print("\nWARNING: unknown labels found:")
        print(unknown)
        labels = labels.loc[label_map.notna()].copy()
        label_map = label_map.loc[label_map.notna()]

    y_all = label_map.astype(int).to_numpy()

    total = len(y_all)
    anomaly = int(y_all.sum())
    normal = total - anomaly
    anomaly_rate = anomaly / total

    print("\nLabel distribution:")
    print(f" Total labeled blocks : {total:,}")
    print(f" Normal blocks        : {normal:,}")
    print(f" Anomalous blocks     : {anomaly:,}")
    print(f" Anomaly rate         : {100*anomaly_rate:.4f}%")
    print(f" Class ratio A:N      : 1:{normal/anomaly:.2f}")

    print("\nLoading Event_traces.csv...")
    traces = pd.read_csv(traces_path)
    print("Trace rows:", len(traces))
    print("Trace columns:", list(traces.columns))

    print("\nMerging traces with labels on BlockId...")
    merged = traces.merge(
        labels[["BlockId", "Label"]],
        on="BlockId",
        how="inner",
        suffixes=("_trace", "_label"),
    )
    print("Merged rows:", len(merged))
    print("Unique merged BlockIds:", merged["BlockId"].nunique())

    if len(merged) != merged["BlockId"].nunique():
        print(
            "WARNING: Event_traces.csv contains duplicate BlockIds after merge."
        )

    if "Features" not in merged.columns:
        raise KeyError(
            "Event_traces.csv does not contain a 'Features' column."
        )

    print("\nParsing event sequences...")
    parsed_sequences = []
    token_counter = Counter()

    for value in merged["Features"]:
        seq = [normalize_event_token(t) for t in parse_feature_list(value)]
        parsed_sequences.append(seq)
        token_counter.update(seq)

    lengths = np.asarray([len(seq) for seq in parsed_sequences], dtype=int)

    print("\nEvent sequence length statistics:")
    if len(lengths):
        percentiles = np.percentile(
            lengths,
            [0, 1, 5, 25, 50, 75, 90, 95, 99, 100],
        )
        names = [
            "min", "p01", "p05", "p25", "median",
            "p75", "p90", "p95", "p99", "max",
        ]
        for name, value in zip(names, percentiles):
            print(f" {name:>6}: {value:.2f}")

        print(f" mean  : {lengths.mean():.4f}")
        print(f" std   : {lengths.std(ddof=1):.4f}")
    else:
        print("No parsed sequences found.")

    shorter = int((lengths < k).sum())
    equal = int((lengths == k).sum())
    longer = int((lengths > k).sum())
    at_least = int((lengths >= k).sum())

    print(f"\nRelationship to k={k}:")
    print(f" length <  k : {shorter:,}")
    print(f" length == k : {equal:,}")
    print(f" length >  k : {longer:,}")
    print(f" length >= k : {at_least:,}")

    unique_tokens = len(token_counter)
    print("\nEvent vocabulary:")
    print(f" Unique event tokens : {unique_tokens:,}")
    print(" 20 most common:")
    for token, count in token_counter.most_common(20):
        print(f"   {str(token):>10}: {count:,}")

    # Strategy A: one sample per labeled block sequence.
    one_sample_per_block = len(merged)

    # Strategy B: sliding windows inside each block sequence.
    # For sequence length L, number of windows is max(0, L-k+1).
    sliding_counts = np.maximum(lengths - k + 1, 0)
    sliding_total = int(sliding_counts.sum())

    # Need anomaly labels from merged.
    merged_label = (
        merged["Label_label"]
        .astype(str)
        .str.lower()
        .map({
            "normal": 0,
            "success": 0,
            "anomaly": 1,
            "fail": 1,
        })
    )

    if merged_label.isna().any():
        raise ValueError("Unknown merged HDFS labels found.")

    y_merged = merged_label.astype(int).to_numpy()

    sliding_positive = int(
        sliding_counts[y_merged == 1].sum()
    )
    sliding_negative = int(
        sliding_counts[y_merged == 0].sum()
    )

    print("\nCandidate sample constructions:")
    print("A) One sample per BlockId, truncate/pad to k")
    print(f"   samples           : {one_sample_per_block:,}")
    print(
        f"   anomalous samples : {int(y_merged.sum()):,}"
    )
    print(
        f"   normal samples    : {int((y_merged == 0).sum()):,}"
    )

    print(f"\nB) Sliding windows of length k={k}, stride=1 within each block")
    print(f"   samples           : {sliding_total:,}")
    print(f"   anomalous windows : {sliding_positive:,}")
    print(f"   normal windows    : {sliding_negative:,}")

    if sliding_total > 0:
        print(
            f"   anomaly rate      : "
            f"{100*sliding_positive/sliding_total:.4f}%"
        )

    # Ordered 70/15/15 split on the one-sample-per-block representation.
    n = len(y_merged)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    split_rows = [
        summarize_split(y_merged, 0, n_train, "train"),
        summarize_split(
            y_merged,
            n_train,
            n_train + n_val,
            "validation",
        ),
        summarize_split(
            y_merged,
            n_train + n_val,
            n,
            "test",
        ),
    ]

    print("\nOrdered 70/15/15 split diagnostics:")
    for row in split_rows:
        print(
            f" {row['split']:>10}: "
            f"n={row['samples']:,}, "
            f"anomaly={row['anomaly']:,}, "
            f"normal={row['normal']:,}, "
            f"rate={100*row['anomaly_rate']:.4f}%"
        )

    # Save block-level audit.
    block_audit = pd.DataFrame({
        "BlockId": merged["BlockId"],
        "label": y_merged,
        "sequence_length": lengths,
        f"sliding_windows_k{k}": sliding_counts,
    })

    block_csv = out_dir / f"hdfs_block_audit_k{k}.csv"
    block_audit.to_csv(block_csv, index=False)

    split_csv = out_dir / "hdfs_ordered_split_summary.csv"
    pd.DataFrame(split_rows).to_csv(split_csv, index=False)

    summary = {
        "dataset_path": str(path),
        "k": int(k),
        "top_level_contents": top_level,
        "labels": {
            "total_blocks": int(total),
            "normal": int(normal),
            "anomaly": int(anomaly),
            "anomaly_rate": float(anomaly_rate),
            "anomaly_to_normal_ratio": float(normal / anomaly),
        },
        "merged": {
            "rows": int(len(merged)),
            "unique_blocks": int(merged["BlockId"].nunique()),
        },
        "sequence_lengths": {
            "min": int(lengths.min()) if len(lengths) else None,
            "max": int(lengths.max()) if len(lengths) else None,
            "mean": float(lengths.mean()) if len(lengths) else None,
            "median": float(np.median(lengths)) if len(lengths) else None,
            "std": float(lengths.std(ddof=1)) if len(lengths) > 1 else None,
            "lt_k": shorter,
            "eq_k": equal,
            "gt_k": longer,
            "ge_k": at_least,
        },
        "event_vocabulary": {
            "unique_tokens": int(unique_tokens),
        },
        "candidate_constructions": {
            "one_sample_per_block": {
                "total": int(one_sample_per_block),
                "anomaly": int(y_merged.sum()),
                "normal": int((y_merged == 0).sum()),
            },
            "sliding_k_stride1": {
                "total": int(sliding_total),
                "anomaly": int(sliding_positive),
                "normal": int(sliding_negative),
                "anomaly_rate": (
                    float(sliding_positive / sliding_total)
                    if sliding_total > 0
                    else None
                ),
            },
        },
        "ordered_split": split_rows,
    }

    summary_json = out_dir / f"hdfs_audit_summary_k{k}.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved:")
    print(" ", block_csv)
    print(" ", split_csv)
    print(" ", summary_json)

    print("\n" + "=" * 80)
    print("AUDIT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
