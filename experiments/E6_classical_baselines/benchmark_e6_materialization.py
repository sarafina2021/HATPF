from pathlib import Path
import hashlib
import json
import os
import resource
import shutil
import time

import numpy as np
import pandas as pd


ROOT = Path.home() / "FLCODES" / "anchor-1"
E5 = ROOT / "E5_corrected_backblaze"
E6 = ROOT / "E6_classical_baselines"

NPZ = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

MEDIAN_DIR = E5 / "e5_preprocessing"

OUT_JSON = E6 / "E6_materialization_benchmark.json"
OUT_TXT = E6 / "E6_materialization_benchmark.txt"

TMP = E6 / "_gate1e_benchmark.dat"

SAMPLE_N = 250_000
SAMPLE_SEED = 20260915

CHUNK_SIZES = [
    4096,
    16384,
    65536,
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def engineer_features(X):
    X = np.asarray(X, dtype=np.float64)

    last = X[:, -1, :]
    mean = X.mean(axis=1)
    std = X.std(axis=1, ddof=0)
    minimum = X.min(axis=1)
    maximum = X.max(axis=1)
    delta = X[:, -1, :] - X[:, 0, :]

    t = np.arange(14, dtype=np.float64)
    tc = t - t.mean()

    slope = np.einsum(
        "t,ntf->nf",
        tc,
        X,
        optimize=True
    ) / np.sum(tc ** 2)

    F = np.stack(
        [
            last,
            mean,
            std,
            minimum,
            maximum,
            delta,
            slope,
        ],
        axis=2
    ).reshape(
        X.shape[0],
        161
    )

    return F.astype(np.float32)


def load_medians(seed, feature_names):
    p = (
        MEDIAN_DIR
        / f"train_medians_seed_{seed}.csv"
    )

    df = pd.read_csv(p)

    require(
        df["feature"].astype(str).tolist()
        == feature_names,
        f"Seed {seed}: feature-order mismatch"
    )

    med = df["median"].to_numpy(
        dtype=np.float64
    )

    require(
        np.isfinite(med).all(),
        f"Seed {seed}: non-finite median"
    )

    return med


def impute_chunk(x, medians):
    x = np.asarray(
        x,
        dtype=np.float64
    ).copy()

    # Handle any non-finite source value as missing.
    for j in range(23):
        bad = ~np.isfinite(x[:, :, j])

        if bad.any():
            x[:, :, j][bad] = medians[j]

    require(
        np.isfinite(x).all(),
        "Non-finite value after imputation"
    )

    return x


print("=" * 78)
print("E6 GATE 1E-B — EXACT MATERIALIZATION BENCHMARK")
print("=" * 78)


# ----------------------------------------------------------------------
# Preconditions
# ----------------------------------------------------------------------

for p in [OUT_JSON, OUT_TXT]:
    require(
        not p.exists(),
        f"Output already exists: {p}"
    )

if TMP.exists():
    TMP.unlink()


# ----------------------------------------------------------------------
# Load deterministic sample
# ----------------------------------------------------------------------

with np.load(
    NPZ,
    allow_pickle=True,
    mmap_mode="r"
) as z:

    X = z["X"]

    feature_names = [
        str(x)
        for x in z["feature_names"]
    ]

    require(
        X.shape == (23249497, 14, 23),
        f"Unexpected X shape: {X.shape}"
    )

    rng = np.random.default_rng(
        SAMPLE_SEED
    )

    idx = np.sort(
        rng.choice(
            X.shape[0],
            size=SAMPLE_N,
            replace=False
        )
    )

    # Benchmark one varying-median split.
    medians = load_medians(
        100,
        feature_names
    )

    # Reference matrix.
    t0 = time.perf_counter()

    raw = np.asarray(
        X[idx],
        dtype=np.float64
    )

    raw = impute_chunk(
        raw,
        medians
    )

    reference = engineer_features(
        raw
    )

    reference_seconds = (
        time.perf_counter() - t0
    )


require(
    reference.shape
    == (SAMPLE_N, 161),
    "Reference shape mismatch"
)

require(
    np.isfinite(reference).all(),
    "Reference contains non-finite values"
)


# ----------------------------------------------------------------------
# Benchmark chunked memmap materialization
# ----------------------------------------------------------------------

benchmarks = []

for chunk_size in CHUNK_SIZES:

    if TMP.exists():
        TMP.unlink()

    mm = np.memmap(
        TMP,
        dtype="float32",
        mode="w+",
        shape=(SAMPLE_N, 161)
    )

    t0 = time.perf_counter()

    with np.load(
        NPZ,
        allow_pickle=True,
        mmap_mode="r"
    ) as z:

        X = z["X"]

        for start in range(
            0,
            SAMPLE_N,
            chunk_size
        ):
            stop = min(
                start + chunk_size,
                SAMPLE_N
            )

            chunk_idx = idx[
                start:stop
            ]

            raw_chunk = np.asarray(
                X[chunk_idx],
                dtype=np.float64
            )

            raw_chunk = impute_chunk(
                raw_chunk,
                medians
            )

            mm[start:stop] = (
                engineer_features(
                    raw_chunk
                )
            )

    mm.flush()

    elapsed = (
        time.perf_counter()
        - t0
    )

    reread = np.memmap(
        TMP,
        dtype="float32",
        mode="r",
        shape=(SAMPLE_N, 161)
    )

    bitwise_equal = bool(
        np.array_equal(
            reread,
            reference
        )
    )

    max_abs_difference = float(
        np.max(
            np.abs(
                reread.astype(np.float64)
                - reference.astype(np.float64)
            )
        )
    )

    file_bytes = TMP.stat().st_size

    rows_per_second = (
        SAMPLE_N / elapsed
    )

    projected_full_seconds = (
        23249497
        / rows_per_second
    )

    projected_full_gib = (
        23249497
        * 161
        * 4
        / 1024**3
    )

    benchmarks.append({
        "chunk_size": chunk_size,
        "sample_rows": SAMPLE_N,
        "elapsed_seconds": elapsed,
        "rows_per_second": rows_per_second,
        "bitwise_equal_to_reference": bitwise_equal,
        "max_abs_difference": max_abs_difference,
        "sample_file_bytes": file_bytes,
        "projected_full_matrix_seconds": projected_full_seconds,
        "projected_full_matrix_minutes": projected_full_seconds / 60.0,
        "projected_full_matrix_gib": projected_full_gib,
    })

    print(
        f"chunk={chunk_size:6d} | "
        f"{elapsed:8.3f}s | "
        f"{rows_per_second:10.1f} rows/s | "
        f"bitwise={bitwise_equal} | "
        f"maxdiff={max_abs_difference}"
    )

    del reread
    del mm

    TMP.unlink()


# ----------------------------------------------------------------------
# Select implementation chunk size by throughput only
# ----------------------------------------------------------------------

valid = [
    x for x in benchmarks
    if x["bitwise_equal_to_reference"]
    and x["max_abs_difference"] == 0.0
]

require(
    len(valid) == len(CHUNK_SIZES),
    "At least one chunk configuration failed exact-equivalence audit."
)

best = max(
    valid,
    key=lambda x: x["rows_per_second"]
)


# ----------------------------------------------------------------------
# Resource facts
# ----------------------------------------------------------------------

disk = shutil.disk_usage(E6)

peak_rss_kib = (
    resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss
)


payload = {
    "gate": "E6_Gate_1E-B",
    "status": "PASS",
    "purpose": (
        "Benchmark exact chunked disk-backed materialization "
        "without model fitting or metric inspection."
    ),
    "sample_seed": SAMPLE_SEED,
    "sample_rows": SAMPLE_N,
    "split_used_for_benchmark": 100,
    "output_dtype": "float32",
    "feature_width": 161,
    "reference_seconds": reference_seconds,
    "chunk_benchmarks": benchmarks,
    "selected_chunk_size": best["chunk_size"],
    "selection_basis": (
        "highest observed rows/second among configurations "
        "that are bitwise identical to the validated reference"
    ),
    "projected_full_matrix_gib":
        best["projected_full_matrix_gib"],
    "disk_free_gib":
        disk.free / 1024**3,
    "peak_process_rss_gib":
        peak_rss_kib / 1024**2,
    "scientific_changes": False,
    "sequence_subsampling_for_final_training": False,
    "rf_training_performed": False,
    "xgboost_training_performed": False,
    "validation_performance_inspected": False,
    "test_inference_performed": False,
}

OUT_JSON.write_text(
    json.dumps(
        payload,
        indent=2
    ),
    encoding="utf-8"
)


lines = [
    "E6 GATE 1E-B — EXACT MATERIALIZATION BENCHMARK",
    "",
    "Status",
    "------",
    "PASS",
    "",
    f"Sample rows: {SAMPLE_N}",
    "Split used: 100",
    "Feature width: 161",
    "Output dtype: float32",
    "",
    "Chunk benchmarks",
    "----------------",
]

for b in benchmarks:
    lines.extend([
        (
            f"chunk={b['chunk_size']} | "
            f"seconds={b['elapsed_seconds']:.6f} | "
            f"rows/s={b['rows_per_second']:.3f} | "
            f"bitwise={b['bitwise_equal_to_reference']} | "
            f"maxdiff={b['max_abs_difference']}"
        )
    ])

lines.extend([
    "",
    "Selected implementation chunk size",
    "----------------------------------",
    str(best["chunk_size"]),
    "",
    "Selection rule",
    "--------------",
    (
        "Highest measured throughput among configurations "
        "bitwise identical to the validated reference."
    ),
    "",
    "Projected full matrix size",
    "--------------------------",
    f"{best['projected_full_matrix_gib']:.6f} GiB",
    "",
    "Projected full materialization time",
    "------------------------------------",
    f"{best['projected_full_matrix_minutes']:.3f} minutes",
    "",
    "Scientific protocol changed",
    "---------------------------",
    "NO",
    "",
    "Final-training sequence subsampling",
    "-----------------------------------",
    "NO",
    "",
    "RF training performed",
    "---------------------",
    "NO",
    "",
    "XGBoost training performed",
    "--------------------------",
    "NO",
    "",
    "Validation performance inspected",
    "--------------------------------",
    "NO",
    "",
    "Test inference performed",
    "------------------------",
    "NO",
])

OUT_TXT.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)


print("\nSelected chunk size:", best["chunk_size"])
print(
    "Projected full matrix:",
    f"{best['projected_full_matrix_gib']:.3f} GiB"
)
print(
    "Projected materialization:",
    f"{best['projected_full_matrix_minutes']:.2f} min"
)

print(
    "Peak process RSS:",
    f"{peak_rss_kib / 1024**2:.3f} GiB"
)

print(
    "Current free disk:",
    f"{disk.free / 1024**3:.3f} GiB"
)

print("\nArtifacts")
for p in [OUT_JSON, OUT_TXT]:
    print(p)
    print("SHA256:", sha(p))

print("\nScientific protocol changed: NO")
print("Final-training sequence subsampling: NO")
print("RF training performed: NO")
print("XGBoost training performed: NO")
print("Validation performance inspected: NO")
print("Test inference performed: NO")

print("\nGATE 1E-B STATUS: PASS")
