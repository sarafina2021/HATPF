from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path.home() / "FLCODES" / "anchor-1"
E5 = ROOT / "E5_corrected_backblaze"
E6 = ROOT / "E6_classical_baselines"

NPZ = Path(
    "/home/ndennis/hatpf_rebuild_2016/"
    "rebuild_outputs/sequences_official_2016.npz"
)

MEDIAN_FILE = (
    E5 / "e5_preprocessing" / "train_medians_seed_100.csv"
)

OUT_CSV = E6 / "E6_feature_engineering_validation.csv"
OUT_JSON = E6 / "E6_feature_engineering_validation.json"
OUT_TXT = E6 / "E6_feature_engineering_freeze.txt"

STATS = [
    "last",
    "mean",
    "std",
    "min",
    "max",
    "last_minus_first",
    "slope",
]

SAMPLE_N = 4096
SAMPLE_SEED = 20260915


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


# ----------------------------------------------------------------------
# Frozen vectorized implementation
# ----------------------------------------------------------------------

def engineer_features(X):
    """
    X: [N, 14, 23], finite after split-specific median imputation.

    Output order:
      for each raw SMART feature in frozen NPZ order:
        last, mean, std, min, max, last-first, OLS slope

    Shape: [N, 161]
    """

    X = np.asarray(X, dtype=np.float64)

    require(X.ndim == 3, "X must be rank 3.")
    require(X.shape[1] == 14, "Expected 14-day windows.")
    require(X.shape[2] == 23, "Expected 23 SMART features.")
    require(np.isfinite(X).all(), "Non-finite value before feature engineering.")

    last = X[:, -1, :]
    mean = X.mean(axis=1)

    # Population standard deviation, ddof=0.
    std = X.std(axis=1, ddof=0)

    minimum = X.min(axis=1)
    maximum = X.max(axis=1)
    delta = X[:, -1, :] - X[:, 0, :]

    t = np.arange(14, dtype=np.float64)
    tc = t - t.mean()
    denom = np.sum(tc ** 2)

    slope = np.einsum(
        "t,ntf->nf",
        tc,
        X,
        optimize=True
    ) / denom

    # [N, 23, 7], then feature-major flattening.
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
        axis=2,
    )

    F = F.reshape(X.shape[0], 23 * 7)

    require(F.shape[1] == 161, "Engineered width is not 161.")
    require(np.isfinite(F).all(), "Non-finite engineered feature.")

    return F.astype(np.float32)


# ----------------------------------------------------------------------
# Independent scalar reference
# ----------------------------------------------------------------------

def scalar_reference(window):
    """
    Deliberately independent/simple implementation for one 14x23 window.
    """

    window = np.asarray(window, dtype=np.float64)

    out = []

    t = np.arange(14, dtype=np.float64)
    tbar = np.mean(t)

    for j in range(23):
        x = window[:, j]

        xbar = np.mean(x)

        numerator = 0.0
        denominator = 0.0

        for k in range(14):
            numerator += (t[k] - tbar) * (x[k] - xbar)
            denominator += (t[k] - tbar) ** 2

        slope = numerator / denominator

        out.extend([
            x[-1],
            np.mean(x),
            np.std(x, ddof=0),
            np.min(x),
            np.max(x),
            x[-1] - x[0],
            slope,
        ])

    return np.asarray(out, dtype=np.float64)


print("=" * 78)
print("E6 GATE 1D — FEATURE-ENGINEERING IMPLEMENTATION VALIDATION")
print("=" * 78)


# ----------------------------------------------------------------------
# Load source metadata and sample
# ----------------------------------------------------------------------

with np.load(NPZ, allow_pickle=True) as z:
    X = z["X"]
    feature_names = [str(x) for x in z["feature_names"]]

    require(X.shape[1:] == (14, 23), f"Unexpected X shape: {X.shape}")
    require(len(feature_names) == 23, "Expected 23 feature names.")

    rng = np.random.default_rng(SAMPLE_SEED)

    idx = np.sort(
        rng.choice(
            X.shape[0],
            size=SAMPLE_N,
            replace=False
        )
    )

    sample_raw = np.asarray(
        X[idx],
        dtype=np.float64
    )


# ----------------------------------------------------------------------
# Apply frozen split-100 training medians
# ----------------------------------------------------------------------

m = pd.read_csv(MEDIAN_FILE)

require(len(m) == 23, "Median file does not contain 23 rows.")
require(
    m["feature"].astype(str).tolist() == feature_names,
    "Median feature order differs from NPZ."
)

medians = m["median"].to_numpy(dtype=np.float64)

require(np.isfinite(medians).all(), "Non-finite median.")

sample = sample_raw.copy()

nan_before = int(np.isnan(sample).sum())

for j in range(23):
    mask = np.isnan(sample[:, :, j])
    sample[:, :, j][mask] = medians[j]

nan_after = int(np.isnan(sample).sum())

require(nan_after == 0, "NaNs remain after median imputation.")
require(np.isfinite(sample).all(), "Non-finite values remain after imputation.")


# ----------------------------------------------------------------------
# Vectorized implementation
# ----------------------------------------------------------------------

F_full = engineer_features(sample)

require(
    F_full.shape == (SAMPLE_N, 161),
    f"Unexpected feature shape {F_full.shape}"
)


# ----------------------------------------------------------------------
# Independent scalar verification
# ----------------------------------------------------------------------

CHECK_N = 64

scalar_errors = []

for i in range(CHECK_N):
    ref = scalar_reference(sample[i])
    got = F_full[i].astype(np.float64)

    err = float(np.max(np.abs(ref - got)))

    scalar_errors.append(err)

max_scalar_error = max(scalar_errors)

# Float32 output can introduce small rounding differences.
require(
    np.allclose(
        F_full[:CHECK_N].astype(np.float64),
        np.vstack([
            scalar_reference(sample[i])
            for i in range(CHECK_N)
        ]),
        rtol=1e-5,
        atol=1e-5,
    ),
    f"Scalar/vectorized disagreement; max abs error={max_scalar_error}"
)


# ----------------------------------------------------------------------
# Chunked-vs-nonchunked verification
# ----------------------------------------------------------------------

chunk_sizes = [1, 7, 31, 257, 1024]

chunk_rows = []

for chunk_size in chunk_sizes:

    parts = []

    for start in range(0, SAMPLE_N, chunk_size):
        stop = min(start + chunk_size, SAMPLE_N)

        parts.append(
            engineer_features(
                sample[start:stop]
            )
        )

    F_chunk = np.concatenate(parts, axis=0)

    require(
        F_chunk.shape == F_full.shape,
        f"Chunk size {chunk_size}: shape mismatch."
    )

    exact = np.array_equal(F_chunk, F_full)

    max_diff = float(
        np.max(
            np.abs(
                F_chunk.astype(np.float64)
                - F_full.astype(np.float64)
            )
        )
    )

    require(
        exact,
        f"Chunk size {chunk_size}: not bitwise identical."
    )

    chunk_rows.append({
        "chunk_size": chunk_size,
        "shape_rows": F_chunk.shape[0],
        "shape_cols": F_chunk.shape[1],
        "bitwise_equal": exact,
        "max_abs_difference": max_diff,
    })


# ----------------------------------------------------------------------
# Controlled synthetic slope tests
# ----------------------------------------------------------------------

synthetic = np.empty(
    (4, 14, 23),
    dtype=np.float64
)

t = np.arange(14, dtype=np.float64)

# Constant series -> slope 0
synthetic[0] = 5.0

# x = 2t + 3 -> slope 2
synthetic[1] = (2.0 * t + 3.0)[:, None]

# x = -4t + 20 -> slope -4
synthetic[2] = (-4.0 * t + 20.0)[:, None]

# x = t -> slope 1
synthetic[3] = t[:, None]

F_syn = engineer_features(synthetic)

# slope is statistic index 6 inside each 7-stat feature block.
slope_cols = np.arange(6, 161, 7)

observed_slopes = [
    float(np.mean(F_syn[i, slope_cols]))
    for i in range(4)
]

expected_slopes = [0.0, 2.0, -4.0, 1.0]

require(
    np.allclose(
        observed_slopes,
        expected_slopes,
        atol=1e-6,
        rtol=0.0
    ),
    f"Synthetic slope test failed: {observed_slopes}"
)


# ----------------------------------------------------------------------
# Feature-name construction
# ----------------------------------------------------------------------

engineered_names = []

for feature in feature_names:
    for stat in STATS:
        engineered_names.append(
            f"{feature}__{stat}"
        )

require(
    len(engineered_names) == 161,
    "Feature-name count not 161."
)

require(
    len(set(engineered_names)) == 161,
    "Engineered feature names not unique."
)


# ----------------------------------------------------------------------
# Validation artifact
# ----------------------------------------------------------------------

audit = pd.DataFrame(chunk_rows)

audit["sample_n"] = SAMPLE_N
audit["nan_before_imputation"] = nan_before
audit["nan_after_imputation"] = nan_after
audit["scalar_check_windows"] = CHECK_N
audit["max_scalar_abs_error"] = max_scalar_error
audit["synthetic_slopes_pass"] = True

audit.to_csv(
    OUT_CSV,
    index=False
)


payload = {
    "gate": "E6_Gate_1D",
    "status": "PASS_FROZEN",
    "sample_seed": SAMPLE_SEED,
    "sample_n": SAMPLE_N,
    "scalar_check_windows": CHECK_N,
    "input_shape": [14, 23],
    "output_features": 161,
    "statistics_per_raw_feature": STATS,
    "standard_deviation_definition": "population ddof=0 over the 14 observations",
    "slope_definition": (
        "OLS slope of imputed SMART value against t=0,...,13 "
        "with intercept"
    ),
    "feature_order": "raw-feature-major, statistic-minor",
    "imputation_source": str(MEDIAN_FILE),
    "imputation_source_sha256": sha(MEDIAN_FILE),
    "nan_before_sample_imputation": nan_before,
    "nan_after_sample_imputation": nan_after,
    "max_scalar_abs_error": max_scalar_error,
    "chunk_sizes_checked": chunk_sizes,
    "chunked_bitwise_equal": True,
    "synthetic_expected_slopes": expected_slopes,
    "synthetic_observed_slopes": observed_slopes,
    "standard_scaler_applied": False,
    "rf_training_performed": False,
    "xgboost_training_performed": False,
    "validation_performance_inspected": False,
    "test_inference_performed": False,
    "engineered_feature_names": engineered_names,
}

OUT_JSON.write_text(
    json.dumps(payload, indent=2),
    encoding="utf-8"
)


OUT_TXT.write_text(
    f"""E6 FEATURE-ENGINEERING IMPLEMENTATION FREEZE

Status
------
PASS / FROZEN

Input
-----
14 days x 23 raw SMART variables.

Missing-value handling
----------------------
Split-specific E5 training-only raw SMART median.

Statistics per SMART variable
-----------------------------
last
mean
std
min
max
last_minus_first
OLS slope

Standard deviation
------------------
Population standard deviation, ddof=0, over the 14 imputed daily values.

OLS slope
---------
Ordinary least-squares slope against t = 0,...,13 with intercept.

Output width
------------
23 x 7 = 161 features.

Feature order
-------------
Raw-feature-major, statistic-minor.

Validation
----------
Controlled sample size: {SAMPLE_N}
Independent scalar windows checked: {CHECK_N}
Maximum scalar/vectorized absolute error: {max_scalar_error}

Chunk sizes checked:
{chunk_sizes}

Chunked versus full computation bitwise identical:
YES

Synthetic slope expectations:
{expected_slopes}

Synthetic slope observations:
{observed_slopes}

StandardScaler applied:
NO

RF training performed:
NO

XGBoost training performed:
NO

Validation performance inspected:
NO

Test inference performed:
NO
""",
    encoding="utf-8"
)


print("\nInput sample:", sample.shape)
print("Engineered sample:", F_full.shape)
print("NaNs before imputation:", nan_before)
print("NaNs after imputation:", nan_after)

print("\nIndependent scalar validation")
print("Windows checked:", CHECK_N)
print("Maximum absolute error:", max_scalar_error)

print("\nChunk validation")
print(audit[
    [
        "chunk_size",
        "bitwise_equal",
        "max_abs_difference"
    ]
].to_string(index=False))

print("\nSynthetic slope test")
for exp, obs in zip(expected_slopes, observed_slopes):
    print(f"expected={exp: .6f} observed={obs: .6f}")

print("\nFeature-name count:", len(engineered_names))
print("Unique feature-name count:", len(set(engineered_names)))

print("\nArtifacts")
for p in [OUT_CSV, OUT_JSON, OUT_TXT]:
    print(p)
    print("SHA256:", sha(p))

print("\nRF training performed: NO")
print("XGBoost training performed: NO")
print("Validation performance inspected: NO")
print("Test inference performed: NO")

print("\nGATE 1D STATUS: PASS / FROZEN")
