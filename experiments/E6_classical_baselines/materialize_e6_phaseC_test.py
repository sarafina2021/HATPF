from pathlib import Path
import argparse
import hashlib
import json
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

SPLIT_DIR = E5 / "e5_splits"
MEDIAN_DIR = E5 / "e5_preprocessing"

PHASEB_FREEZE = (
    E6 / "E6_phaseB_global_test_unlock_freeze.json"
)

EXPECTED_PHASEB_SHA256 = (
    "e68139d21bd7cbc4e84883491165c1bcc"
    "305e82c4a78be8078ac7b3cf1d9c494"
)

EXPECTED_NPZ_SHA256 = (
    "449cf14167128fd53b6941320360cd9ac"
    "2a69f1dc7e23e17c2ea46e4a7e18454"
)

CHUNK = 16384
WIDTH = 161

X_CACHE = (
    E6 / "phaseC_cache" / "X.npy"
)

EXPECTED_X_CACHE_SHA256 = (
    "158106e1c77479b3251586bd0327c0bba"
    "735f4f6661336902482c0bb7956d705"
)


def sha(path, block=8 * 1024 * 1024):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            b = f.read(block)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


# ------------------------------------------------------------------
# Frozen E6 feature engineering.
#
# This is intentionally identical to the Phase-A production
# materializer. Do not modify during Phase C.
# ------------------------------------------------------------------

def engineer_features(X):
    X = np.asarray(
        X,
        dtype=np.float64
    )

    require(
        X.ndim == 3
        and X.shape[1:] == (14, 23),
        f"Unexpected chunk shape: {X.shape}"
    )

    require(
        np.isfinite(X).all(),
        "Non-finite input after imputation."
    )

    last = X[:, -1, :]
    mean = X.mean(axis=1)

    std = X.std(
        axis=1,
        ddof=0
    )

    minimum = X.min(axis=1)
    maximum = X.max(axis=1)

    delta = (
        X[:, -1, :]
        - X[:, 0, :]
    )

    t = np.arange(
        14,
        dtype=np.float64
    )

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
        WIDTH
    )

    F = F.astype(
        np.float32
    )

    require(
        np.isfinite(F).all(),
        "Non-finite engineered feature."
    )

    return F


def load_medians(
    seed,
    feature_names
):
    p = (
        MEDIAN_DIR
        / f"train_medians_seed_{seed}.csv"
    )

    require(
        p.exists(),
        f"Missing median file: {p}"
    )

    df = pd.read_csv(p)

    require(
        len(df) == 23,
        f"Seed {seed}: median row count != 23"
    )

    require(
        df["feature"].astype(str).tolist()
        == feature_names,
        f"Seed {seed}: median feature order mismatch"
    )

    med = df[
        "median"
    ].to_numpy(
        dtype=np.float64
    )

    require(
        np.isfinite(med).all(),
        f"Seed {seed}: non-finite median"
    )

    return p, med


def impute(
    X,
    medians
):
    X = np.asarray(
        X,
        dtype=np.float64
    ).copy()

    for j in range(23):

        bad = ~np.isfinite(
            X[:, :, j]
        )

        if bad.any():
            X[:, :, j][bad] = (
                medians[j]
            )

    require(
        np.isfinite(X).all(),
        "Non-finite values remain after imputation."
    )

    return X


def verify_phaseB_freeze(seed):
    require(
        PHASEB_FREEZE.exists(),
        (
            "Phase-B global freeze missing: "
            f"{PHASEB_FREEZE}"
        )
    )

    actual_sha = sha(
        PHASEB_FREEZE
    )

    require(
        actual_sha
        == EXPECTED_PHASEB_SHA256,
        (
            "Phase-B freeze SHA256 mismatch. "
            "TEST MATERIALIZATION REFUSED."
        )
    )

    with open(
        PHASEB_FREEZE,
        encoding="utf-8"
    ) as f:
        freeze = json.load(f)

    require(
        freeze.get("status")
        == "FROZEN_TEST_UNLOCK_AUTHORIZED",
        (
            "Phase-B status does not authorize "
            "test access."
        )
    )

    require(
        freeze.get(
            "scientific_protocol_changed"
        ) is False,
        (
            "Phase-B freeze reports scientific "
            "protocol change."
        )
    )

    scope = freeze.get(
        "scope",
        {}
    )

    require(
        scope.get("split_seeds")
        == list(range(100, 110)),
        "Frozen split-seed scope mismatch."
    )

    require(
        scope.get("total_models")
        == 20,
        "Frozen model count != 20."
    )

    require(
        scope.get(
            "validation_thresholds"
        ) == 20,
        "Frozen threshold count != 20."
    )

    manifest = freeze.get(
        "manifest",
        []
    )

    entries = [
        x
        for x in manifest
        if x.get("split_seed") == seed
    ]

    require(
        len(entries) == 2,
        (
            f"Seed {seed}: expected exactly "
            "two frozen model entries."
        )
    )

    require(
        {
            x.get("model")
            for x in entries
        } == {"rf", "xgb"},
        (
            f"Seed {seed}: frozen RF/XGB "
            "entries incomplete."
        )
    )

    return actual_sha


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--seed",
        type=int,
        required=True
    )

    args = ap.parse_args()
    seed = args.seed

    require(
        seed in range(100, 110),
        "Seed must be 100-109."
    )

    print("=" * 78)
    print(
        "E6 PHASE C — HELD-OUT TEST "
        "MATERIALIZATION"
    )
    print("=" * 78)

    print(
        f"Split seed                  : {seed}"
    )

    print(
        "Requested partition         : TEST ONLY"
    )

    print(
        "Model fitting               : PROHIBITED"
    )

    print(
        "Threshold optimization      : PROHIBITED"
    )

    print(
        "Test prediction             : NOT PERFORMED HERE"
    )

    print(
        "Test metric computation     : NOT PERFORMED HERE"
    )

    print()

    # --------------------------------------------------------------
    # Phase-B authorization.
    # --------------------------------------------------------------

    freeze_sha = verify_phaseB_freeze(
        seed
    )

    print(
        "Phase-B freeze verification : PASS"
    )

    print(
        f"Phase-B SHA256              : {freeze_sha}"
    )

    # --------------------------------------------------------------
    # Frozen split and preprocessing inputs.
    # --------------------------------------------------------------

    split_file = (
        SPLIT_DIR
        / f"drive_split_seed_{seed}.csv"
    )

    require(
        split_file.exists(),
        f"Missing split manifest: {split_file}"
    )

    split = pd.read_csv(
        split_file
    )

    require(
        len(split) == 81173,
        "Unexpected drive manifest length."
    )

    drive_to_partition = dict(
        zip(
            split[
                "serial_number"
            ].astype(str),

            split[
                "partition"
            ].astype(str)
        )
    )

    require(
        NPZ.exists(),
        f"Missing NPZ: {NPZ}"
    )

    # The canonical NPZ hash is frozen by E5.
    actual_npz_sha = sha(NPZ)

    require(
        actual_npz_sha
        == EXPECTED_NPZ_SHA256,
        "Canonical sequence NPZ SHA256 mismatch."
    )

    with np.load(
        NPZ,
        allow_pickle=True,
        mmap_mode="r"
    ) as z:

        # X is the exact byte-extracted X.npy member of the
        # canonical E5 NPZ. The frozen SHA is verified before use.
        require(
            X_CACHE.exists(),
            f"Missing canonical X cache: {X_CACHE}"
        )

        actual_x_cache_sha = sha(X_CACHE)

        require(
            actual_x_cache_sha
            == EXPECTED_X_CACHE_SHA256,
            (
                "Canonical X cache SHA256 mismatch. "
                "TEST MATERIALIZATION REFUSED."
            )
        )

        X = np.load(
            X_CACHE,
            mmap_mode="r",
            allow_pickle=False
        )

        require(
            isinstance(X, np.memmap),
            "Canonical X cache did not open as np.memmap."
        )

        y = z["y"]
        drive_id = z["drive_id"]

        feature_names = [
            str(x)
            for x in z[
                "feature_names"
            ]
        ]

        unique_serials = [
            str(x)
            for x in z[
                "unique_serials"
            ]
        ]

        require(
            X.shape
            == (23249497, 14, 23),
            f"Unexpected X shape: {X.shape}"
        )

        require(
            len(y) == len(X),
            "X/y length mismatch."
        )

        require(
            len(drive_id) == len(X),
            "X/drive_id length mismatch."
        )

        median_file, medians = (
            load_medians(
                seed,
                feature_names
            )
        )

        # ----------------------------------------------------------
        # Convert frozen drive split into sequence partition.
        # ----------------------------------------------------------

        partition_code = {
            "train": 0,
            "val": 1,
            "test": 2
        }

        drive_codes = np.empty(
            len(unique_serials),
            dtype=np.int8
        )

        for i, serial in enumerate(
            unique_serials
        ):
            require(
                serial
                in drive_to_partition,
                (
                    "Drive absent from "
                    f"manifest: {serial}"
                )
            )

            partition = (
                drive_to_partition[
                    serial
                ]
            )

            require(
                partition
                in partition_code,
                (
                    "Unexpected partition "
                    f"for {serial}: "
                    f"{partition!r}"
                )
            )

            drive_codes[i] = (
                partition_code[
                    partition
                ]
            )

        require(
            int(drive_id.min()) >= 0,
            "Negative drive_id found."
        )

        require(
            int(drive_id.max())
            < len(unique_serials),
            (
                "drive_id exceeds "
                "unique_serials."
            )
        )

        seq_codes = drive_codes[
            np.asarray(
                drive_id,
                dtype=np.int64
            )
        ]

        idx = np.flatnonzero(
            seq_codes
            == partition_code["test"]
        )

        n = len(idx)

        require(
            n > 0,
            "Test partition is empty."
        )

        labels = np.asarray(
            y[idx],
            dtype=np.uint8
        )

        positives = int(
            labels.sum()
        )

        # ----------------------------------------------------------
        # Dedicated Phase-C output directory.
        # ----------------------------------------------------------

        outdir = (
            E6
            / "phaseC_materialized"
            / f"split_{seed}"
        )

        outdir.mkdir(
            parents=True,
            exist_ok=True
        )

        x_path = (
            outdir
            / "test_X.f32"
        )

        y_path = (
            outdir
            / "test_y.npy"
        )

        idx_path = (
            outdir
            / "test_sequence_indices.npy"
        )

        metadata_path = (
            outdir
            / "phaseC_test_materialization_metadata.json"
        )

        for p in [
            x_path,
            y_path,
            idx_path,
            metadata_path
        ]:
            require(
                not p.exists(),
                (
                    "Refusing to overwrite "
                    f"existing Phase-C artifact: {p}"
                )
            )

        print()
        print(
            f"TEST rows                  : {n:,}"
        )

        print(
            f"TEST positives             : {positives:,}"
        )

        print(
            "Frozen train median        : "
            f"{median_file}"
        )

        print(
            "Beginning deterministic "
            "test materialization..."
        )

        # ----------------------------------------------------------
        # Materialize exactly the frozen 161-feature representation.
        # ----------------------------------------------------------

        mm = np.memmap(
            x_path,
            dtype=np.float32,
            mode="w+",
            shape=(n, WIDTH)
        )

        t0 = time.perf_counter()

        for start in range(
            0,
            n,
            CHUNK
        ):
            stop = min(
                start + CHUNK,
                n
            )

            source_idx = idx[
                start:stop
            ]

            raw = np.asarray(
                X[source_idx],
                dtype=np.float64
            )

            raw = impute(
                raw,
                medians
            )

            mm[start:stop] = (
                engineer_features(
                    raw
                )
            )

            if (
                start == 0
                or stop == n
                or (
                    start // CHUNK
                ) % 100 == 0
            ):
                elapsed = (
                    time.perf_counter()
                    - t0
                )

                rate = (
                    stop / elapsed
                )

                print(
                    f"{stop:>12,}/{n:,} "
                    f"| {rate:,.1f} rows/s"
                )

        mm.flush()

        elapsed = (
            time.perf_counter()
            - t0
        )

        np.save(
            y_path,
            labels,
            allow_pickle=False
        )

        np.save(
            idx_path,
            idx.astype(np.int64),
            allow_pickle=False
        )

        expected_bytes = (
            n * WIDTH * 4
        )

        actual_bytes = (
            x_path.stat().st_size
        )

        require(
            actual_bytes
            == expected_bytes,
            (
                "test: feature-file "
                "size mismatch "
                f"{actual_bytes} "
                f"!= {expected_bytes}"
            )
        )

        # ----------------------------------------------------------
        # Deterministic direct/stored verification.
        # ----------------------------------------------------------

        reread = np.memmap(
            x_path,
            dtype=np.float32,
            mode="r",
            shape=(n, WIDTH)
        )

        check_positions = np.unique(
            np.linspace(
                0,
                n - 1,
                num=min(64, n),
                dtype=np.int64
            )
        )

        check_source_idx = idx[
            check_positions
        ]

        raw_check = np.asarray(
            X[check_source_idx],
            dtype=np.float64
        )

        raw_check = impute(
            raw_check,
            medians
        )

        direct = engineer_features(
            raw_check
        )

        stored = np.asarray(
            reread[
                check_positions
            ]
        )

        require(
            np.array_equal(
                direct,
                stored
            ),
            (
                "test: stored/direct "
                "feature mismatch."
            )
        )

        require(
            np.array_equal(
                labels[
                    check_positions
                ],
                np.asarray(
                    y[
                        check_source_idx
                    ],
                    dtype=np.uint8
                )
            ),
            (
                "test: label "
                "preservation failure."
            )
        )

        require(
            np.isfinite(
                stored
            ).all(),
            (
                "test: non-finite "
                "stored spot-check."
            )
        )

        del reread
        del mm

        # ----------------------------------------------------------
        # Phase-C materialization record.
        # ----------------------------------------------------------

        metadata = {
            "phase":
                "E6_Phase_C_test_materialization",

            "status":
                "TEST_FEATURES_MATERIALIZED_NO_PREDICTIONS",

            "split_seed":
                seed,

            "partition":
                "test",

            "phaseB_freeze_file":
                str(PHASEB_FREEZE),

            "phaseB_freeze_sha256":
                freeze_sha,

            "npz":
                str(NPZ),

            "npz_sha256":
                actual_npz_sha,

            "split_manifest":
                str(split_file),

            "split_manifest_sha256":
                sha(split_file),

            "median_file":
                str(median_file),

            "median_file_sha256":
                sha(median_file),

            "median_source":
                "E5 training partition only",

            "chunk_size":
                CHUNK,

            "feature_width":
                WIDTH,

            "dtype":
                "float32",

            "n_sequences":
                int(n),

            "n_positive":
                positives,

            "prevalence":
                float(
                    positives / n
                ),

            "feature_file":
                str(x_path),

            "feature_file_bytes":
                actual_bytes,

            "feature_file_sha256":
                sha(x_path),

            "label_file":
                str(y_path),

            "label_file_sha256":
                sha(y_path),

            "sequence_index_file":
                str(idx_path),

            "sequence_index_sha256":
                sha(idx_path),

            "materialization_seconds":
                elapsed,

            "rows_per_second":
                float(
                    n / elapsed
                ),

            "spotcheck_rows":
                int(
                    len(check_positions)
                ),

            "stored_equals_direct_spotcheck":
                True,

            "labels_preserved_spotcheck":
                True,

            "model_training_performed":
                False,

            "threshold_selection_performed":
                False,

            "test_predictions_generated":
                False,

            "test_metrics_computed":
                False,

            "scientific_protocol_changed":
                False
        }

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2
            ),
            encoding="utf-8"
        )

        print()
        print("=" * 78)
        print(
            "PHASE-C TEST MATERIALIZATION: PASS"
        )
        print("=" * 78)

        print(
            f"Split seed       : {seed}"
        )

        print(
            f"Rows             : {n:,}"
        )

        print(
            f"Positives        : {positives:,}"
        )

        print(
            f"Prevalence       : {positives/n:.10f}"
        )

        print(
            f"Elapsed          : {elapsed/60:.2f} min"
        )

        print(
            f"Feature size     : {actual_bytes/1024**3:.3f} GiB"
        )

        print(
            f"Feature SHA256   : {sha(x_path)}"
        )

        print(
            f"Label SHA256     : {sha(y_path)}"
        )

        print(
            f"Index SHA256     : {sha(idx_path)}"
        )

        print(
            f"Metadata         : {metadata_path}"
        )

        print(
            f"Metadata SHA256  : {sha(metadata_path)}"
        )

        print()

        print(
            "Phase-B authorization verified : YES"
        )

        print(
            "Frozen train medians used       : YES"
        )

        print(
            "Frozen feature engineering used : YES"
        )

        print(
            "Model training performed        : NO"
        )

        print(
            "Threshold selection performed   : NO"
        )

        print(
            "Test predictions generated      : NO"
        )

        print(
            "Test metrics computed           : NO"
        )


if __name__ == "__main__":
    main()
