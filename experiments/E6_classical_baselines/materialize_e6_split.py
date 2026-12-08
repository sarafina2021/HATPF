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

CHUNK = 16384
WIDTH = 161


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


def engineer_features(X):
    X = np.asarray(X, dtype=np.float64)

    require(
        X.ndim == 3 and X.shape[1:] == (14, 23),
        f"Unexpected chunk shape: {X.shape}"
    )

    require(
        np.isfinite(X).all(),
        "Non-finite input after imputation."
    )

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
        WIDTH
    )

    F = F.astype(np.float32)

    require(
        np.isfinite(F).all(),
        "Non-finite engineered feature."
    )

    return F


def load_medians(seed, feature_names):
    p = MEDIAN_DIR / f"train_medians_seed_{seed}.csv"

    require(p.exists(), f"Missing median file: {p}")

    df = pd.read_csv(p)

    require(
        len(df) == 23,
        f"Seed {seed}: median row count != 23"
    )

    require(
        df["feature"].astype(str).tolist() == feature_names,
        f"Seed {seed}: median feature order mismatch"
    )

    med = df["median"].to_numpy(dtype=np.float64)

    require(
        np.isfinite(med).all(),
        f"Seed {seed}: non-finite median"
    )

    return p, med


def impute(X, medians):
    X = np.asarray(X, dtype=np.float64).copy()

    for j in range(23):
        bad = ~np.isfinite(X[:, :, j])

        if bad.any():
            X[:, :, j][bad] = medians[j]

    require(
        np.isfinite(X).all(),
        "Non-finite values remain after imputation."
    )

    return X


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--seed",
        type=int,
        required=True
    )

    ap.add_argument(
        "--partitions",
        nargs="+",
        choices=["train", "val", "test"],
        required=True
    )

    args = ap.parse_args()

    seed = args.seed

    require(
        seed in range(100, 110),
        "Seed must be 100-109."
    )

    outdir = (
        E6
        / "materialized"
        / f"split_{seed}"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True
    )

    split_file = (
        SPLIT_DIR
        / f"drive_split_seed_{seed}.csv"
    )

    require(
        split_file.exists(),
        f"Missing split manifest: {split_file}"
    )

    split = pd.read_csv(split_file)

    require(
        len(split) == 81173,
        "Unexpected drive manifest length."
    )

    drive_to_partition = dict(
        zip(
            split["serial_number"].astype(str),
            split["partition"].astype(str)
        )
    )

    with np.load(
        NPZ,
        allow_pickle=True,
        mmap_mode="r"
    ) as z:

        X = z["X"]
        y = z["y"]
        drive_id = z["drive_id"]

        feature_names = [
            str(x)
            for x in z["feature_names"]
        ]

        unique_serials = [
            str(x)
            for x in z["unique_serials"]
        ]

        require(
            X.shape == (23249497, 14, 23),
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

        median_file, medians = load_medians(
            seed,
            feature_names
        )

        # --------------------------------------------------------------
        # Convert drive-level split to integer drive-ID partition map.
        # --------------------------------------------------------------

        partition_code = {
            "train": 0,
            "val": 1,
            "test": 2
        }

        drive_codes = np.empty(
            len(unique_serials),
            dtype=np.int8
        )

        for i, serial in enumerate(unique_serials):
            require(
                serial in drive_to_partition,
                f"Drive absent from manifest: {serial}"
            )

            drive_codes[i] = partition_code[
                drive_to_partition[serial]
            ]

        require(
            int(drive_id.min()) >= 0,
            "Negative drive_id found."
        )

        require(
            int(drive_id.max()) < len(unique_serials),
            "drive_id exceeds unique_serials."
        )

        seq_codes = drive_codes[
            np.asarray(drive_id, dtype=np.int64)
        ]

        metadata = {
            "split_seed": seed,
            "npz": str(NPZ),
            "npz_sha256":
                "449cf14167128fd53b6941320360cd9ac2a69f1dc7e23e17c2ea46e4a7e18454",
            "split_manifest": str(split_file),
            "split_manifest_sha256": sha(split_file),
            "median_file": str(median_file),
            "median_file_sha256": sha(median_file),
            "chunk_size": CHUNK,
            "feature_width": WIDTH,
            "dtype": "float32",
            "partitions": {},
            "test_features_materialized": False,
            "model_training_performed": False,
            "validation_metrics_computed": False,
            "test_predictions_generated": False,
            "test_metrics_computed": False
        }

        for partition in args.partitions:

            require(
                partition != "test",
                (
                    "Gate 1F production audit intentionally prohibits "
                    "test materialization. Test remains sealed."
                )
            )

            code = partition_code[partition]

            idx = np.flatnonzero(
                seq_codes == code
            )

            n = len(idx)

            labels = np.asarray(
                y[idx],
                dtype=np.uint8
            )

            positives = int(labels.sum())

            print()
            print("=" * 78)
            print(
                f"SPLIT {seed} | {partition.upper()} | "
                f"rows={n:,} | positives={positives:,}"
            )
            print("=" * 78)

            x_path = outdir / f"{partition}_X.f32"
            y_path = outdir / f"{partition}_y.npy"
            idx_path = outdir / f"{partition}_sequence_indices.npy"

            for p in [x_path, y_path, idx_path]:
                require(
                    not p.exists(),
                    f"Refusing to overwrite existing artifact: {p}"
                )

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

                source_idx = idx[start:stop]

                raw = np.asarray(
                    X[source_idx],
                    dtype=np.float64
                )

                raw = impute(
                    raw,
                    medians
                )

                mm[start:stop] = engineer_features(
                    raw
                )

                if (
                    start == 0
                    or stop == n
                    or (start // CHUNK) % 100 == 0
                ):
                    elapsed = time.perf_counter() - t0
                    rate = stop / elapsed

                    print(
                        f"{stop:>12,}/{n:,} "
                        f"| {rate:,.1f} rows/s"
                    )

            mm.flush()

            elapsed = time.perf_counter() - t0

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
                actual_bytes == expected_bytes,
                (
                    f"{partition}: feature-file size mismatch "
                    f"{actual_bytes} != {expected_bytes}"
                )
            )

            # ----------------------------------------------------------
            # Deterministic spot verification against direct calculation.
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
                reread[check_positions]
            )

            require(
                np.array_equal(
                    direct,
                    stored
                ),
                f"{partition}: stored/direct feature mismatch."
            )

            require(
                np.array_equal(
                    labels[check_positions],
                    np.asarray(
                        y[check_source_idx],
                        dtype=np.uint8
                    )
                ),
                f"{partition}: label preservation failure."
            )

            require(
                np.isfinite(stored).all(),
                f"{partition}: non-finite stored spot-check."
            )

            metadata["partitions"][partition] = {
                "n_sequences": int(n),
                "n_positive": positives,
                "prevalence": float(
                    positives / n
                ),
                "feature_file": str(x_path),
                "feature_file_bytes": actual_bytes,
                "feature_file_sha256": sha(x_path),
                "label_file": str(y_path),
                "label_file_sha256": sha(y_path),
                "sequence_index_file": str(idx_path),
                "sequence_index_sha256": sha(idx_path),
                "materialization_seconds": elapsed,
                "rows_per_second": float(
                    n / elapsed
                ),
                "spotcheck_rows": int(
                    len(check_positions)
                ),
                "stored_equals_direct_spotcheck": True,
                "labels_preserved_spotcheck": True
            }

            print(
                f"{partition}: MATERIALIZATION PASS"
            )
            print(
                f"elapsed={elapsed/60:.2f} min"
            )
            print(
                f"size={actual_bytes/1024**3:.3f} GiB"
            )

            del reread
            del mm

        # --------------------------------------------------------------
        # Partition-disjointness audit.
        # --------------------------------------------------------------

        if (
            "train" in args.partitions
            and "val" in args.partitions
        ):
            train_idx = np.load(
                outdir / "train_sequence_indices.npy",
                mmap_mode="r"
            )

            val_idx = np.load(
                outdir / "val_sequence_indices.npy",
                mmap_mode="r"
            )

            require(
                len(np.intersect1d(
                    train_idx,
                    val_idx,
                    assume_unique=True
                )) == 0,
                "Train/validation sequence overlap detected."
            )

            metadata[
                "train_validation_sequence_overlap"
            ] = 0

        metadata_path = (
            outdir
            / "materialization_metadata.json"
        )

        require(
            not metadata_path.exists(),
            f"Refusing overwrite: {metadata_path}"
        )

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2
            ),
            encoding="utf-8"
        )

        print()
        print("Metadata:", metadata_path)
        print("SHA256:", sha(metadata_path))

        print()
        print("Test features materialized: NO")
        print("RF training performed: NO")
        print("XGBoost training performed: NO")
        print("Validation metrics computed: NO")
        print("Test predictions generated: NO")
        print("Test metrics computed: NO")

        print()
        print("PRODUCTION MATERIALIZATION: PASS")


if __name__ == "__main__":
    main()
