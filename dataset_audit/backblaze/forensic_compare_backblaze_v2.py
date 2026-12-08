#!/usr/bin/env python3
"""
forensic_compare_backblaze.py

Forensic comparison of the Kaggle Backblaze mirror against the official
Backblaze daily Drive Stats files for 2016-01-01 through 2016-04-29.

Purpose
-------
This script answers:
1. Which dates from the official data appear in the Kaggle mirror?
2. Are Kaggle rows exact copies of official rows on matching dates/drives?
3. Does Kaggle duplicate any official drive-day rows?
4. Which drives are present/absent in each source?
5. Which failures are present/absent in each source?
6. Are the missing Kaggle failures explained by missing calendar days?
7. Do core fields match on overlapping date+serial_number rows?
8. Optionally, do the SMART raw values used by the hardware model match?
9. Can the Kaggle file be explained as a deterministic subset/duplication
   of the official data?

The script is designed to avoid loading the full 7.3M-row official dataset
into memory. It reads official daily files one at a time.

Run:
    python forensic_compare_backblaze.py | tee results/forensic_compare.txt

Optional SMART-value audit:
    python forensic_compare_backblaze.py --compare-smart \
        | tee results/forensic_compare_with_smart.txt
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

KAGGLE_FILE = Path(
    "/home/ndennis/.cache/kagglehub/datasets/"
    "backblaze/hard-drive-test-data/versions/1/harddrive.csv"
)

OFFICIAL_ROOT = Path(
    "/home/ndennis/FLCODES/anchor-1/"
    "dataset_audit/backblaze/official"
)

RESULTS_DIR = Path(
    "/home/ndennis/FLCODES/anchor-1/"
    "dataset_audit/backblaze/results"
)

START_DATE = pd.Timestamp("2016-01-01")
END_DATE = pd.Timestamp("2016-04-29")

CORE_COLS = [
    "date",
    "serial_number",
    "model",
    "capacity_bytes",
    "failure",
]

# The SMART raw features used in the Backblaze model experiments.
MODEL_SMART_RAW = [
    "smart_1_raw",
    "smart_9_raw",
    "smart_10_raw",
    "smart_199_raw",
    "smart_3_raw",
    "smart_4_raw",
    "smart_5_raw",
    "smart_12_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_7_raw",
    "smart_242_raw",
    "smart_241_raw",
    "smart_240_raw",
    "smart_188_raw",
    "smart_194_raw",
    "smart_192_raw",
    "smart_193_raw",
    "smart_191_raw",
    "smart_190_raw",
    "smart_187_raw",
    "smart_184_raw",
    "smart_189_raw",
]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# HELPERS
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Forensic Kaggle-vs-official Backblaze comparison."
    )
    p.add_argument(
        "--compare-smart",
        action="store_true",
        help=(
            "Also compare the 23 SMART raw features used by the model. "
            "This performs an additional chunked pass over the Kaggle file."
        ),
    )
    p.add_argument(
        "--chunksize",
        type=int,
        default=150_000,
        help="Chunk size for optional SMART comparison.",
    )
    return p.parse_args()


def clean_serial(series):
    return series.astype(str).str.strip()


def clean_model(series):
    return series.astype(str).str.strip()


def genuine_official_csvs():
    candidates = sorted(OFFICIAL_ROOT.rglob("*.csv"))

    genuine = [
        f for f in candidates
        if "__MACOSX" not in f.parts
        and not f.name.startswith("._")
    ]

    return candidates, genuine


def date_from_filename(path):
    try:
        return pd.Timestamp(path.stem)
    except Exception:
        return pd.NaT


def build_official_date_map(files):
    date_map = {}
    duplicates = defaultdict(list)

    for f in files:
        d = date_from_filename(f)
        if pd.isna(d):
            continue

        if d in date_map:
            duplicates[d].append(f)
        else:
            date_map[d] = f

    if duplicates:
        print("\nWARNING: multiple official files found for some dates:")
        for d, fs in sorted(duplicates.items()):
            print(" ", d.date(), "->", [str(x) for x in fs])

    return date_map


def read_core(path):
    df = pd.read_csv(
        path,
        usecols=CORE_COLS,
        low_memory=False,
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce",
    )

    df = df.dropna(subset=["date"]).copy()

    df["serial_number"] = clean_serial(
        df["serial_number"]
    )

    df["model"] = clean_model(
        df["model"]
    )

    df["failure"] = pd.to_numeric(
        df["failure"],
        errors="coerce",
    ).fillna(0).astype(int)

    df["capacity_bytes"] = pd.to_numeric(
        df["capacity_bytes"],
        errors="coerce",
    )

    return df


def contiguous_date_ranges(dates):
    dates = sorted(pd.Timestamp(d) for d in dates)

    if not dates:
        return []

    ranges = []
    start = dates[0]
    prev = dates[0]

    for d in dates[1:]:
        if (d - prev).days == 1:
            prev = d
            continue

        ranges.append((start, prev))
        start = d
        prev = d

    ranges.append((start, prev))
    return ranges


def equal_with_nan(a, b):
    """
    Exact equality for numeric arrays, with NaN treated as equal.
    """
    return (
        (a == b)
        | (pd.isna(a) & pd.isna(b))
    )


# =============================================================================
# MAIN FORENSIC AUDIT
# =============================================================================

def main():
    args = parse_args()

    print("=" * 92)
    print("BACKBLAZE FORENSIC COMPARISON V2 — KAGGLE MIRROR VS OFFICIAL DATA")
    print("=" * 92)

    print("\nKaggle file :")
    print(KAGGLE_FILE)

    print("\nOfficial root:")
    print(OFFICIAL_ROOT)

    print(
        "\nComparison period:",
        START_DATE.date(),
        "through",
        END_DATE.date(),
    )

    # -------------------------------------------------------------------------
    # 1. OFFICIAL FILE DISCOVERY
    # -------------------------------------------------------------------------

    candidates, official_files = genuine_official_csvs()
    date_map = build_official_date_map(official_files)

    print("\n" + "=" * 92)
    print("1. OFFICIAL FILE DISCOVERY")
    print("=" * 92)

    print("CSV-like files discovered :", f"{len(candidates):,}")
    print(
        "macOS metadata excluded   :",
        f"{len(candidates) - len(official_files):,}",
    )
    print("Genuine CSV files retained:", f"{len(official_files):,}")

    expected_dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D",
    )

    missing_official_files = [
        d for d in expected_dates
        if d not in date_map
    ]

    print(
        "Official daily files available in target period:",
        sum(d in date_map for d in expected_dates),
    )

    print(
        "Official dates missing a daily file:",
        len(missing_official_files),
    )

    if missing_official_files:
        for d in missing_official_files:
            print(" -", d.date())

    if missing_official_files:
        raise RuntimeError(
            "Official source is incomplete for the requested period."
        )

    # -------------------------------------------------------------------------
    # 2. LOAD KAGGLE CORE DATA
    # -------------------------------------------------------------------------

    print("\n" + "=" * 92)
    print("2. LOAD KAGGLE CORE DATA")
    print("=" * 92)

    kaggle = read_core(KAGGLE_FILE)

    kaggle = kaggle[
        (kaggle["date"] >= START_DATE)
        & (kaggle["date"] <= END_DATE)
    ].copy()

    print("Kaggle HDD-day rows :", f"{len(kaggle):,}")
    print(
        "Kaggle unique drives:",
        f"{kaggle['serial_number'].nunique():,}",
    )
    print(
        "Kaggle represented dates:",
        f"{kaggle['date'].nunique():,}",
    )

    kaggle_dates = sorted(kaggle["date"].unique())
    kaggle_ranges = contiguous_date_ranges(kaggle_dates)

    print("\nContiguous Kaggle date ranges:")
    for a, b in kaggle_ranges:
        n = (b - a).days + 1
        print(f" - {a.date()} through {b.date()} ({n} days)")

    missing_kaggle_dates = expected_dates.difference(
        pd.DatetimeIndex(kaggle_dates)
    )

    print("\nOfficial target days :", len(expected_dates))
    print("Kaggle target days   :", len(kaggle_dates))
    print("Kaggle missing days  :", len(missing_kaggle_dates))

    # Save date presence table
    date_presence = pd.DataFrame({
        "date": expected_dates,
    })
    date_presence["present_in_kaggle"] = (
        date_presence["date"].isin(kaggle_dates)
    )
    date_presence["present_in_official"] = True
    date_presence.to_csv(
        RESULTS_DIR / "forensic_date_presence.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # 3. KAGGLE DUPLICATION AUDIT
    # -------------------------------------------------------------------------

    print("\n" + "=" * 92)
    print("3. KAGGLE DUPLICATION AUDIT")
    print("=" * 92)

    kaggle_pair_counts = (
        kaggle.groupby(
            ["date", "serial_number"],
            sort=False,
        )
        .size()
        .rename("copies")
        .reset_index()
    )

    duplicate_pairs = kaggle_pair_counts[
        kaggle_pair_counts["copies"] > 1
    ].copy()

    duplicate_extra_rows = int(
        (duplicate_pairs["copies"] - 1).sum()
    )

    print(
        "Duplicate date+serial pairs:",
        f"{len(duplicate_pairs):,}",
    )
    print(
        "Extra rows caused by duplicates:",
        f"{duplicate_extra_rows:,}",
    )

    if not duplicate_pairs.empty:
        duplicate_date_summary = (
            duplicate_pairs
            .groupby("date")
            .agg(
                duplicate_pairs=("serial_number", "size"),
                extra_rows=(
                    "copies",
                    lambda x: int((x - 1).sum()),
                ),
                max_copies=("copies", "max"),
            )
            .reset_index()
        )

        print("\nDuplicate dates:")
        print(
            duplicate_date_summary.to_string(index=False)
        )

        duplicate_date_summary.to_csv(
            RESULTS_DIR
            / "forensic_kaggle_duplicate_dates.csv",
            index=False,
        )

        duplicate_pairs.to_csv(
            RESULTS_DIR
            / "forensic_kaggle_duplicate_pairs.csv",
            index=False,
        )

    # Deduplicate for source-record comparison
    kaggle_unique = (
        kaggle.sort_values(
            ["date", "serial_number"]
        )
        .drop_duplicates(
            subset=["date", "serial_number"],
            keep="first",
        )
        .copy()
    )

    print(
        "\nKaggle unique date+serial records:",
        f"{len(kaggle_unique):,}",
    )

    # -------------------------------------------------------------------------
    # 4. BUILD OFFICIAL POPULATION/FALIURE SETS ACROSS ALL 120 DAYS
    # -------------------------------------------------------------------------

    print("\n" + "=" * 92)
    print("4. OFFICIAL POPULATION AND FAILURE SETS")
    print("=" * 92)

    official_all_drives = set()
    official_failed_drives = set()
    official_failure_date = {}

    official_total_rows = 0

    for idx, d in enumerate(expected_dates, start=1):
        odf = read_core(date_map[d])

        odf = odf[odf["date"] == d]

        official_total_rows += len(odf)

        official_all_drives.update(
            odf["serial_number"].unique()
        )

        frows = odf[odf["failure"] == 1]

        for serial in frows["serial_number"].unique():
            official_failed_drives.add(serial)
            official_failure_date[serial] = d

        if idx % 30 == 0 or idx == len(expected_dates):
            print(
                f"Processed official population "
                f"{idx}/{len(expected_dates)} days..."
            )

    kaggle_all_drives = set(
        kaggle["serial_number"].unique()
    )

    kaggle_failed_rows = kaggle[
        kaggle["failure"] == 1
    ]

    kaggle_failed_drives = set(
        kaggle_failed_rows["serial_number"].unique()
    )

    kaggle_failure_dates = (
        kaggle_failed_rows
        .groupby("serial_number")["date"]
        .apply(lambda x: sorted(set(x)))
        .to_dict()
    )

    drives_only_official = (
        official_all_drives - kaggle_all_drives
    )

    drives_only_kaggle = (
        kaggle_all_drives - official_all_drives
    )

    common_drives = (
        official_all_drives & kaggle_all_drives
    )

    print("\nOfficial HDD-day rows :", f"{official_total_rows:,}")
    print(
        "Official unique drives:",
        f"{len(official_all_drives):,}",
    )
    print(
        "Kaggle unique drives  :",
        f"{len(kaggle_all_drives):,}",
    )
    print(
        "Common drives         :",
        f"{len(common_drives):,}",
    )
    print(
        "Only official         :",
        f"{len(drives_only_official):,}",
    )
    print(
        "Only Kaggle           :",
        f"{len(drives_only_kaggle):,}",
    )

    pd.DataFrame({
        "serial_number": sorted(drives_only_official)
    }).to_csv(
        RESULTS_DIR / "forensic_drives_only_official.csv",
        index=False,
    )

    pd.DataFrame({
        "serial_number": sorted(drives_only_kaggle)
    }).to_csv(
        RESULTS_DIR / "forensic_drives_only_kaggle.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # 5. FAILURE OVERLAP
    # -------------------------------------------------------------------------

    print("\n" + "=" * 92)
    print("5. FAILURE OVERLAP")
    print("=" * 92)

    common_failed = (
        official_failed_drives & kaggle_failed_drives
    )

    failed_only_official = (
        official_failed_drives - kaggle_failed_drives
    )

    failed_only_kaggle = (
        kaggle_failed_drives - official_failed_drives
    )

    print(
        "Official failed drives:",
        f"{len(official_failed_drives):,}",
    )
    print(
        "Kaggle failed drives  :",
        f"{len(kaggle_failed_drives):,}",
    )
    print(
        "Common failed drives  :",
        f"{len(common_failed):,}",
    )
    print(
        "Official failures absent from Kaggle:",
        f"{len(failed_only_official):,}",
    )
    print(
        "Kaggle failures not official:",
        f"{len(failed_only_kaggle):,}",
    )

    missing_date_set = set(
        pd.Timestamp(x)
        for x in missing_kaggle_dates
    )

    official_missing_failure_rows = []

    absent_explained_by_missing_date = 0
    absent_on_kaggle_present_date = 0

    for serial in sorted(failed_only_official):
        fdate = official_failure_date.get(serial)

        explained = fdate in missing_date_set

        if explained:
            absent_explained_by_missing_date += 1
        else:
            absent_on_kaggle_present_date += 1

        official_missing_failure_rows.append({
            "serial_number": serial,
            "official_failure_date": fdate,
            "failure_date_missing_from_kaggle": explained,
        })

    print(
        "\nAbsent official failures whose failure date "
        "is one of Kaggle's missing dates:",
        absent_explained_by_missing_date,
    )

    print(
        "Absent official failures whose failure date "
        "IS represented in Kaggle:",
        absent_on_kaggle_present_date,
    )

    missing_failure_df = pd.DataFrame(
        official_missing_failure_rows
    )

    missing_failure_df.to_csv(
        RESULTS_DIR
        / "forensic_official_failures_absent_from_kaggle.csv",
        index=False,
    )

    # Check failure-date consistency for common failed drives
    inconsistent_failure_dates = []

    for serial in sorted(common_failed):
        od = official_failure_date.get(serial)
        kd = kaggle_failure_dates.get(serial, [])

        if od not in kd:
            inconsistent_failure_dates.append({
                "serial_number": serial,
                "official_failure_date": od,
                "kaggle_failure_dates": ";".join(
                    str(pd.Timestamp(x).date())
                    for x in kd
                ),
            })

    print(
        "Common failed drives with inconsistent failure date:",
        len(inconsistent_failure_dates),
    )

    pd.DataFrame(
        inconsistent_failure_dates
    ).to_csv(
        RESULTS_DIR
        / "forensic_failure_date_inconsistencies.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # 6. DATE-BY-DATE RECORD-SET COMPARISON
    # -------------------------------------------------------------------------

    print("\n" + "=" * 92)
    print("6. DATE-BY-DATE RECORD-SET COMPARISON")
    print("=" * 92)

    per_date_rows = []

    field_mismatch_totals = {
        "model": 0,
        "capacity_bytes": 0,
        "failure": 0,
    }
    core_mismatch_examples = {
        "model": [],
        "capacity_bytes": [],
        "failure": [],
    }

    total_core_mismatch_rows = 0
    total_missing_official_keys = 0
    total_extra_kaggle_keys = 0

    for d in kaggle_dates:
        d = pd.Timestamp(d)

        kday = kaggle_unique[
            kaggle_unique["date"] == d
        ][CORE_COLS].copy()

        oday = read_core(date_map[d])

        oday = oday[
            oday["date"] == d
        ][CORE_COLS].copy()

        k_serials = set(kday["serial_number"])
        o_serials = set(oday["serial_number"])

        missing_in_kaggle = o_serials - k_serials
        extra_in_kaggle = k_serials - o_serials

        total_missing_official_keys += len(
            missing_in_kaggle
        )
        total_extra_kaggle_keys += len(
            extra_in_kaggle
        )

        merged = kday.merge(
            oday,
            on=["date", "serial_number"],
            how="inner",
            suffixes=("_kaggle", "_official"),
        )

        model_match = (
            merged["model_kaggle"].fillna("__NA__").astype(str)
            == merged["model_official"].fillna("__NA__").astype(str)
        )

        cap_match = equal_with_nan(
            merged["capacity_bytes_kaggle"],
            merged["capacity_bytes_official"],
        )

        fail_match = (
            merged["failure_kaggle"]
            == merged["failure_official"]
        )

        model_mismatch_rows = int((~model_match).sum())
        capacity_mismatch_rows = int((~cap_match).sum())
        failure_mismatch_rows = int((~fail_match).sum())

        row_core_match = model_match & cap_match & fail_match
        core_mismatch_rows = int((~row_core_match).sum())

        total_core_mismatch_rows += core_mismatch_rows

        field_mismatch_totals["model"] += model_mismatch_rows
        field_mismatch_totals["capacity_bytes"] += capacity_mismatch_rows
        field_mismatch_totals["failure"] += failure_mismatch_rows

        # Save concrete examples for diagnosis.
        for field, mask in [
            ("model", ~model_match),
            ("capacity_bytes", ~cap_match),
            ("failure", ~fail_match),
        ]:
            if mask.any() and len(core_mismatch_examples[field]) < 20:
                bad = merged.loc[mask].head(
                    20 - len(core_mismatch_examples[field])
                )
                for _, r in bad.iterrows():
                    core_mismatch_examples[field].append({
                        "date": r["date"],
                        "serial_number": r["serial_number"],
                        f"{field}_kaggle": r[f"{field}_kaggle"],
                        f"{field}_official": r[f"{field}_official"],
                    })

        raw_kaggle_rows_on_date = int(
            (kaggle["date"] == d).sum()
        )

        duplicate_extra = (
            raw_kaggle_rows_on_date - len(kday)
        )

        per_date_rows.append({
            "date": d,
            "kaggle_raw_rows": raw_kaggle_rows_on_date,
            "kaggle_unique_date_serial": len(kday),
            "official_rows": len(oday),
            "official_unique_drives": len(o_serials),
            "kaggle_unique_drives": len(k_serials),
            "duplicate_extra_rows": duplicate_extra,
            "official_serials_missing_in_kaggle": len(
                missing_in_kaggle
            ),
            "kaggle_serials_not_in_official": len(
                extra_in_kaggle
            ),
            "matched_serials": len(merged),
            "model_mismatch_rows": model_mismatch_rows,
            "capacity_mismatch_rows": capacity_mismatch_rows,
            "failure_mismatch_rows": failure_mismatch_rows,
            "core_mismatch_rows": core_mismatch_rows,
            "dedup_key_sets_identical": (
                len(missing_in_kaggle) == 0
                and len(extra_in_kaggle) == 0
            ),
            "matched_core_fields_identical": (
                core_mismatch_rows == 0
            ),
        })

    per_date = pd.DataFrame(per_date_rows)

    print(per_date.to_string(index=False))

    per_date.to_csv(
        RESULTS_DIR
        / "forensic_per_date_comparison.csv",
        index=False,
    )

    exact_key_dates = int(
        per_date["dedup_key_sets_identical"].sum()
    )

    exact_core_dates = int(
        (
            per_date["dedup_key_sets_identical"]
            & per_date["matched_core_fields_identical"]
        ).sum()
    )

    print(
        "\nKaggle dates with identical deduplicated serial sets:",
        f"{exact_key_dates}/{len(per_date)}",
    )

    print(
        "Kaggle dates with identical keys + core fields:",
        f"{exact_core_dates}/{len(per_date)}",
    )

    print(
        "Total official serials missing on represented Kaggle dates:",
        f"{total_missing_official_keys:,}",
    )

    print(
        "Total Kaggle serials absent from official same-date files:",
        f"{total_extra_kaggle_keys:,}",
    )

    print(
        "Total core-field mismatch rows among matched keys:",
        f"{total_core_mismatch_rows:,}",
    )

    print("\nFIELD-BY-FIELD CORE MISMATCH TOTALS")
    print("-" * 92)
    for field in ["model", "capacity_bytes", "failure"]:
        print(f"{field:15s}: {field_mismatch_totals[field]:,}")
        ex = pd.DataFrame(core_mismatch_examples[field])
        ex.to_csv(
            RESULTS_DIR / f"forensic_{field}_mismatch_examples.csv",
            index=False,
        )
        if not ex.empty:
            print(f"\nExample {field} mismatches:")
            print(ex.to_string(index=False))

    # -------------------------------------------------------------------------
    # 7. DETERMINE SIMPLE RECONSTRUCTION HYPOTHESIS
    # -------------------------------------------------------------------------

    print("\n" + "=" * 92)
    print("7. RECONSTRUCTION HYPOTHESIS")
    print("=" * 92)

    all_key_sets_identical = bool(
        per_date["dedup_key_sets_identical"].all()
    )

    all_core_identical = bool(
        per_date["matched_core_fields_identical"].all()
    )

    duplicate_only_explanation = (
        all_key_sets_identical
        and all_core_identical
    )

    print("\nCore mismatch breakdown:")
    print(" model mismatches       :", f"{field_mismatch_totals['model']:,}")
    print(" capacity mismatches    :", f"{field_mismatch_totals['capacity_bytes']:,}")
    print(" failure mismatches     :", f"{field_mismatch_totals['failure']:,}")

    if duplicate_only_explanation:
        print(
            "SUPPORTED at the core-field level:"
        )
        print(
            "After deduplicating date+serial_number, every represented "
            "Kaggle date contains the same drive keys and core fields "
            "as the official daily file."
        )

        print(
            "\nTherefore the Kaggle mirror can be explained, at minimum, "
            "as a deterministic selection of official calendar dates "
            "plus any detected duplicate rows."
        )
    else:
        print(
            "NOT fully supported:"
        )
        print(
            "The Kaggle mirror differs from the official source even "
            "after accounting for missing dates and duplicates."
        )

    # -------------------------------------------------------------------------
    # 8. OPTIONAL SMART RAW VALUE COMPARISON
    # -------------------------------------------------------------------------

    smart_summary = None

    if True:
        print("\n" + "=" * 92)
        print("8. SMART-VALUE COMPARISON")
        print("=" * 92)

        kaggle_header = pd.read_csv(
            KAGGLE_FILE,
            nrows=0,
        ).columns.tolist()

        requested_smart = [
            c for c in MODEL_SMART_RAW
            if c in kaggle_header
        ]

        print(
            "SMART features requested:",
            len(MODEL_SMART_RAW),
        )
        print(
            "SMART features present in Kaggle:",
            len(requested_smart),
        )

        usecols = (
            ["date", "serial_number"]
            + requested_smart
        )

        feature_compared = defaultdict(int)
        feature_mismatch = defaultdict(int)
        total_matched_rows_smart = 0
        rows_with_any_smart_mismatch = 0

        # Cache official daily SMART data for represented Kaggle dates.
        official_smart_cache = {}

        for chunk_idx, chunk in enumerate(
            pd.read_csv(
                KAGGLE_FILE,
                usecols=lambda c: c in usecols,
                chunksize=args.chunksize,
                low_memory=False,
            ),
            start=1,
        ):
            chunk["date"] = pd.to_datetime(
                chunk["date"],
                errors="coerce",
            )

            chunk = chunk[
                (chunk["date"] >= START_DATE)
                & (chunk["date"] <= END_DATE)
            ].copy()

            if chunk.empty:
                continue

            chunk["serial_number"] = clean_serial(
                chunk["serial_number"]
            )

            for d, kg in chunk.groupby("date"):
                d = pd.Timestamp(d)

                if d not in set(kaggle_dates):
                    continue

                if d not in official_smart_cache:
                    official_header = pd.read_csv(
                        date_map[d],
                        nrows=0,
                    ).columns.tolist()

                    common_smart = [
                        c for c in requested_smart
                        if c in official_header
                    ]

                    ocols = (
                        ["date", "serial_number"]
                        + common_smart
                    )

                    odf = pd.read_csv(
                        date_map[d],
                        usecols=ocols,
                        low_memory=False,
                    )

                    odf["date"] = pd.to_datetime(
                        odf["date"],
                        errors="coerce",
                    )

                    odf["serial_number"] = clean_serial(
                        odf["serial_number"]
                    )

                    official_smart_cache[d] = (
                        odf,
                        common_smart,
                    )

                odf, common_smart = (
                    official_smart_cache[d]
                )

                if not common_smart:
                    continue

                kcols = (
                    ["date", "serial_number"]
                    + common_smart
                )

                kg2 = kg[kcols].copy()

                # Duplicate Kaggle rows are deliberately dropped here:
                # the goal is value equality of the underlying record.
                kg2 = kg2.drop_duplicates(
                    subset=["date", "serial_number"],
                    keep="first",
                )

                merged = kg2.merge(
                    odf[kcols],
                    on=["date", "serial_number"],
                    how="inner",
                    suffixes=("_kaggle", "_official"),
                )

                if merged.empty:
                    continue

                row_any_mismatch = np.zeros(
                    len(merged),
                    dtype=bool,
                )

                for col in common_smart:
                    ka = pd.to_numeric(
                        merged[f"{col}_kaggle"],
                        errors="coerce",
                    ).to_numpy()

                    oa = pd.to_numeric(
                        merged[f"{col}_official"],
                        errors="coerce",
                    ).to_numpy()

                    eq = (
                        (ka == oa)
                        | (np.isnan(ka) & np.isnan(oa))
                    )

                    feature_compared[col] += len(eq)

                    mismatches = int((~eq).sum())

                    feature_mismatch[col] += mismatches

                    row_any_mismatch |= ~eq

                total_matched_rows_smart += len(
                    merged
                )

                rows_with_any_smart_mismatch += int(
                    row_any_mismatch.sum()
                )

            if chunk_idx % 5 == 0:
                print(
                    f"Processed Kaggle SMART chunk "
                    f"{chunk_idx}..."
                )

        smart_rows = []

        for col in requested_smart:
            compared = feature_compared[col]
            mismatch = feature_mismatch[col]

            smart_rows.append({
                "feature": col,
                "cells_compared": compared,
                "mismatched_cells": mismatch,
                "mismatch_rate": (
                    mismatch / compared
                    if compared
                    else np.nan
                ),
            })

        smart_summary = pd.DataFrame(
            smart_rows
        )

        print("\nSMART feature comparison:")
        print(
            smart_summary.to_string(index=False)
        )

        print(
            "\nMatched record comparisons:",
            f"{total_matched_rows_smart:,}",
        )

        print(
            "Rows with any SMART mismatch:",
            f"{rows_with_any_smart_mismatch:,}",
        )

        smart_summary.to_csv(
            RESULTS_DIR
            / "forensic_smart_feature_comparison.csv",
            index=False,
        )

    # -------------------------------------------------------------------------
    # 9. FINAL SUMMARY
    # -------------------------------------------------------------------------

    print("\n" + "=" * 92)
    print("9. FINAL FORENSIC SUMMARY")
    print("=" * 92)

    summary = [
        ("period_start", str(START_DATE.date())),
        ("period_end", str(END_DATE.date())),
        ("official_calendar_days", len(expected_dates)),
        ("kaggle_calendar_days", len(kaggle_dates)),
        ("kaggle_missing_days", len(missing_kaggle_dates)),
        ("official_hdd_day_rows", official_total_rows),
        ("kaggle_raw_rows", len(kaggle)),
        ("kaggle_unique_date_serial_rows", len(kaggle_unique)),
        ("kaggle_duplicate_extra_rows", duplicate_extra_rows),
        ("official_unique_drives", len(official_all_drives)),
        ("kaggle_unique_drives", len(kaggle_all_drives)),
        ("common_drives", len(common_drives)),
        ("drives_only_official", len(drives_only_official)),
        ("drives_only_kaggle", len(drives_only_kaggle)),
        ("official_failed_drives", len(official_failed_drives)),
        ("kaggle_failed_drives", len(kaggle_failed_drives)),
        ("common_failed_drives", len(common_failed)),
        ("official_failures_absent_from_kaggle", len(failed_only_official)),
        ("kaggle_failures_not_official", len(failed_only_kaggle)),
        (
            "absent_failures_explained_by_missing_kaggle_date",
            absent_explained_by_missing_date,
        ),
        (
            "absent_failures_on_kaggle_present_date",
            absent_on_kaggle_present_date,
        ),
        (
            "common_failures_with_inconsistent_failure_date",
            len(inconsistent_failure_dates),
        ),
        (
            "represented_dates_with_identical_dedup_keys",
            exact_key_dates,
        ),
        (
            "represented_dates_with_identical_keys_and_core_fields",
            exact_core_dates,
        ),
        (
            "model_mismatch_rows",
            field_mismatch_totals["model"],
        ),
        (
            "capacity_mismatch_rows",
            field_mismatch_totals["capacity_bytes"],
        ),
        (
            "failure_mismatch_rows",
            field_mismatch_totals["failure"],
        ),
        (
            "total_core_mismatch_rows",
            total_core_mismatch_rows,
        ),
        (
            "core_level_deterministic_subset_hypothesis_supported",
            duplicate_only_explanation,
        ),
    ]

    if smart_summary is not None:
        summary.append(
            (
                "smart_features_with_any_mismatch",
                int(
                    (
                        smart_summary[
                            "mismatched_cells"
                        ] > 0
                    ).sum()
                ),
            )
        )

        summary.append(
            (
                "smart_total_mismatched_cells",
                int(
                    smart_summary[
                        "mismatched_cells"
                    ].sum()
                ),
            )
        )

    summary_df = pd.DataFrame(
        summary,
        columns=["metric", "value"],
    )

    print(summary_df.to_string(index=False))

    summary_df.to_csv(
        RESULTS_DIR
        / "forensic_summary.csv",
        index=False,
    )

    print("\nSaved forensic outputs to:")
    print(RESULTS_DIR)

    print("\nKEY INTERPRETATION RULE")
    print(
        "Do not label the Kaggle mirror 'randomly subsampled' unless the "
        "record-level evidence supports that mechanism. The purpose of "
        "this audit is to identify the actual transformation."
    )

    print("\nFORENSIC COMPARISON V2 COMPLETE")


if __name__ == "__main__":
    main()
