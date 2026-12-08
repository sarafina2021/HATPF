from pathlib import Path
from datetime import datetime
import shutil
import time

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent
EXTRACTED = ROOT / "extracted"

OUTPUT_DIR = ROOT / "rebuild_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TMP_DIR = OUTPUT_DIR / "_step7_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_OUTPUT = (
    OUTPUT_DIR / "audit_official_2016.csv"
)

FEATURE_AVAILABILITY_OUTPUT = (
    OUTPUT_DIR / "feature_availability_official_2016.csv"
)

SEQUENCE_OUTPUT = (
    OUTPUT_DIR / "sequences_official_2016.npz"
)


# ============================================================
# ORIGINAL 23 SMART FEATURES
# ============================================================

FEATURE_COLS = [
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

META_COLS = [
    "date",
    "serial_number",
    "model",
    "capacity_bytes",
    "failure",
]

USECOLS = META_COLS + FEATURE_COLS

# E1 retention decision:
# retain the same feature space used by both old architectures.
RETAINED_FEATURES = FEATURE_COLS.copy()


# ============================================================
# STEP 7 SETTINGS
# ============================================================

WINDOW_DAYS = 14
HORIZON_DAYS = 7
STRIDE = 1


# ============================================================
# JAN-APR D3 REFERENCE VALUES
# ============================================================

JAN_APR_EXPECTED = {
    "calendar_days_present": 120,
    "rows_raw": 7_318_605,
    "unique_drives": 66_073,
    "failed_drives": 463,
    "drive_level_failure_rate": 0.7007,
}


# ============================================================
# STEP 2 — DISCOVER OFFICIAL DAILY FILES
# ============================================================

def discover_daily_files():

    print(
        "\n===== QUARTERLY FILE DISCOVERY ====="
    )

    files = []

    expected_quarter_counts = {
        "Q1": 91,
        "Q2": 91,
        "Q3": 92,
        "Q4": 92,
    }

    for quarter in [
        "Q1",
        "Q2",
        "Q3",
        "Q4",
    ]:

        quarter_dir = (
            EXTRACTED / quarter
        )

        if not quarter_dir.exists():
            raise RuntimeError(
                f"Missing quarter directory: "
                f"{quarter_dir}"
            )

        quarter_files = sorted(
            quarter_dir.glob(
                "2016-*.csv"
            )
        )

        print(
            f"{quarter}: "
            f"{len(quarter_files)} "
            f"daily data CSVs"
        )

        expected = (
            expected_quarter_counts[
                quarter
            ]
        )

        if (
            len(quarter_files)
            != expected
        ):
            raise RuntimeError(
                f"{quarter}: expected "
                f"{expected} daily files, "
                f"found "
                f"{len(quarter_files)}."
            )

        files.extend(
            quarter_files
        )

    files = sorted(
        files,
        key=lambda p: p.name,
    )

    return files


# ============================================================
# STEP 2/3 — CALENDAR AND HEADER VALIDATION
# ============================================================

def validate_files(files):

    print(
        "\n===== FILE DISCOVERY ====="
    )

    print(
        f"Daily CSV files found : "
        f"{len(files)}"
    )

    if len(files) != 366:
        raise RuntimeError(
            "Expected exactly 366 "
            "legitimate daily files."
        )

    names = [
        p.stem
        for p in files
    ]

    duplicate_dates = sorted(
        {
            name
            for name in names
            if names.count(name) > 1
        }
    )

    expected_dates = {
        d.strftime("%Y-%m-%d")
        for d in pd.date_range(
            "2016-01-01",
            "2016-12-31",
            freq="D",
        )
    }

    actual_dates = set(
        names
    )

    missing_dates = sorted(
        expected_dates
        - actual_dates
    )

    unexpected_dates = sorted(
        actual_dates
        - expected_dates
    )

    print(
        f"Distinct dates         : "
        f"{len(actual_dates)}"
    )

    print(
        f"Expected dates         : "
        f"{len(expected_dates)}"
    )

    print(
        f"Missing dates          : "
        f"{len(missing_dates)}"
    )

    print(
        f"Unexpected dates       : "
        f"{len(unexpected_dates)}"
    )

    print(
        f"Duplicate dates        : "
        f"{len(duplicate_dates)}"
    )

    if duplicate_dates:
        raise RuntimeError(
            f"Duplicate dates: "
            f"{duplicate_dates}"
        )

    if missing_dates:
        raise RuntimeError(
            f"Missing dates: "
            f"{missing_dates}"
        )

    if unexpected_dates:
        raise RuntimeError(
            f"Unexpected dates: "
            f"{unexpected_dates}"
        )

    print(
        "\n===== HEADER VALIDATION ====="
    )

    bad_files = []

    for i, path in enumerate(
        files,
        start=1,
    ):

        columns = list(
            pd.read_csv(
                path,
                nrows=0,
            ).columns
        )

        missing = [
            col
            for col in USECOLS
            if col not in columns
        ]

        if missing:
            bad_files.append(
                (
                    str(path),
                    missing,
                )
            )

        if (
            i % 50 == 0
            or i == len(files)
        ):
            print(
                f"Checked "
                f"{i:3d}/"
                f"{len(files)} "
                f"files"
            )

    if bad_files:

        for path, missing in bad_files:
            print(
                f"{path}: "
                f"{missing}"
            )

        raise RuntimeError(
            f"{len(bad_files)} files "
            "failed header validation."
        )

    print(
        f"PASS: all {len(files)} "
        f"files contain all "
        f"{len(USECOLS)} "
        f"required columns."
    )


# ============================================================
# STEP 3 — CONTROLLED INGESTION
# ============================================================

def load_official_data(files):

    print(
        "\n===== CONTROLLED INGESTION ====="
    )

    frames = []
    total_rows = 0

    start = (
        time.perf_counter()
    )

    for i, path in enumerate(
        files,
        start=1,
    ):

        df = pd.read_csv(
            path,
            usecols=USECOLS,
            low_memory=False,
        )

        df["date"] = (
            pd.to_datetime(
                df["date"],
                errors="raise",
            )
        )

        failure_values = set(
            df["failure"]
            .dropna()
            .unique()
            .tolist()
        )

        invalid = (
            failure_values
            - {0, 1}
        )

        if invalid:
            raise RuntimeError(
                f"Invalid failure "
                f"labels in {path}: "
                f"{invalid}"
            )

        frames.append(df)

        total_rows += len(df)

        if (
            i % 25 == 0
            or i == len(files)
        ):

            elapsed = (
                time.perf_counter()
                - start
            )

            print(
                f"Loaded "
                f"{i:3d}/"
                f"{len(files)} files | "
                f"rows so far: "
                f"{total_rows:,} | "
                f"elapsed: "
                f"{elapsed:.1f} s"
            )

    print(
        "\nConcatenating "
        "daily frames..."
    )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    print(
        "\n===== INGESTION SUMMARY ====="
    )

    print(
        f"Rows read               : "
        f"{total_rows:,}"
    )

    print(
        f"Rows after concatenation: "
        f"{len(combined):,}"
    )

    print(
        f"Columns retained        : "
        f"{len(combined.columns)}"
    )

    print(
        f"Expected columns        : "
        f"{len(USECOLS)}"
    )

    print(
        f"Wall-clock seconds      : "
        f"{elapsed:.2f}"
    )

    print(
        "Date range              : "
        f"{combined['date'].min().date()}"
        " -> "
        f"{combined['date'].max().date()}"
    )

    print(
        f"Distinct dates          : "
        f"{combined['date'].nunique()}"
    )

    if (
        len(combined)
        != total_rows
    ):
        raise RuntimeError(
            "Row mismatch after "
            "concatenation."
        )

    if (
        len(combined.columns)
        != 28
    ):
        raise RuntimeError(
            "Expected 28 columns."
        )

    if (
        combined["date"].nunique()
        != 366
    ):
        raise RuntimeError(
            "Expected 366 dates."
        )

    return (
        combined,
        elapsed,
    )


# ============================================================
# STEP 4/5 — PERIOD AUDIT
# ============================================================

def audit_period(
    df,
    period_name,
    start_date,
    end_date,
):

    start = pd.Timestamp(
        start_date
    )

    end = pd.Timestamp(
        end_date
    )

    subset = df[
        (df["date"] >= start)
        & (df["date"] <= end)
    ].copy()

    rows_raw = len(
        subset
    )

    duplicate_mask = (
        subset.duplicated(
            subset=[
                "date",
                "serial_number",
            ],
            keep="first",
        )
    )

    duplicate_rows = int(
        duplicate_mask.sum()
    )

    dedup = (
        subset.drop_duplicates(
            subset=[
                "date",
                "serial_number",
            ],
            keep="first",
        )
    )

    rows_after_dedup = len(
        dedup
    )

    calendar_days_present = int(
        dedup[
            "date"
        ].nunique()
    )

    expected_days = len(
        pd.date_range(
            start,
            end,
            freq="D",
        )
    )

    missing_days = (
        expected_days
        - calendar_days_present
    )

    unique_drives = int(
        dedup[
            "serial_number"
        ].nunique()
    )

    failed_drives = int(
        dedup.loc[
            dedup[
                "failure"
            ] == 1,
            "serial_number",
        ].nunique()
    )

    failure_rate = (
        failed_drives
        / unique_drives
        * 100
    )

    negative_drives = (
        unique_drives
        - failed_drives
    )

    ratio = (
        negative_drives
        / failed_drives
        if failed_drives
        else float("inf")
    )

    return {
        "period":
            period_name,

        "start_date":
            str(start.date()),

        "end_date":
            str(end.date()),

        "calendar_days_present":
            calendar_days_present,

        "missing_days":
            missing_days,

        "rows_raw":
            rows_raw,

        "rows_after_dedup":
            rows_after_dedup,

        "duplicate_rows":
            duplicate_rows,

        "unique_drives":
            unique_drives,

        "failed_drives":
            failed_drives,

        "drive_level_failure_rate":
            failure_rate,

        "negative_to_positive_drive_ratio":
            ratio,
    }


def print_audit(result):

    print(
        f"\n{result['period']}"
    )

    print(
        "Period                     : "
        f"{result['start_date']}"
        " -> "
        f"{result['end_date']}"
    )

    print(
        "Calendar days present      : "
        f"{result['calendar_days_present']}"
    )

    print(
        "Missing days               : "
        f"{result['missing_days']}"
    )

    print(
        "Rows raw                   : "
        f"{result['rows_raw']:,}"
    )

    print(
        "Rows after dedup           : "
        f"{result['rows_after_dedup']:,}"
    )

    print(
        "Duplicate drive-day rows   : "
        f"{result['duplicate_rows']:,}"
    )

    print(
        "Unique drives              : "
        f"{result['unique_drives']:,}"
    )

    print(
        "Failed drives              : "
        f"{result['failed_drives']:,}"
    )

    print(
        "Drive-level failure rate   : "
        f"{result['drive_level_failure_rate']:.4f}%"
    )

    print(
        "Positive:negative ratio    : "
        f"1:{result['negative_to_positive_drive_ratio']:.2f}"
    )


# ============================================================
# STEP 4 — JAN-APR ACCEPTANCE GATE
# ============================================================

def validate_jan_apr_reference(
    result,
):

    print(
        "\n===== JAN-APR ACCEPTANCE CHECK ====="
    )

    checks = {
        "calendar_days":
            result[
                "calendar_days_present"
            ]
            == 120,

        "missing_days":
            result[
                "missing_days"
            ]
            == 0,

        "rows_raw":
            result[
                "rows_raw"
            ]
            == 7_318_605,

        "unique_drives":
            result[
                "unique_drives"
            ]
            == 66_073,

        "failed_drives":
            result[
                "failed_drives"
            ]
            == 463,

        "failure_rate":
            round(
                result[
                    "drive_level_failure_rate"
                ],
                4,
            )
            == 0.7007,
    }

    for name, passed in (
        checks.items()
    ):

        print(
            f"{name:20s}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if not all(
        checks.values()
    ):
        raise RuntimeError(
            "Jan-Apr reference "
            "reproduction FAILED."
        )

    print(
        "\nPASS: Jan-Apr "
        "official-source audit "
        "reproduces the D3 "
        "reference figures."
    )


# ============================================================
# STEP 5 — DUPLICATE VALIDATION
# ============================================================

def validate_official_duplicates(
    jan_apr_result,
    full_year_result,
):

    print(
        "\n===== STEP 5: DUPLICATION CHECK ====="
    )

    jan_dup = (
        jan_apr_result[
            "duplicate_rows"
        ]
    )

    full_dup = (
        full_year_result[
            "duplicate_rows"
        ]
    )

    print(
        f"Jan-Apr duplicate rows : "
        f"{jan_dup:,}"
    )

    print(
        f"Full-year duplicates   : "
        f"{full_dup:,}"
    )

    if (
        jan_dup != 0
        or full_dup != 0
    ):
        raise RuntimeError(
            "Official dataset "
            "contains duplicate "
            "drive-day rows."
        )

    print(
        "PASS: official "
        "deduplication is a no-op."
    )


def save_audit_results(
    jan_apr_result,
    full_year_result,
):

    audit_df = pd.DataFrame(
        [
            jan_apr_result,
            full_year_result,
        ]
    )

    audit_df.to_csv(
        AUDIT_OUTPUT,
        index=False,
        float_format="%.8f",
    )

    print(
        "\nAudit written to:"
    )

    print(
        f"  {AUDIT_OUTPUT}"
    )

    return audit_df


# ============================================================
# STEP 6 — FEATURE AVAILABILITY
# ============================================================

def audit_feature_availability(
    df,
):

    print(
        "\n===== STEP 6: SMART FEATURE AVAILABILITY ====="
    )

    start = (
        time.perf_counter()
    )

    total_rows = len(
        df
    )

    null_model_rows = int(
        df[
            "model"
        ].isna().sum()
    )

    model_df = df[
        df["model"].notna()
    ]

    total_models = int(
        model_df[
            "model"
        ].nunique()
    )

    print(
        f"Total drive-day rows       : "
        f"{total_rows:,}"
    )

    print(
        f"Rows with null model       : "
        f"{null_model_rows:,}"
    )

    print(
        f"Distinct non-null models   : "
        f"{total_models:,}"
    )

    results = []

    for i, feature in enumerate(
        FEATURE_COLS,
        start=1,
    ):

        feature_start = (
            time.perf_counter()
        )

        null_rows = int(
            df[
                feature
            ].isna().sum()
        )

        non_null_rows = (
            total_rows
            - null_rows
        )

        null_pct = (
            null_rows
            / total_rows
            * 100
        )

        non_null_pct = (
            100
            - null_pct
        )

        model_counts = (
            model_df
            .groupby(
                "model",
                observed=True,
            )[feature]
            .count()
        )

        models_null = int(
            (
                model_counts == 0
            ).sum()
        )

        models_data = (
            total_models
            - models_null
        )

        models_null_pct = (
            models_null
            / total_models
            * 100
        )

        models_data_pct = (
            100
            - models_null_pct
        )

        results.append(
            {
                "feature":
                    feature,

                "total_rows":
                    total_rows,

                "null_rows":
                    null_rows,

                "null_row_pct":
                    null_pct,

                "non_null_rows":
                    non_null_rows,

                "non_null_row_pct":
                    non_null_pct,

                "total_drive_models":
                    total_models,

                "models_entirely_null":
                    models_null,

                "models_entirely_null_pct":
                    models_null_pct,

                "models_with_data":
                    models_data,

                "models_with_data_pct":
                    models_data_pct,
            }
        )

        elapsed_feature = (
            time.perf_counter()
            - feature_start
        )

        print(
            f"Audited "
            f"{i:2d}/23 "
            f"{feature:<18} | "
            f"null rows: "
            f"{null_pct:6.2f}% | "
            f"entirely-null models: "
            f"{models_null_pct:6.2f}% | "
            f"{elapsed_feature:.2f} s"
        )

    availability = pd.DataFrame(
        results
    )

    availability = (
        availability
        .sort_values(
            by=[
                "null_row_pct",
                "models_entirely_null_pct",
            ],
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    if (
        len(availability)
        != 23
    ):
        raise RuntimeError(
            "Expected 23 "
            "feature audit rows."
        )

    availability.to_csv(
        FEATURE_AVAILABILITY_OUTPUT,
        index=False,
        float_format="%.8f",
    )

    print(
        "\n===== FEATURE AVAILABILITY TABLE ====="
    )

    print(
        "-" * 100
    )

    print(
        f"{'Feature':<18}"
        f"{'Null rows %':>14}"
        f"{'Non-null %':>14}"
        f"{'Null models':>14}"
        f"{'Null models %':>16}"
        f"{'Model data %':>15}"
    )

    print(
        "-" * 100
    )

    for _, row in (
        availability.iterrows()
    ):

        print(
            f"{row['feature']:<18}"
            f"{row['null_row_pct']:>13.2f}%"
            f"{row['non_null_row_pct']:>13.2f}%"
            f"{int(row['models_entirely_null']):>14,}"
            f"{row['models_entirely_null_pct']:>15.2f}%"
            f"{row['models_with_data_pct']:>14.2f}%"
        )

    print(
        "-" * 100
    )

    exact_zero_null = (
        availability[
            availability[
                "null_rows"
            ] == 0
        ]
    )

    print(
        "\nFeatures with exactly "
        "zero null rows: "
        f"{len(exact_zero_null)}"
    )

    print(
        "\nRETENTION DECISION:"
    )

    print(
        "All 23 original SMART "
        "features are retained "
        "for the primary rebuild."
    )

    print(
        "Missing values are NOT "
        "imputed in the E1 sequence "
        "artifact."
    )

    print(
        "Training-derived imputation "
        "will be applied only after "
        "drive-level splitting in "
        "the later experimental stage."
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    print(
        "\nFeature availability "
        "written to:"
    )

    print(
        f"  "
        f"{FEATURE_AVAILABILITY_OUTPUT}"
    )

    print(
        f"\nStep 6 wall-clock seconds: "
        f"{elapsed:.2f}"
    )

    print(
        "\nSTEP 6 STATUS: PASS"
    )

    return (
        availability,
        elapsed,
    )


# ============================================================
# STEP 7 — PREPARE RAW DATA
# ============================================================

def prepare_step7_dataframe(
    df,
):

    print(
        "\n===== STEP 7A: SEQUENCE INPUT PREPARATION ====="
    )

    start = (
        time.perf_counter()
    )

    work = df.copy()

    work["date"] = (
        pd.to_datetime(
            work["date"],
            errors="coerce",
        )
    )

    work = work.dropna(
        subset=[
            "date",
            "serial_number",
        ]
    )

    work["failure"] = (
        pd.to_numeric(
            work["failure"],
            errors="coerce",
        )
        .fillna(0)
        .astype(np.int8)
    )

    for feature in (
        RETAINED_FEATURES
    ):

        work[feature] = (
            pd.to_numeric(
                work[feature],
                errors="coerce",
            )
            .astype(np.float32)
        )

    work = (
        work.sort_values(
            [
                "serial_number",
                "date",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    duplicate_rows = int(
        work.duplicated(
            subset=[
                "date",
                "serial_number",
            ]
        ).sum()
    )

    if duplicate_rows != 0:
        raise RuntimeError(
            "Step 7 requires "
            "unique drive-day rows."
        )

    elapsed = (
        time.perf_counter()
        - start
    )

    print(
        f"Rows prepared            : "
        f"{len(work):,}"
    )

    print(
        f"Unique drives            : "
        f"{work['serial_number'].nunique():,}"
    )

    print(
        f"Retained SMART features  : "
        f"{len(RETAINED_FEATURES)}"
    )

    print(
        f"Duplicate drive-days     : "
        f"{duplicate_rows:,}"
    )

    print(
        f"Preparation seconds      : "
        f"{elapsed:.2f}"
    )

    return (
        work,
        elapsed,
    )


# ============================================================
# STEP 7 — FAILURE DATES
# ============================================================

def get_failure_dates(
    df,
):

    failure_dates = (
        df.loc[
            df["failure"] == 1
        ]
        .groupby(
            "serial_number"
        )["date"]
        .min()
        .to_dict()
    )

    print(
        f"Known failed drives      : "
        f"{len(failure_dates):,}"
    )

    return failure_dates


# ============================================================
# STEP 7 — COUNT VALID WINDOWS FIRST
# ============================================================

def count_valid_sequences(
    df,
    failure_dates,
):

    print(
        "\n===== STEP 7B: VALID-WINDOW COUNT PASS ====="
    )

    start_time = (
        time.perf_counter()
    )

    total_sequences = 0
    positive_sequences = 0

    positive_failed_drives = set()

    candidate_windows = 0
    rejected_noncontiguous = 0
    rejected_failure_or_post = 0

    groups_processed = 0

    grouped = df.groupby(
        "serial_number",
        sort=False,
    )

    total_groups = (
        df[
            "serial_number"
        ].nunique()
    )

    for serial, g in grouped:

        groups_processed += 1

        n = len(g)

        if n < WINDOW_DAYS:
            continue

        # Convert dates to integer calendar-day offsets.
        dates = (
            g["date"]
            .to_numpy(
                dtype="datetime64[D]"
            )
            .astype(np.int64)
        )

        n_candidates = (
            n
            - WINDOW_DAYS
            + 1
        )

        candidate_windows += (
            n_candidates
        )

        starts = np.arange(
            0,
            n_candidates,
            STRIDE,
            dtype=np.int64,
        )

        ends = (
            starts
            + WINDOW_DAYS
            - 1
        )

        # With sorted unique drive-day rows,
        # 14 observations spanning exactly
        # 13 date differences implies
        # 14 consecutive calendar dates.
        spans = (
            dates[ends]
            - dates[starts]
            + 1
        )

        contiguous_mask = (
            spans
            == WINDOW_DAYS
        )

        rejected_noncontiguous += int(
            (
                ~contiguous_mask
            ).sum()
        )

        valid_starts = (
            starts[
                contiguous_mask
            ]
        )

        valid_ends = (
            ends[
                contiguous_mask
            ]
        )

        if (
            valid_starts.size
            == 0
        ):
            continue

        failure_date = (
            failure_dates.get(
                serial
            )
        )

        if (
            failure_date
            is not None
        ):

            failure_day = int(
                np.datetime64(
                    failure_date,
                    "D",
                ).astype(
                    np.int64
                )
            )

            end_days = (
                dates[
                    valid_ends
                ]
            )

            pre_failure_mask = (
                end_days
                < failure_day
            )

            rejected_failure_or_post += int(
                (
                    ~pre_failure_mask
                ).sum()
            )

            valid_starts = (
                valid_starts[
                    pre_failure_mask
                ]
            )

            valid_ends = (
                valid_ends[
                    pre_failure_mask
                ]
            )

            if (
                valid_starts.size
                == 0
            ):
                continue

            days_to_failure = (
                failure_day
                - dates[
                    valid_ends
                ]
            )

            labels = (
                (
                    days_to_failure
                    >= 1
                )
                &
                (
                    days_to_failure
                    <= HORIZON_DAYS
                )
            )

            n_pos = int(
                labels.sum()
            )

            if n_pos > 0:
                positive_failed_drives.add(
                    serial
                )

            positive_sequences += (
                n_pos
            )

        total_sequences += int(
            valid_starts.size
        )

        if (
            groups_processed
            % 5000
            == 0
        ):

            print(
                f"Processed "
                f"{groups_processed:,}/"
                f"{total_groups:,} drives | "
                f"valid sequences="
                f"{total_sequences:,} | "
                f"positives="
                f"{positive_sequences:,}"
            )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    if total_sequences == 0:
        raise RuntimeError(
            "No valid sequences "
            "were found."
        )

    positive_rate = (
        positive_sequences
        / total_sequences
        * 100
    )

    print(
        "\n===== COUNT-PASS SUMMARY ====="
    )

    print(
        f"Candidate positional windows   : "
        f"{candidate_windows:,}"
    )

    print(
        f"Rejected non-contiguous        : "
        f"{rejected_noncontiguous:,}"
    )

    print(
        f"Rejected failure/post-failure  : "
        f"{rejected_failure_or_post:,}"
    )

    print(
        f"Valid emitted sequences        : "
        f"{total_sequences:,}"
    )

    print(
        f"Positive sequences             : "
        f"{positive_sequences:,}"
    )

    print(
        f"Positive sequence rate         : "
        f"{positive_rate:.6f}%"
    )

    print(
        f"Failed drives contributing +ve : "
        f"{len(positive_failed_drives):,}"
    )

    print(
        f"Count-pass wall-clock seconds  : "
        f"{elapsed:.2f}"
    )

    return {
        "total_sequences":
            total_sequences,

        "positive_sequences":
            positive_sequences,

        "positive_rate":
            positive_rate,

        "positive_failed_drives":
            len(
                positive_failed_drives
            ),

        "candidate_windows":
            candidate_windows,

        "rejected_noncontiguous":
            rejected_noncontiguous,

        "rejected_failure_or_post":
            rejected_failure_or_post,

        "count_seconds":
            elapsed,
    }


# ============================================================
# STEP 7 — DISK CAPACITY CHECK
# ============================================================

def check_step7_disk_capacity(
    n_sequences,
):

    n_features = len(
        RETAINED_FEATURES
    )

    x_bytes = (
        n_sequences
        * WINDOW_DAYS
        * n_features
        * np.dtype(
            np.float32
        ).itemsize
    )

    y_bytes = (
        n_sequences
        * np.dtype(
            np.uint8
        ).itemsize
    )

    drive_bytes = (
        n_sequences
        * np.dtype(
            np.int32
        ).itemsize
    )

    date_bytes = (
        n_sequences
        * np.dtype(
            np.int32
        ).itemsize
        * 2
    )

    raw_bytes = (
        x_bytes
        + y_bytes
        + drive_bytes
        + date_bytes
    )

    free_bytes = (
        shutil.disk_usage(
            OUTPUT_DIR
        ).free
    )

    # Need temporary memmaps plus room
    # for final NPZ and overhead.
    recommended_free = int(
        raw_bytes
        * 2.2
    )

    gb = (
        1024 ** 3
    )

    print(
        "\n===== STEP 7 DISK ESTIMATE ====="
    )

    print(
        f"Estimated raw sequence size : "
        f"{raw_bytes / gb:.2f} GiB"
    )

    print(
        f"Current free disk space     : "
        f"{free_bytes / gb:.2f} GiB"
    )

    print(
        f"Recommended minimum free    : "
        f"{recommended_free / gb:.2f} GiB"
    )

    if (
        free_bytes
        < recommended_free
    ):
        raise RuntimeError(
            "\nInsufficient free disk "
            "space for safe Step 7 "
            "materialization. "
            "No sequence writing started."
        )

    return raw_bytes


# ============================================================
# STEP 7 — ALLOCATE MEMORY-MAPPED ARRAYS
# ============================================================

def allocate_sequence_memmaps(
    n_sequences,
):

    print(
        "\n===== STEP 7C: ALLOCATING TEMPORARY ARRAYS ====="
    )

    paths = {
        "X":
            TMP_DIR / "X.npy",

        "y":
            TMP_DIR / "y.npy",

        "drive_id":
            TMP_DIR / "drive_id.npy",

        "window_start_day":
            TMP_DIR / "window_start_day.npy",

        "window_end_day":
            TMP_DIR / "window_end_day.npy",
    }

    X = np.lib.format.open_memmap(
        paths["X"],
        mode="w+",
        dtype=np.float32,
        shape=(
            n_sequences,
            WINDOW_DAYS,
            len(
                RETAINED_FEATURES
            ),
        ),
    )

    y = np.lib.format.open_memmap(
        paths["y"],
        mode="w+",
        dtype=np.uint8,
        shape=(
            n_sequences,
        ),
    )

    drive_id = (
        np.lib.format.open_memmap(
            paths["drive_id"],
            mode="w+",
            dtype=np.int32,
            shape=(
                n_sequences,
            ),
        )
    )

    window_start_day = (
        np.lib.format.open_memmap(
            paths[
                "window_start_day"
            ],
            mode="w+",
            dtype=np.int32,
            shape=(
                n_sequences,
            ),
        )
    )

    window_end_day = (
        np.lib.format.open_memmap(
            paths[
                "window_end_day"
            ],
            mode="w+",
            dtype=np.int32,
            shape=(
                n_sequences,
            ),
        )
    )

    return (
        paths,
        X,
        y,
        drive_id,
        window_start_day,
        window_end_day,
    )


# ============================================================
# STEP 7 — MATERIALISE WINDOWS
# ============================================================

def materialize_sequences(
    df,
    failure_dates,
    count_result,
):

    print(
        "\n===== STEP 7D: SEQUENCE MATERIALISATION ====="
    )

    start_time = (
        time.perf_counter()
    )

    n_sequences = (
        count_result[
            "total_sequences"
        ]
    )

    (
        paths,
        X,
        y,
        drive_id,
        window_start_day,
        window_end_day,
    ) = allocate_sequence_memmaps(
        n_sequences
    )

    serials = (
        df[
            "serial_number"
        ]
        .drop_duplicates()
        .astype(str)
        .tolist()
    )

    serial_to_id = {
        serial: i
        for i, serial in enumerate(
            serials
        )
    }

    cursor = 0
    positives_written = 0

    grouped = df.groupby(
        "serial_number",
        sort=False,
    )

    total_groups = len(
        serials
    )

    for gi, (
        serial,
        g,
    ) in enumerate(
        grouped,
        start=1,
    ):

        n = len(
            g
        )

        if n < WINDOW_DAYS:
            continue

        dates = (
            g["date"]
            .to_numpy(
                dtype="datetime64[D]"
            )
            .astype(np.int64)
        )

        feats = (
            g[
                RETAINED_FEATURES
            ]
            .to_numpy(
                dtype=np.float32,
                copy=True,
            )
        )

        n_candidates = (
            n
            - WINDOW_DAYS
            + 1
        )

        starts = np.arange(
            0,
            n_candidates,
            STRIDE,
            dtype=np.int64,
        )

        ends = (
            starts
            + WINDOW_DAYS
            - 1
        )

        spans = (
            dates[ends]
            - dates[starts]
            + 1
        )

        contiguous_mask = (
            spans
            == WINDOW_DAYS
        )

        starts = (
            starts[
                contiguous_mask
            ]
        )

        ends = (
            ends[
                contiguous_mask
            ]
        )

        if (
            starts.size
            == 0
        ):
            continue

        failure_date = (
            failure_dates.get(
                serial
            )
        )

        labels = np.zeros(
            starts.size,
            dtype=np.uint8,
        )

        if (
            failure_date
            is not None
        ):

            failure_day = int(
                np.datetime64(
                    failure_date,
                    "D",
                ).astype(
                    np.int64
                )
            )

            end_days = (
                dates[
                    ends
                ]
            )

            pre_failure = (
                end_days
                < failure_day
            )

            starts = (
                starts[
                    pre_failure
                ]
            )

            ends = (
                ends[
                    pre_failure
                ]
            )

            if (
                starts.size
                == 0
            ):
                continue

            days_to_failure = (
                failure_day
                - dates[
                    ends
                ]
            )

            labels = (
                (
                    days_to_failure
                    >= 1
                )
                &
                (
                    days_to_failure
                    <= HORIZON_DAYS
                )
            ).astype(
                np.uint8
            )

        # ----------------------------------------------
        # Required hard assertion:
        # every emitted window spans exactly 14
        # consecutive calendar dates inclusive.
        # ----------------------------------------------

        emitted_spans = (
            dates[
                ends
            ]
            - dates[
                starts
            ]
            + 1
        )

        if not np.all(
            emitted_spans
            == WINDOW_DAYS
        ):
            bad = (
                emitted_spans[
                    emitted_spans
                    != WINDOW_DAYS
                ]
            )

            raise AssertionError(
                "STEP 7 CONTIGUITY "
                "ASSERTION FAILED. "
                f"Observed spans: "
                f"{np.unique(bad)}"
            )

        k = int(
            starts.size
        )

        destination = slice(
            cursor,
            cursor + k,
        )

        # Build each 14-day block.
        # k is at most approximately the
        # number of days for one drive,
        # so this does not create a huge
        # temporary object.
        for local_i, start_idx in enumerate(
            starts
        ):

            X[
                cursor + local_i
            ] = feats[
                start_idx:
                start_idx
                + WINDOW_DAYS
            ]

        y[
            destination
        ] = labels

        drive_id[
            destination
        ] = serial_to_id[
            str(serial)
        ]

        window_start_day[
            destination
        ] = dates[
            starts
        ].astype(
            np.int32
        )

        window_end_day[
            destination
        ] = dates[
            ends
        ].astype(
            np.int32
        )

        positives_written += int(
            labels.sum()
        )

        cursor += k

        if (
            gi % 5000
            == 0
        ):

            print(
                f"Materialised "
                f"{gi:,}/"
                f"{total_groups:,} drives | "
                f"sequences="
                f"{cursor:,}/"
                f"{n_sequences:,} | "
                f"positives="
                f"{positives_written:,}"
            )

    if (
        cursor
        != n_sequences
    ):
        raise RuntimeError(
            f"Count/materialisation "
            f"mismatch: expected "
            f"{n_sequences:,}, wrote "
            f"{cursor:,}."
        )

    if (
        positives_written
        != count_result[
            "positive_sequences"
        ]
    ):
        raise RuntimeError(
            "Positive-label count "
            "changed between counting "
            "and materialisation."
        )

    # Hard global span assertion.
    all_spans = (
        window_end_day[:]
        - window_start_day[:]
        + 1
    )

    if not np.all(
        all_spans
        == WINDOW_DAYS
    ):
        raise AssertionError(
            "At least one emitted "
            "sequence has calendar span "
            "other than 14 days."
        )

    X.flush()
    y.flush()
    drive_id.flush()
    window_start_day.flush()
    window_end_day.flush()

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print(
        "\n===== MATERIALISATION CHECK ====="
    )

    print(
        f"Sequences written         : "
        f"{cursor:,}"
    )

    print(
        f"Positive labels written   : "
        f"{positives_written:,}"
    )

    print(
        "Calendar-span assertion  : PASS"
    )

    print(
        f"Materialisation seconds   : "
        f"{elapsed:.2f}"
    )

    return (
        paths,
        serials,
        elapsed,
    )


# ============================================================
# STEP 7 — FINAL NPZ
# ============================================================

def save_sequence_npz(
    paths,
    serials,
    count_result,
):

    print(
        "\n===== STEP 7E: WRITING FINAL NPZ ====="
    )

    start_time = (
        time.perf_counter()
    )

    X = np.load(
        paths["X"],
        mmap_mode="r",
    )

    y = np.load(
        paths["y"],
        mmap_mode="r",
    )

    drive_id = np.load(
        paths["drive_id"],
        mmap_mode="r",
    )

    window_start_day = np.load(
        paths[
            "window_start_day"
        ],
        mmap_mode="r",
    )

    window_end_day = np.load(
        paths[
            "window_end_day"
        ],
        mmap_mode="r",
    )

    feature_names = np.asarray(
        RETAINED_FEATURES,
        dtype="U32",
    )

    unique_serials = np.asarray(
        serials,
        dtype="U64",
    )

    # Days are stored as integer offsets
    # from 1970-01-01 to remain compact.
    date_epoch = np.asarray(
        ["1970-01-01"],
        dtype="U10",
    )

    metadata = np.asarray(
        [
            WINDOW_DAYS,
            HORIZON_DAYS,
            STRIDE,
        ],
        dtype=np.int32,
    )

    print(
        "Compressing sequence "
        "artifact. This can take "
        "substantial time because "
        "the full-year array is large."
    )

    np.savez_compressed(
        SEQUENCE_OUTPUT,

        X=X,

        y=y,

        drive_id=drive_id,

        unique_serials=unique_serials,

        window_start_day=(
            window_start_day
        ),

        window_end_day=(
            window_end_day
        ),

        date_epoch=(
            date_epoch
        ),

        feature_names=(
            feature_names
        ),

        sequence_parameters=(
            metadata
        ),

        total_sequences=np.asarray(
            [
                count_result[
                    "total_sequences"
                ]
            ],
            dtype=np.int64,
        ),

        positive_sequences=np.asarray(
            [
                count_result[
                    "positive_sequences"
                ]
            ],
            dtype=np.int64,
        ),
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    size_gib = (
        SEQUENCE_OUTPUT
        .stat()
        .st_size
        / (
            1024 ** 3
        )
    )

    print(
        f"Final artifact:"
        f"\n  "
        f"{SEQUENCE_OUTPUT}"
    )

    print(
        f"Compressed size: "
        f"{size_gib:.2f} GiB"
    )

    print(
        f"NPZ write seconds: "
        f"{elapsed:.2f}"
    )

    return elapsed


# ============================================================
# STEP 7 — VERIFY SAVED ARTIFACT
# ============================================================

def verify_sequence_artifact(
    count_result,
):

    print(
        "\n===== STEP 7F: FINAL ARTIFACT VERIFICATION ====="
    )

    with np.load(
        SEQUENCE_OUTPUT,
        allow_pickle=False,
    ) as z:

        required = {
            "X",
            "y",
            "drive_id",
            "unique_serials",
            "window_start_day",
            "window_end_day",
            "date_epoch",
            "feature_names",
            "sequence_parameters",
            "total_sequences",
            "positive_sequences",
        }

        missing = (
            required
            - set(
                z.files
            )
        )

        if missing:
            raise RuntimeError(
                f"NPZ missing arrays: "
                f"{missing}"
            )

        X = z["X"]
        y = z["y"]

        starts = (
            z[
                "window_start_day"
            ]
        )

        ends = (
            z[
                "window_end_day"
            ]
        )

        if (
            X.shape[0]
            != count_result[
                "total_sequences"
            ]
        ):
            raise RuntimeError(
                "Saved sequence count "
                "does not match count pass."
            )

        if (
            X.shape[1]
            != WINDOW_DAYS
        ):
            raise RuntimeError(
                "Saved window length "
                "is not 14."
            )

        if (
            X.shape[2]
            != len(
                RETAINED_FEATURES
            )
        ):
            raise RuntimeError(
                "Saved feature dimension "
                "is incorrect."
            )

        if int(
            y.sum()
        ) != count_result[
            "positive_sequences"
        ]:
            raise RuntimeError(
                "Saved positive count "
                "is incorrect."
            )

        spans = (
            ends
            - starts
            + 1
        )

        if not np.all(
            spans
            == WINDOW_DAYS
        ):
            raise AssertionError(
                "Saved NPZ contains "
                "a non-14-day window."
            )

        nan_count = int(
            np.isnan(
                X
            ).sum()
        )

        total_values = int(
            X.size
        )

        nan_pct = (
            nan_count
            / total_values
            * 100
        )

        print(
            f"X shape                  : "
            f"{X.shape}"
        )

        print(
            f"y shape                  : "
            f"{y.shape}"
        )

        print(
            f"Unique drives mapped     : "
            f"{len(z['unique_serials']):,}"
        )

        print(
            f"Positive labels          : "
            f"{int(y.sum()):,}"
        )

        print(
            f"NaN SMART values retained: "
            f"{nan_count:,} "
            f"({nan_pct:.4f}%)"
        )

        print(
            "Calendar-span assertion : PASS"
        )

    print(
        "\nSTEP 7 STATUS: PASS"
    )


# ============================================================
# CLEAN TEMP ARRAYS AFTER SUCCESS
# ============================================================

def cleanup_step7_temp(
    paths,
):

    print(
        "\n===== STEP 7 TEMP CLEANUP ====="
    )

    for path in (
        paths.values()
    ):

        if path.exists():
            path.unlink()

    try:
        TMP_DIR.rmdir()
    except OSError:
        pass

    print(
        "Temporary memmap files "
        "removed."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    overall_start = (
        time.perf_counter()
    )

    print(
        "=========================================="
    )

    print(
        "HATPF OFFICIAL BACKBLAZE 2016 REBUILD"
    )

    print(
        "E1 STEPS 1-7 VALIDATION PIPELINE"
    )

    print(
        "=========================================="
    )

    print(
        "Started:",
        datetime.now().isoformat(),
    )

    print(
        "\n===== FEATURE CONFIGURATION ====="
    )

    print(
        f"Original features : "
        f"{len(FEATURE_COLS)}"
    )

    print(
        f"Retained features : "
        f"{len(RETAINED_FEATURES)}"
    )

    print(
        f"Metadata columns  : "
        f"{len(META_COLS)}"
    )

    print(
        f"Input columns     : "
        f"{len(USECOLS)}"
    )

    if (
        len(FEATURE_COLS)
        != 23
    ):
        raise RuntimeError(
            "Expected 23 "
            "SMART features."
        )

    # --------------------------------------------------------
    # STEP 2
    # --------------------------------------------------------

    files = (
        discover_daily_files()
    )

    validate_files(
        files
    )

    # --------------------------------------------------------
    # STEP 3
    # --------------------------------------------------------

    combined, ingestion_seconds = (
        load_official_data(
            files
        )
    )

    print(
        "\nSTEP 3 STATUS: PASS"
    )

    # --------------------------------------------------------
    # STEP 4
    # --------------------------------------------------------

    print(
        "\n===== OFFICIAL-SOURCE AUDIT ====="
    )

    jan_apr_result = (
        audit_period(
            combined,
            (
                "Official Backblaze "
                "2016-01-01 to "
                "2016-04-29"
            ),
            "2016-01-01",
            "2016-04-29",
        )
    )

    full_year_result = (
        audit_period(
            combined,
            (
                "Official Backblaze "
                "full-year 2016"
            ),
            "2016-01-01",
            "2016-12-31",
        )
    )

    print_audit(
        jan_apr_result
    )

    print_audit(
        full_year_result
    )

    validate_jan_apr_reference(
        jan_apr_result
    )

    # --------------------------------------------------------
    # STEP 5
    # --------------------------------------------------------

    validate_official_duplicates(
        jan_apr_result,
        full_year_result,
    )

    save_audit_results(
        jan_apr_result,
        full_year_result,
    )

    # --------------------------------------------------------
    # STEP 6
    # --------------------------------------------------------

    (
        feature_availability,
        step6_seconds,
    ) = (
        audit_feature_availability(
            combined
        )
    )

    # --------------------------------------------------------
    # STEP 7
    # --------------------------------------------------------

    (
        sequence_df,
        step7_prepare_seconds,
    ) = (
        prepare_step7_dataframe(
            combined
        )
    )

    failure_dates = (
        get_failure_dates(
            sequence_df
        )
    )

    count_result = (
        count_valid_sequences(
            sequence_df,
            failure_dates,
        )
    )

    check_step7_disk_capacity(
        count_result[
            "total_sequences"
        ]
    )

    (
        temp_paths,
        serials,
        materialize_seconds,
    ) = (
        materialize_sequences(
            sequence_df,
            failure_dates,
            count_result,
        )
    )

    npz_seconds = (
        save_sequence_npz(
            temp_paths,
            serials,
            count_result,
        )
    )

    verify_sequence_artifact(
        count_result
    )

    cleanup_step7_temp(
        temp_paths
    )

    # --------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------

    total_seconds = (
        time.perf_counter()
        - overall_start
    )

    print(
        "\n===== E1 STEPS 1-7 FINAL STATUS ====="
    )

    print(
        "STEP 1: PASS — official "
        "quarterly archives previously "
        "downloaded, hashed and "
        "integrity-tested."
    )

    print(
        "STEP 2: PASS — 366 "
        "legitimate daily CSVs cover "
        "the complete leap-year calendar."
    )

    print(
        "STEP 3: PASS — official "
        "2016 source ingested using "
        "5 metadata + 23 SMART columns."
    )

    print(
        "STEP 4: PASS — Jan-Apr "
        "D3 reference figures reproduced."
    )

    print(
        "STEP 5: PASS — zero duplicate "
        "(date, serial_number) rows."
    )

    print(
        "STEP 6: PASS — feature "
        "availability quantified and "
        "all 23 original features "
        "retained for controlled "
        "comparability."
    )

    print(
        "STEP 7: PASS — contiguous "
        "14-calendar-day windows rebuilt "
        "with 7-calendar-day future "
        "failure labels."
    )

    print(
        "\n===== STEP 7 KEY RESULTS ====="
    )

    print(
        f"Total sequences          : "
        f"{count_result['total_sequences']:,}"
    )

    print(
        f"Positive sequences       : "
        f"{count_result['positive_sequences']:,}"
    )

    print(
        f"Positive rate            : "
        f"{count_result['positive_rate']:.6f}%"
    )

    print(
        "Failed drives producing "
        "positive sequences: "
        f"{count_result['positive_failed_drives']:,}"
    )

    print(
        "\n===== OUTPUTS ====="
    )

    print(
        f"Audit:"
        f"\n  {AUDIT_OUTPUT}"
    )

    print(
        f"Feature availability:"
        f"\n  {FEATURE_AVAILABILITY_OUTPUT}"
    )

    print(
        f"Official sequences:"
        f"\n  {SEQUENCE_OUTPUT}"
    )

    print(
        "\n===== WALL-CLOCK ====="
    )

    print(
        f"Ingestion                : "
        f"{ingestion_seconds:.2f} s"
    )

    print(
        f"Feature availability     : "
        f"{step6_seconds:.2f} s"
    )

    print(
        f"Step 7 preparation       : "
        f"{step7_prepare_seconds:.2f} s"
    )

    print(
        f"Window counting          : "
        f"{count_result['count_seconds']:.2f} s"
    )

    print(
        f"Sequence materialisation : "
        f"{materialize_seconds:.2f} s"
    )

    print(
        f"NPZ writing              : "
        f"{npz_seconds:.2f} s"
    )

    print(
        f"TOTAL                     : "
        f"{total_seconds:.2f} s"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "The sequence artifact "
        "contains raw SMART values "
        "with NaNs preserved."
    )

    print(
        "No full-dataset median "
        "imputation or scaling has "
        "been applied."
    )

    print(
        "Imputation/scaling must be "
        "fit on training data only "
        "after drive-level splitting."
    )

    print(
        "Do not start GPU experiments "
        "until Step 7 output has been "
        "reviewed and E1 Step 8 "
        "reporting completed."
    )


if __name__ == "__main__":
    main()
