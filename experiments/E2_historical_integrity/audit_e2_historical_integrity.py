from pathlib import Path
from collections import defaultdict
import csv
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

ROOT = Path("/home/ndennis/FLCODES/anchor-1")

KAGGLE_CSV = Path(
    "/home/ndennis/.cache/kagglehub/datasets/"
    "backblaze/hard-drive-test-data/versions/1/harddrive.csv"
)

OFFICIAL_FAILURES = (
    ROOT
    / "dataset_audit"
    / "backblaze"
    / "results"
    / "official_failure_rows.csv"
)

OUT_DIR = ROOT / "E2_historical_integrity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_CSV = OUT_DIR / "sequence_integrity.csv"
CONTAMINATION_CSV = OUT_DIR / "contamination_audit.csv"
SUMMARY_CSV = OUT_DIR / "E2_summary.csv"
HISTOGRAM_PNG = OUT_DIR / "sequence_span_histogram.png"


WINDOW = 14
HORIZON = 7
STRIDE = 1

EXPECTED_SEQUENCES = 1_470_042
EXPECTED_POSITIVES = 511
EXPECTED_OFFICIAL_FAILURES = 463


# ============================================================
# LOAD HISTORICAL KAGGLE MIRROR
# ============================================================

print("=" * 70)
print("E2 HISTORICAL SEQUENCE INTEGRITY + CONTAMINATION AUDIT")
print("=" * 70)

t0 = time.time()

print("\nLoading Kaggle mirror:")
print(KAGGLE_CSV)

df = pd.read_csv(
    KAGGLE_CSV,
    usecols=["date", "serial_number", "failure"],
    low_memory=False,
)

print(f"Raw rows: {len(df):,}")

df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
)

df = df.dropna(
    subset=["date", "serial_number"]
)

df["failure"] = pd.to_numeric(
    df["failure"],
    errors="coerce",
).fillna(0).astype(int)

# IMPORTANT:
# Do NOT deduplicate here.
# Historical model code did not deduplicate before sequence construction.
df = df.sort_values(
    ["serial_number", "date"]
).reset_index(drop=True)

print(f"Usable rows: {len(df):,}")
print(f"Unique drives: {df['serial_number'].nunique():,}")
print(f"Labelled failed drives: "
      f"{df.loc[df['failure'] == 1, 'serial_number'].nunique():,}")
print(f"Distinct dates: {df['date'].nunique():,}")
print(f"Date range: {df['date'].min().date()} to "
      f"{df['date'].max().date()}")


# ============================================================
# HISTORICAL FAILURE-DATE MAP
# ============================================================

failure_dates = (
    df.loc[df["failure"] == 1]
    .groupby("serial_number")["date"]
    .min()
    .to_dict()
)


# ============================================================
# MIRROR DRIVE-LEVEL LOOKUPS
# ============================================================

mirror_row_counts = (
    df.groupby("serial_number")
    .size()
    .to_dict()
)

mirror_dates = (
    df.groupby("serial_number")["date"]
    .apply(set)
    .to_dict()
)

mirror_has_failure_label = (
    df.groupby("serial_number")["failure"]
    .max()
    .astype(int)
    .to_dict()
)


# ============================================================
# REPLAY HISTORICAL WINDOW GENERATION
# ============================================================

print("\nReplaying historical sequence construction...")

one_day = pd.Timedelta(days=1)

total_sequences = 0
positive_sequences = 0
negative_sequences = 0

spans = []

negative_windows_by_serial = defaultdict(int)
positive_windows_by_serial = defaultdict(int)
all_windows_by_serial = defaultdict(int)

failed_flag_windows = 0

with SEQUENCE_CSV.open(
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "serial_number",
        "window_start_date",
        "window_end_date",
        "span_days",
        "missing_days",
        "historical_label",
        "historical_failed_drive_flag",
    ])

    total_groups = df["serial_number"].nunique()

    for gi, (serial, g) in enumerate(
        df.groupby("serial_number", sort=False),
        start=1,
    ):
        g = g.sort_values("date").reset_index(drop=True)

        dates = pd.to_datetime(g["date"]).to_list()
        failure_date = failure_dates.get(serial)

        n = len(dates)

        if n < WINDOW:
            continue

        for start_idx in range(
            0,
            n - WINDOW + 1,
            STRIDE,
        ):
            end_idx = start_idx + WINDOW
            input_dates = dates[start_idx:end_idx]

            contiguous = all(
                input_dates[i + 1] - input_dates[i]
                == one_day
                for i in range(len(input_dates) - 1)
            )

            if not contiguous:
                continue

            start_date = input_dates[0]
            window_end = input_dates[-1]

            if (
                failure_date is not None
                and window_end >= failure_date
            ):
                continue

            if failure_date is not None:
                days_to_failure = (
                    failure_date - window_end
                ).days

                y = int(
                    1 <= days_to_failure <= HORIZON
                )
            else:
                y = 0

            span_days = (
                window_end - start_date
            ).days + 1

            missing_days = (
                span_days - WINDOW
            )

            total_sequences += 1
            positive_sequences += y
            negative_sequences += (1 - y)

            spans.append(span_days)

            all_windows_by_serial[serial] += 1

            if y == 1:
                positive_windows_by_serial[serial] += 1
            else:
                negative_windows_by_serial[serial] += 1

            historical_failed_flag = int(
                failure_date is not None
            )

            failed_flag_windows += historical_failed_flag

            writer.writerow([
                serial,
                start_date.date().isoformat(),
                window_end.date().isoformat(),
                span_days,
                missing_days,
                y,
                historical_failed_flag,
            ])

        if gi % 5000 == 0:
            print(
                f"  processed {gi:,}/{total_groups:,} drives; "
                f"sequences={total_sequences:,}; "
                f"positives={positive_sequences:,}"
            )


# ============================================================
# ACCEPTANCE CHECKS
# ============================================================

print("\nHistorical reproduction:")

print(f"Generated sequences: {total_sequences:,}")
print(f"Positive sequences:  {positive_sequences:,}")
print(f"Negative sequences:  {negative_sequences:,}")

if total_sequences != EXPECTED_SEQUENCES:
    raise RuntimeError(
        "Historical sequence-count reproduction FAILED: "
        f"expected {EXPECTED_SEQUENCES:,}, "
        f"got {total_sequences:,}"
    )

if positive_sequences != EXPECTED_POSITIVES:
    raise RuntimeError(
        "Historical positive-count reproduction FAILED: "
        f"expected {EXPECTED_POSITIVES:,}, "
        f"got {positive_sequences:,}"
    )

print("Historical sequence count acceptance: PASS")
print("Historical positive count acceptance: PASS")


# ============================================================
# SEQUENCE SPAN STATISTICS
# ============================================================

spans_np = np.asarray(
    spans,
    dtype=np.int16,
)

mean_span = float(np.mean(spans_np))
median_span = float(np.median(spans_np))
p95_span = float(np.percentile(spans_np, 95))
max_span = int(np.max(spans_np))

n_span_gt_14 = int(
    np.sum(spans_np > WINDOW)
)

share_span_gt_14 = (
    n_span_gt_14 / total_sequences
)

print("\nSequence integrity:")
print(f"Mean span:   {mean_span:.6f}")
print(f"Median span: {median_span:.6f}")
print(f"P95 span:    {p95_span:.6f}")
print(f"Max span:    {max_span}")
print(f"Windows span >14: {n_span_gt_14:,}")
print(
    f"Share span >14: "
    f"{share_span_gt_14:.8%}"
)


# ============================================================
# HISTOGRAM
# ============================================================

plt.figure(figsize=(7, 4.5))

unique_spans, span_counts = np.unique(
    spans_np,
    return_counts=True,
)

plt.bar(
    unique_spans,
    span_counts,
)

plt.xlabel("Inclusive calendar span of emitted 14-observation window (days)")
plt.ylabel("Number of historical sequences")
plt.title("Historical Backblaze Sequence Calendar-Span Audit")
plt.tight_layout()
plt.savefig(
    HISTOGRAM_PNG,
    dpi=200,
)
plt.close()

print(f"Saved histogram: {HISTOGRAM_PNG}")


# ============================================================
# LOAD OFFICIAL FAILURE EVENTS
# ============================================================

print("\nLoading official Jan-Apr failure events:")

official = pd.read_csv(
    OFFICIAL_FAILURES,
    usecols=[
        "date",
        "serial_number",
        "failure",
    ],
)

official["date"] = pd.to_datetime(
    official["date"],
    errors="coerce",
)

official["failure"] = pd.to_numeric(
    official["failure"],
    errors="coerce",
).fillna(0).astype(int)

official = official.loc[
    official["failure"] == 1
].copy()

official = (
    official.sort_values(
        ["serial_number", "date"]
    )
    .drop_duplicates(
        subset=["serial_number"],
        keep="first",
    )
)

n_official_failures = len(official)

print(
    f"Official failed drives: "
    f"{n_official_failures:,}"
)

if n_official_failures != EXPECTED_OFFICIAL_FAILURES:
    raise RuntimeError(
        "Official failure-count acceptance FAILED: "
        f"expected {EXPECTED_OFFICIAL_FAILURES:,}, "
        f"got {n_official_failures:,}"
    )

print("Official failure-count acceptance: PASS")


# ============================================================
# CONTAMINATION AUDIT
# ============================================================

rows = []

official_absent_drive_count = 0
official_drive_present_count = 0
failure_date_absent_count = 0
failure_label_absent_count = 0

contaminated_negative_sequences = 0
affected_drives_with_negative_sequences = 0

for row in official.itertuples(index=False):
    serial = row.serial_number
    failure_date = pd.Timestamp(row.date)

    n_mirror_rows = int(
        mirror_row_counts.get(serial, 0)
    )

    drive_present = (
        n_mirror_rows > 0
    )

    if drive_present:
        official_drive_present_count += 1
    else:
        official_absent_drive_count += 1

    dates_for_drive = mirror_dates.get(
        serial,
        set(),
    )

    failure_date_present = (
        failure_date in dates_for_drive
    )

    if not failure_date_present:
        failure_date_absent_count += 1

    has_kaggle_failure_label = bool(
        mirror_has_failure_label.get(
            serial,
            0,
        )
    )

    if not has_kaggle_failure_label:
        failure_label_absent_count += 1

    hist_failure_date = failure_dates.get(
        serial
    )

    n_all_windows = int(
        all_windows_by_serial.get(
            serial,
            0,
        )
    )

    n_negative_windows = int(
        negative_windows_by_serial.get(
            serial,
            0,
        )
    )

    n_positive_windows = int(
        positive_windows_by_serial.get(
            serial,
            0,
        )
    )

    # A potentially contaminated negative window is one emitted
    # for an officially failed drive that the historical Kaggle
    # pipeline did NOT know was failed.
    #
    # Such a drive receives historical_failed_drive_flag = 0,
    # and every emitted window for it is labelled negative.
    potentially_contaminated = (
        drive_present
        and not has_kaggle_failure_label
        and n_negative_windows > 0
    )

    contaminated_for_drive = (
        n_negative_windows
        if potentially_contaminated
        else 0
    )

    contaminated_negative_sequences += (
        contaminated_for_drive
    )

    if contaminated_for_drive > 0:
        affected_drives_with_negative_sequences += 1

    rows.append({
        "serial_number":
            serial,

        "official_failure_date":
            failure_date.date().isoformat(),

        "drive_present_in_kaggle":
            drive_present,

        "n_kaggle_rows":
            n_mirror_rows,

        "official_failure_date_present_in_kaggle":
            failure_date_present,

        "kaggle_has_any_failure_label":
            has_kaggle_failure_label,

        "historical_kaggle_failure_date":
            (
                pd.Timestamp(hist_failure_date)
                .date()
                .isoformat()
                if hist_failure_date is not None
                else ""
            ),

        "n_historical_sequences":
            n_all_windows,

        "n_historical_negative_sequences":
            n_negative_windows,

        "n_historical_positive_sequences":
            n_positive_windows,

        "potentially_contaminated_negative_sequences":
            contaminated_for_drive,
    })


contam = pd.DataFrame(rows)

contam.to_csv(
    CONTAMINATION_CSV,
    index=False,
)

contamination_share_negative = (
    contaminated_negative_sequences
    / negative_sequences
    if negative_sequences
    else np.nan
)


# ============================================================
# CONTAMINATION RESULTS
# ============================================================

print("\nFailure-label contamination:")

print(
    f"Official failed drives: "
    f"{n_official_failures:,}"
)

print(
    f"Official failed drives present somewhere in Kaggle: "
    f"{official_drive_present_count:,}"
)

print(
    f"Official failed drives completely absent from Kaggle: "
    f"{official_absent_drive_count:,}"
)

print(
    f"Official failure dates absent from Kaggle: "
    f"{failure_date_absent_count:,}"
)

print(
    f"Official failed drives with no Kaggle failure=1 label: "
    f"{failure_label_absent_count:,}"
)

print(
    f"Official failed drives contributing at least one "
    f"potentially contaminated negative sequence: "
    f"{affected_drives_with_negative_sequences:,}"
)

print(
    f"Potentially contaminated historical negative sequences: "
    f"{contaminated_negative_sequences:,}"
)

print(
    f"Historical negative sequences: "
    f"{negative_sequences:,}"
)

print(
    f"Potential contamination share of historical negatives: "
    f"{contamination_share_negative:.8%}"
)


# ============================================================
# SUMMARY FILE
# ============================================================

summary = pd.DataFrame([
    ["historical_raw_rows", len(df)],
    ["historical_unique_drives", df["serial_number"].nunique()],
    ["historical_labelled_failed_drives", len(failure_dates)],
    ["historical_sequences", total_sequences],
    ["historical_positive_sequences", positive_sequences],
    ["historical_negative_sequences", negative_sequences],

    ["mean_calendar_span_days", mean_span],
    ["median_calendar_span_days", median_span],
    ["p95_calendar_span_days", p95_span],
    ["max_calendar_span_days", max_span],
    ["windows_span_gt_14", n_span_gt_14],
    ["share_windows_span_gt_14", share_span_gt_14],

    ["official_failed_drives", n_official_failures],
    ["official_failed_drives_present_in_kaggle",
     official_drive_present_count],
    ["official_failed_drives_absent_from_kaggle",
     official_absent_drive_count],
    ["official_failure_dates_absent_from_kaggle",
     failure_date_absent_count],
    ["official_failed_drives_without_kaggle_failure_label",
     failure_label_absent_count],

    ["failed_drives_with_contaminated_negative_sequences",
     affected_drives_with_negative_sequences],

    ["potentially_contaminated_negative_sequences",
     contaminated_negative_sequences],

    ["contamination_share_of_historical_negative_class",
     contamination_share_negative],
], columns=["metric", "value"])

summary.to_csv(
    SUMMARY_CSV,
    index=False,
)


# ============================================================
# FINAL
# ============================================================

elapsed = time.time() - t0

print("\nOutputs:")
print(SEQUENCE_CSV)
print(CONTAMINATION_CSV)
print(SUMMARY_CSV)
print(HISTOGRAM_PNG)

print(
    f"\nTotal wall-clock: "
    f"{elapsed:.2f} seconds"
)

print("\nE2 COMPUTATIONAL AUDIT COMPLETE")
