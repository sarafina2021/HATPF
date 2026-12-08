from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/home/ndennis/FLCODES/anchor-1")
E2 = ROOT / "E2_historical_integrity"

SEQUENCES = E2 / "sequence_integrity.csv"

OFFICIAL_FAILURES = (
    ROOT
    / "dataset_audit"
    / "backblaze"
    / "results"
    / "official_failure_rows.csv"
)

CONTAMINATION_AUDIT = E2 / "contamination_audit.csv"

OUT_WINDOWS = E2 / "actual_label_contamination.csv"
OUT_DRIVES = E2 / "actual_label_contamination_by_drive.csv"
OUT_SUMMARY = E2 / "E2_actual_contamination_summary.csv"

HORIZON = 7

EXPECTED_TOTAL = 1_470_042
EXPECTED_HIST_POS = 511
EXPECTED_HIST_NEG = 1_469_531


print("=" * 72)
print("E2 ACTUAL LABEL-CONTAMINATION AUDIT")
print("=" * 72)


# ============================================================
# LOAD HISTORICAL EMITTED WINDOWS
# ============================================================

seq = pd.read_csv(
    SEQUENCES,
    parse_dates=[
        "window_start_date",
        "window_end_date",
    ],
)

print("\nHistorical emitted windows:")
print(f"Total:     {len(seq):,}")
print(
    f"Positive:  "
    f"{int((seq['historical_label'] == 1).sum()):,}"
)
print(
    f"Negative:  "
    f"{int((seq['historical_label'] == 0).sum()):,}"
)

assert len(seq) == EXPECTED_TOTAL

hist_pos = int(
    (seq["historical_label"] == 1).sum()
)

hist_neg = int(
    (seq["historical_label"] == 0).sum()
)

assert hist_pos == EXPECTED_HIST_POS
assert hist_neg == EXPECTED_HIST_NEG

print("Historical count assertions: PASS")


# ============================================================
# LOAD OFFICIAL FAILURE DATES
# ============================================================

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
    .rename(
        columns={
            "date": "official_failure_date"
        }
    )
)

print(
    f"\nOfficial failed drives: "
    f"{len(official):,}"
)

assert len(official) == 463


# ============================================================
# IDENTIFY THE 258 HISTORICALLY UNLABELLED FAILURES
# ============================================================

drive_audit = pd.read_csv(
    CONTAMINATION_AUDIT
)

unlabelled = drive_audit.loc[
    drive_audit[
        "kaggle_has_any_failure_label"
    ].astype(str).str.lower().eq("false")
].copy()

print(
    f"Official failed drives without historical "
    f"Kaggle failure label: {len(unlabelled):,}"
)

assert len(unlabelled) == 258

unlabelled_serials = set(
    unlabelled["serial_number"]
)


# ============================================================
# JOIN OFFICIAL FAILURE DATE TO HISTORICAL WINDOWS
# ============================================================

candidate = seq.loc[
    (seq["historical_label"] == 0)
    & seq["serial_number"].isin(
        unlabelled_serials
    )
].copy()

print(
    f"\nHistorical negative windows belonging to "
    f"the 258 unlabelled official failed drives: "
    f"{len(candidate):,}"
)

# This should reproduce the broad/potential count.
assert len(candidate) == 1907

candidate = candidate.merge(
    official[
        [
            "serial_number",
            "official_failure_date",
        ]
    ],
    on="serial_number",
    how="left",
    validate="many_to_one",
)

assert candidate[
    "official_failure_date"
].notna().all()

candidate[
    "days_to_official_failure"
] = (
    candidate["official_failure_date"]
    - candidate["window_end_date"]
).dt.days


# ============================================================
# DETERMINE COUNTERFACTUAL OFFICIAL LABEL
# ============================================================

candidate[
    "official_rule_label"
] = (
    candidate[
        "days_to_official_failure"
    ]
    .between(
        1,
        HORIZON,
        inclusive="both",
    )
    .astype(int)
)

candidate[
    "actual_label_flip"
] = (
    (candidate["historical_label"] == 0)
    & (candidate["official_rule_label"] == 1)
)

actual = candidate.loc[
    candidate["actual_label_flip"]
].copy()

actual = actual.sort_values(
    [
        "official_failure_date",
        "serial_number",
        "window_end_date",
    ]
)

actual.to_csv(
    OUT_WINDOWS,
    index=False,
)


# ============================================================
# DRIVE-LEVEL ACTUAL CONTAMINATION
# ============================================================

if len(actual) > 0:
    by_drive = (
        actual.groupby(
            [
                "serial_number",
                "official_failure_date",
            ],
            as_index=False,
        )
        .agg(
            actual_mislabeled_negative_windows=(
                "actual_label_flip",
                "size",
            ),
            earliest_mislabeled_window_end=(
                "window_end_date",
                "min",
            ),
            latest_mislabeled_window_end=(
                "window_end_date",
                "max",
            ),
            min_days_to_failure=(
                "days_to_official_failure",
                "min",
            ),
            max_days_to_failure=(
                "days_to_official_failure",
                "max",
            ),
        )
    )
else:
    by_drive = pd.DataFrame(
        columns=[
            "serial_number",
            "official_failure_date",
            "actual_mislabeled_negative_windows",
            "earliest_mislabeled_window_end",
            "latest_mislabeled_window_end",
            "min_days_to_failure",
            "max_days_to_failure",
        ]
    )

by_drive.to_csv(
    OUT_DRIVES,
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================

n_actual = len(actual)

n_actual_drives = (
    actual["serial_number"].nunique()
    if len(actual)
    else 0
)

share_hist_negative = (
    n_actual / hist_neg
)

share_potential = (
    n_actual / len(candidate)
    if len(candidate)
    else np.nan
)

corrected_positive_count = (
    hist_pos + n_actual
)

corrected_negative_count = (
    hist_neg - n_actual
)

print("\nACTUAL LABEL-CONTAMINATION RESULTS")
print("-" * 72)

print(
    f"Broad potentially contaminated negatives: "
    f"{len(candidate):,}"
)

print(
    f"Actual historical negatives that should have "
    f"been positive under official failure dates: "
    f"{n_actual:,}"
)

print(
    f"Unique drives contributing actual label flips: "
    f"{n_actual_drives:,}"
)

print(
    f"Actual contamination share of historical "
    f"negative class: "
    f"{share_hist_negative:.8%}"
)

print(
    f"Actual label flips as share of broad "
    f"potential set: "
    f"{share_potential:.8%}"
)

print(
    f"\nHistorical positive count: "
    f"{hist_pos:,}"
)

print(
    f"Counterfactual positive count after correcting "
    f"only these observable label flips: "
    f"{corrected_positive_count:,}"
)

print(
    f"Historical negative count: "
    f"{hist_neg:,}"
)

print(
    f"Counterfactual negative count after correcting "
    f"only these observable label flips: "
    f"{corrected_negative_count:,}"
)


# ============================================================
# DISTRIBUTION BY DAYS TO FAILURE
# ============================================================

if len(actual):
    dist = (
        actual[
            "days_to_official_failure"
        ]
        .value_counts()
        .sort_index()
    )

    print(
        "\nActual mislabeled negatives by "
        "days to official failure:"
    )

    for days, count in dist.items():
        print(
            f"  {int(days)} day(s): "
            f"{int(count):,}"
        )


# ============================================================
# WRITE SUMMARY
# ============================================================

summary = pd.DataFrame(
    [
        [
            "historical_positive_sequences",
            hist_pos,
        ],
        [
            "historical_negative_sequences",
            hist_neg,
        ],
        [
            "official_failed_drives_without_kaggle_failure_label",
            len(unlabelled),
        ],
        [
            "broad_potentially_contaminated_negative_sequences",
            len(candidate),
        ],
        [
            "actual_mislabeled_negative_sequences",
            n_actual,
        ],
        [
            "drives_contributing_actual_label_flips",
            n_actual_drives,
        ],
        [
            "actual_contamination_share_of_historical_negative_class",
            share_hist_negative,
        ],
        [
            "actual_label_flip_share_of_broad_potential_set",
            share_potential,
        ],
        [
            "counterfactual_positive_count_after_observable_label_correction",
            corrected_positive_count,
        ],
        [
            "counterfactual_negative_count_after_observable_label_correction",
            corrected_negative_count,
        ],
    ],
    columns=[
        "metric",
        "value",
    ],
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)

print("\nOutputs:")
print(OUT_WINDOWS)
print(OUT_DRIVES)
print(OUT_SUMMARY)

print("\nE2 ACTUAL CONTAMINATION AUDIT COMPLETE")
