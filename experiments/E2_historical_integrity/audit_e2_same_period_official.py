from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path("/home/ndennis/FLCODES/anchor-1")
E2 = ROOT / "E2_historical_integrity"

OFFICIAL_ROOT = (
    ROOT
    / "dataset_audit"
    / "backblaze"
    / "official"
)

OUT_SUMMARY = (
    E2 / "E2_same_period_official_summary.csv"
)

OUT_BOUNDARY = (
    E2 / "E2_right_edge_boundary_failures.csv"
)

START = pd.Timestamp("2016-01-01")
END = pd.Timestamp("2016-04-29")
HORIZON_END = END + pd.Timedelta(days=7)

WINDOW = 14
HORIZON = 7

HIST_TOTAL = 1_470_042
HIST_POS = 511
HIST_NEG = 1_469_531


print("=" * 76)
print("E2 CONTROLLED SAME-PERIOD OFFICIAL BACKBLAZE AUDIT")
print("=" * 76)


# ============================================================
# DISCOVER OFFICIAL DAILY FILES
# ============================================================

files = sorted(
    p
    for p in OFFICIAL_ROOT.rglob("*.csv")
    if "__MACOSX" not in str(p)
    and not p.name.startswith("._")
)

print(
    f"\nLegitimate official CSV files discovered: "
    f"{len(files):,}"
)

if not files:
    raise RuntimeError(
        f"No official CSV files found under {OFFICIAL_ROOT}"
    )


# ============================================================
# LOAD ONLY COLUMNS NEEDED FOR E2
# ============================================================

frames = []

for i, path in enumerate(files, start=1):

    try:
        part = pd.read_csv(
            path,
            usecols=[
                "date",
                "serial_number",
                "failure",
            ],
            low_memory=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed reading {path}: {exc}"
        )

    frames.append(part)

    if i % 50 == 0:
        print(
            f"  read {i:,}/{len(files):,} files"
        )

official = pd.concat(
    frames,
    ignore_index=True,
)

official["date"] = pd.to_datetime(
    official["date"],
    errors="coerce",
)

official = official.dropna(
    subset=[
        "date",
        "serial_number",
    ]
)

official["failure"] = pd.to_numeric(
    official["failure"],
    errors="coerce",
).fillna(0).astype(int)

official = official.sort_values(
    [
        "serial_number",
        "date",
    ]
).reset_index(drop=True)

print(
    f"Official rows loaded: "
    f"{len(official):,}"
)

print(
    f"Official date range: "
    f"{official['date'].min().date()} "
    f"to {official['date'].max().date()}"
)


# ============================================================
# PRIMARY DATAFRAME:
# EXACT SAME CALENDAR PERIOD AS HISTORICAL MIRROR
# ============================================================

closed = official.loc[
    official["date"].between(
        START,
        END,
        inclusive="both",
    )
].copy()

print("\nPRIMARY CLOSED-PERIOD DATASET")
print("-" * 76)

print(
    f"Rows: "
    f"{len(closed):,}"
)

print(
    f"Distinct dates: "
    f"{closed['date'].nunique():,}"
)

print(
    f"Unique drives: "
    f"{closed['serial_number'].nunique():,}"
)

closed_failures = (
    closed.loc[
        closed["failure"] == 1
    ]
    .groupby(
        "serial_number"
    )["date"]
    .min()
    .to_dict()
)

print(
    f"Known failed drives: "
    f"{len(closed_failures):,}"
)

assert closed["date"].nunique() == 120
assert len(closed_failures) == 463


# ============================================================
# COUNT FUNCTION — SAME SEMANTICS AS FROZEN E1
# ============================================================

def count_sequences(
    df,
    failure_dates,
):
    total_sequences = 0
    positive_sequences = 0
    positive_failed_drives = set()

    candidate_windows = 0
    rejected_noncontiguous = 0
    rejected_failure_or_post = 0

    for serial, g in df.groupby(
        "serial_number",
        sort=False,
    ):
        g = g.sort_values(
            "date"
        ).reset_index(drop=True)

        n = len(g)

        if n < WINDOW:
            continue

        dates = (
            g["date"]
            .to_numpy(
                dtype="datetime64[D]"
            )
            .astype(np.int64)
        )

        n_candidates = (
            n - WINDOW + 1
        )

        candidate_windows += n_candidates

        starts = np.arange(
            0,
            n_candidates,
            1,
            dtype=np.int64,
        )

        ends = (
            starts + WINDOW - 1
        )

        spans = (
            dates[ends]
            - dates[starts]
            + 1
        )

        contiguous_mask = (
            spans == WINDOW
        )

        rejected_noncontiguous += int(
            (~contiguous_mask).sum()
        )

        valid_starts = starts[
            contiguous_mask
        ]

        valid_ends = ends[
            contiguous_mask
        ]

        if valid_starts.size == 0:
            continue

        failure_date = (
            failure_dates.get(serial)
        )

        if failure_date is not None:

            failure_day = int(
                np.datetime64(
                    failure_date,
                    "D",
                ).astype(np.int64)
            )

            end_days = dates[
                valid_ends
            ]

            pre_failure_mask = (
                end_days < failure_day
            )

            rejected_failure_or_post += int(
                (~pre_failure_mask).sum()
            )

            valid_starts = valid_starts[
                pre_failure_mask
            ]

            valid_ends = valid_ends[
                pre_failure_mask
            ]

            if valid_starts.size == 0:
                continue

            days_to_failure = (
                failure_day
                - dates[valid_ends]
            )

            labels = (
                (days_to_failure >= 1)
                & (days_to_failure <= HORIZON)
            )

            n_pos = int(
                labels.sum()
            )

            positive_sequences += n_pos

            if n_pos > 0:
                positive_failed_drives.add(
                    serial
                )

        total_sequences += int(
            valid_starts.size
        )

    return {
        "candidate_windows":
            candidate_windows,

        "rejected_noncontiguous":
            rejected_noncontiguous,

        "rejected_failure_or_post":
            rejected_failure_or_post,

        "total_sequences":
            total_sequences,

        "positive_sequences":
            positive_sequences,

        "negative_sequences":
            total_sequences
            - positive_sequences,

        "positive_failed_drives":
            len(
                positive_failed_drives
            ),
    }


# ============================================================
# PRIMARY CLOSED-PERIOD COUNT
# ============================================================

primary = count_sequences(
    closed,
    closed_failures,
)

print("\nPRIMARY OFFICIAL JAN 1-APR 29 RESULT")
print("-" * 76)

for key, value in primary.items():
    print(
        f"{key}: "
        f"{value:,}"
        if isinstance(value, int)
        else f"{key}: {value}"
    )


# ============================================================
# RIGHT-EDGE CENSORING AUDIT
# ============================================================

boundary_failures = official.loc[
    (official["failure"] == 1)
    & (official["date"] > END)
    & (official["date"] <= HORIZON_END),
    [
        "date",
        "serial_number",
    ],
].copy()

boundary_failures = (
    boundary_failures
    .sort_values(
        [
            "serial_number",
            "date",
        ]
    )
    .drop_duplicates(
        subset=[
            "serial_number",
        ],
        keep="first",
    )
    .rename(
        columns={
            "date":
                "failure_date"
        }
    )
)

boundary_failures[
    "days_after_primary_period_end"
] = (
    boundary_failures[
        "failure_date"
    ]
    - END
).dt.days

boundary_failures.to_csv(
    OUT_BOUNDARY,
    index=False,
)

print("\nRIGHT-EDGE FAILURE AUDIT")
print("-" * 76)

print(
    f"Official failures Apr 30-May 6: "
    f"{len(boundary_failures):,}"
)


# ============================================================
# HORIZON-AWARE FAILURE MAP
#
# Observations remain strictly Jan1-Apr29.
# Only failure-event knowledge is extended through May6.
# ============================================================

failure_source_horizon = official.loc[
    official["date"].between(
        START,
        HORIZON_END,
        inclusive="both",
    )
]

horizon_failure_dates = (
    failure_source_horizon.loc[
        failure_source_horizon[
            "failure"
        ] == 1
    ]
    .groupby(
        "serial_number"
    )["date"]
    .min()
    .to_dict()
)

horizon_aware = count_sequences(
    closed,
    horizon_failure_dates,
)

print("\nHORIZON-AWARE SENSITIVITY RESULT")
print("-" * 76)

print(
    "Observations remain Jan 1-Apr 29; "
    "failure events known through May 6."
)

for key, value in horizon_aware.items():
    print(
        f"{key}: "
        f"{value:,}"
        if isinstance(value, int)
        else f"{key}: {value}"
    )


# ============================================================
# CONTROLLED COMPARISONS
# ============================================================

official_total = (
    primary["total_sequences"]
)

official_pos = (
    primary["positive_sequences"]
)

official_neg = (
    primary["negative_sequences"]
)

additional_total = (
    official_total
    - HIST_TOTAL
)

additional_pos = (
    official_pos
    - HIST_POS
)

total_ratio = (
    official_total / HIST_TOTAL
)

positive_ratio = (
    official_pos / HIST_POS
)

hist_pos_rate = (
    HIST_POS / HIST_TOTAL
)

official_pos_rate = (
    official_pos / official_total
)

print("\nCONTROLLED SAME-PERIOD COMPARISON")
print("-" * 76)

print(
    f"Historical mirror sequences: "
    f"{HIST_TOTAL:,}"
)

print(
    f"Official Jan-Apr sequences: "
    f"{official_total:,}"
)

print(
    f"Additional official sequences: "
    f"{additional_total:,}"
)

print(
    f"Sequence-count ratio "
    f"(official/mirror): "
    f"{total_ratio:.6f}x"
)

print()

print(
    f"Historical mirror positives: "
    f"{HIST_POS:,}"
)

print(
    f"Official Jan-Apr positives: "
    f"{official_pos:,}"
)

print(
    f"Additional official positives: "
    f"{additional_pos:,}"
)

print(
    f"Positive-count ratio "
    f"(official/mirror): "
    f"{positive_ratio:.6f}x"
)

print()

print(
    f"Historical mirror positive rate: "
    f"{hist_pos_rate:.8%}"
)

print(
    f"Official Jan-Apr positive rate: "
    f"{official_pos_rate:.8%}"
)


# ============================================================
# HORIZON BOUNDARY EFFECT
# ============================================================

boundary_extra_pos = (
    horizon_aware[
        "positive_sequences"
    ]
    - primary[
        "positive_sequences"
    ]
)

print("\nRIGHT-EDGE SENSITIVITY")
print("-" * 76)

print(
    f"Closed-period positives: "
    f"{primary['positive_sequences']:,}"
)

print(
    f"Horizon-aware positives: "
    f"{horizon_aware['positive_sequences']:,}"
)

print(
    f"Additional positives attributable "
    f"to Apr30-May6 failure knowledge: "
    f"{boundary_extra_pos:,}"
)


# ============================================================
# SAVE SUMMARY
# ============================================================

rows = [
    [
        "historical_mirror",
        HIST_TOTAL,
        HIST_POS,
        HIST_NEG,
        HIST_POS / HIST_TOTAL,
    ],
    [
        "official_jan1_apr29_closed",
        primary[
            "total_sequences"
        ],
        primary[
            "positive_sequences"
        ],
        primary[
            "negative_sequences"
        ],
        (
            primary[
                "positive_sequences"
            ]
            / primary[
                "total_sequences"
            ]
        ),
    ],
    [
        "official_jan1_apr29_horizon_aware",
        horizon_aware[
            "total_sequences"
        ],
        horizon_aware[
            "positive_sequences"
        ],
        horizon_aware[
            "negative_sequences"
        ],
        (
            horizon_aware[
                "positive_sequences"
            ]
            / horizon_aware[
                "total_sequences"
            ]
        ),
    ],
]

summary = pd.DataFrame(
    rows,
    columns=[
        "dataset_scope",
        "total_sequences",
        "positive_sequences",
        "negative_sequences",
        "positive_rate",
    ],
)

summary.to_csv(
    OUT_SUMMARY,
    index=False,
)

print("\nOutputs:")
print(OUT_SUMMARY)
print(OUT_BOUNDARY)

print(
    "\nE2 SAME-PERIOD OFFICIAL AUDIT COMPLETE"
)
