import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import hashlib

# ============================================================
# CONFIGURATION
# ============================================================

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

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("OFFICIAL BACKBLAZE DRIVE STATS — PROVENANCE AND COMPLETENESS AUDIT")
print("=" * 90)

print(f"\nOfficial root : {OFFICIAL_ROOT}")
print(f"Audit period  : {START_DATE.date()} through {END_DATE.date()}")

# ============================================================
# 1. DISCOVER ALL CSV FILES
# ============================================================

# Backblaze ZIP archives may contain macOS AppleDouble metadata
# under __MACOSX/ with names such as ._2016-01-01.csv.
# These are NOT Drive Stats CSV files and must be excluded.

all_csv_candidates = sorted(OFFICIAL_ROOT.rglob("*.csv"))

excluded_metadata_files = [
    f for f in all_csv_candidates
    if "__MACOSX" in f.parts or f.name.startswith("._")
]

all_csvs = [
    f for f in all_csv_candidates
    if "__MACOSX" not in f.parts
    and not f.name.startswith("._")
]

print("\n" + "=" * 90)
print("FILE DISCOVERY")
print("=" * 90)

print(f"CSV-like files discovered : {len(all_csv_candidates):,}")
print(f"macOS metadata excluded   : {len(excluded_metadata_files):,}")
print(f"Genuine CSV files retained: {len(all_csvs):,}")

if excluded_metadata_files:
    print("\nExample excluded metadata files:")
    for f in excluded_metadata_files[:5]:
        print(" -", f.relative_to(OFFICIAL_ROOT))

if not all_csvs:
    raise FileNotFoundError(
        f"No genuine CSV files were found under:\n{OFFICIAL_ROOT}"
    )

print("\nFirst 10 genuine CSV files:")
for f in all_csvs[:10]:
    print(" -", f.relative_to(OFFICIAL_ROOT))

print("\nLast 10 genuine CSV files:")
for f in all_csvs[-10:]:
    print(" -", f.relative_to(OFFICIAL_ROOT))

# ============================================================
# 2. READ FILES AND RESTRICT TO JAN 1 — APR 29
# ============================================================

required_cols = [
    "date",
    "serial_number",
    "model",
    "capacity_bytes",
    "failure",
]

frames = []
file_audit = []

skipped_outside_period = 0
skipped_invalid = 0

for idx, file in enumerate(all_csvs, start=1):

    try:
        # Read header first because historical Backblaze files
        # may contain different SMART columns.
        header = pd.read_csv(file, nrows=0).columns.tolist()

        missing_required = [
            col for col in required_cols if col not in header
        ]

        if missing_required:
            print(
                f"WARNING: skipping {file.name}; "
                f"missing columns: {missing_required}"
            )
            skipped_invalid += 1
            continue

        df = pd.read_csv(
            file,
            usecols=required_cols,
            low_memory=False,
        )

        df["date"] = pd.to_datetime(
            df["date"],
            errors="coerce"
        )

        df = df.dropna(subset=["date"])

        if df.empty:
            skipped_invalid += 1
            continue

        file_min = df["date"].min()
        file_max = df["date"].max()

        # Keep only target period
        target = df[
            (df["date"] >= START_DATE)
            & (df["date"] <= END_DATE)
        ].copy()

        if target.empty:
            skipped_outside_period += 1
            continue

        frames.append(target)

        file_audit.append({
            "file": str(file.relative_to(OFFICIAL_ROOT)),
            "raw_rows": len(df),
            "selected_rows": len(target),
            "min_date": file_min,
            "max_date": file_max,
            "selected_min_date": target["date"].min(),
            "selected_max_date": target["date"].max(),
            "unique_drives": target["serial_number"].nunique(),
            "failure_rows": int(
                pd.to_numeric(
                    target["failure"],
                    errors="coerce"
                ).fillna(0).sum()
            ),
        })

    except Exception as exc:
        print(f"ERROR reading {file}: {exc}")
        skipped_invalid += 1

    if idx % 25 == 0:
        print(
            f"Processed {idx:,}/{len(all_csvs):,} CSV files..."
        )

if not frames:
    raise RuntimeError(
        "No official records were found inside the requested "
        "2016-01-01 through 2016-04-29 period."
    )

official = pd.concat(
    frames,
    ignore_index=True
)

official["failure"] = pd.to_numeric(
    official["failure"],
    errors="coerce"
).fillna(0).astype(int)

official["serial_number"] = (
    official["serial_number"]
    .astype(str)
    .str.strip()
)

official["model"] = (
    official["model"]
    .astype(str)
    .str.strip()
)

print("\nFiles outside requested period:", skipped_outside_period)
print("Invalid/unreadable files:", skipped_invalid)

# ============================================================
# 3. BASIC TEMPORAL COVERAGE
# ============================================================

print("\n" + "=" * 90)
print("TEMPORAL COVERAGE")
print("=" * 90)

actual_start = official["date"].min()
actual_end = official["date"].max()
unique_dates = official["date"].nunique()

expected_dates = pd.date_range(
    START_DATE,
    END_DATE,
    freq="D"
)

actual_dates = pd.DatetimeIndex(
    sorted(official["date"].dropna().unique())
)

missing_dates = expected_dates.difference(actual_dates)

print("Expected start date :", START_DATE.date())
print("Expected end date   :", END_DATE.date())
print("Actual start date   :", actual_start.date())
print("Actual end date     :", actual_end.date())
print("Expected days       :", len(expected_dates))
print("Unique dates found  :", unique_dates)
print("Missing dates       :", len(missing_dates))

if len(missing_dates):
    print("\nMissing calendar dates:")
    for d in missing_dates:
        print(" -", d.date())
else:
    print("\nNo calendar dates are missing.")

# ============================================================
# 4. RAW POPULATION COUNTS
# ============================================================

print("\n" + "=" * 90)
print("RAW POPULATION COUNTS")
print("=" * 90)

total_rows = len(official)

all_serials = set(
    official["serial_number"]
    .dropna()
    .unique()
)

failed_serials = set(
    official.loc[
        official["failure"] == 1,
        "serial_number"
    ]
    .dropna()
    .unique()
)

nonfailed_serials = all_serials - failed_serials

n_drives = len(all_serials)
n_failed = len(failed_serials)
n_nonfailed = len(nonfailed_serials)

failure_rate = (
    100 * n_failed / n_drives
    if n_drives
    else np.nan
)

ratio = (
    n_nonfailed / n_failed
    if n_failed
    else np.inf
)

print("Total HDD-day records :", f"{total_rows:,}")
print("Unique drives         :", f"{n_drives:,}")
print("Failed drives         :", f"{n_failed:,}")
print("Non-failed drives     :", f"{n_nonfailed:,}")
print("Unique models         :", f"{official['model'].nunique():,}")
print("Failed:non-failed     :", f"1:{ratio:.2f}")
print("Drive failure rate    :", f"{failure_rate:.4f}%")

# ============================================================
# 5. FAILURE LABEL AUDIT
# ============================================================

print("\n" + "=" * 90)
print("FAILURE LABEL AUDIT")
print("=" * 90)

failure_rows = official[
    official["failure"] == 1
].copy()

print("Rows with failure=1            :", f"{len(failure_rows):,}")
print(
    "Unique drives with failure=1   :",
    f"{failure_rows['serial_number'].nunique():,}"
)

failure_counts = (
    failure_rows
    .groupby("serial_number")
    .size()
)

multiple_failure_rows = (
    failure_counts > 1
).sum()

print(
    "Drives with >1 failure row     :",
    f"{multiple_failure_rows:,}"
)

if multiple_failure_rows:
    print("\nDrives having multiple failure=1 rows:")
    print(
        failure_counts[
            failure_counts > 1
        ]
        .sort_values(ascending=False)
        .head(30)
        .to_string()
    )

# ============================================================
# 6. DUPLICATE HDD-DAY AUDIT
# ============================================================

print("\n" + "=" * 90)
print("DUPLICATE HDD-DAY AUDIT")
print("=" * 90)

duplicate_mask = official.duplicated(
    subset=["date", "serial_number"],
    keep=False,
)

duplicate_rows = official[duplicate_mask]

print(
    "Duplicate date+serial rows:",
    f"{len(duplicate_rows):,}"
)

duplicate_pairs = (
    duplicate_rows[
        ["date", "serial_number"]
    ]
    .drop_duplicates()
)

print(
    "Duplicate date+serial pairs:",
    f"{len(duplicate_pairs):,}"
)

# ============================================================
# 7. DAILY COVERAGE
# ============================================================

print("\n" + "=" * 90)
print("DAILY COVERAGE")
print("=" * 90)

daily = (
    official
    .groupby("date")
    .agg(
        rows=("serial_number", "size"),
        unique_drives=("serial_number", "nunique"),
        failure_rows=("failure", "sum"),
    )
    .reset_index()
    .sort_values("date")
)

print(daily.to_string(index=False))

# ============================================================
# 8. MONTHLY COVERAGE
# ============================================================

print("\n" + "=" * 90)
print("MONTHLY COVERAGE")
print("=" * 90)

official["month"] = (
    official["date"]
    .dt.to_period("M")
    .astype(str)
)

monthly_rows = (
    official
    .groupby("month")
    .agg(
        rows=("serial_number", "size"),
        unique_drives=("serial_number", "nunique"),
        failure_rows=("failure", "sum"),
    )
    .reset_index()
)

# Number of drives that fail at least once in each month
monthly_failed_drives = (
    official[
        official["failure"] == 1
    ]
    .groupby("month")["serial_number"]
    .nunique()
    .rename("failed_drives")
    .reset_index()
)

monthly = monthly_rows.merge(
    monthly_failed_drives,
    on="month",
    how="left",
)

monthly["failed_drives"] = (
    monthly["failed_drives"]
    .fillna(0)
    .astype(int)
)

print(monthly.to_string(index=False))

# ============================================================
# 9. MODEL DISTRIBUTION
# ============================================================

print("\n" + "=" * 90)
print("MODEL DISTRIBUTION — TOP 30 BY UNIQUE DRIVES")
print("=" * 90)

model_rows = (
    official
    .groupby("model")
    .agg(
        rows=("serial_number", "size"),
        unique_drives=("serial_number", "nunique"),
        failure_rows=("failure", "sum"),
    )
)

model_failed = (
    official[
        official["failure"] == 1
    ]
    .groupby("model")["serial_number"]
    .nunique()
    .rename("failed_drives")
)

models = (
    model_rows
    .join(model_failed, how="left")
    .fillna({"failed_drives": 0})
)

models["failed_drives"] = (
    models["failed_drives"].astype(int)
)

models = models.sort_values(
    "unique_drives",
    ascending=False
)

print(models.head(30).to_string())

# ============================================================
# 10. CAPACITY DISTRIBUTION
# ============================================================

print("\n" + "=" * 90)
print("CAPACITY DISTRIBUTION — TOP 20")
print("=" * 90)

capacity = (
    official
    .groupby("capacity_bytes")
    .agg(
        rows=("serial_number", "size"),
        unique_drives=("serial_number", "nunique"),
    )
    .sort_values(
        "unique_drives",
        ascending=False
    )
)

print(capacity.head(20).to_string())

# ============================================================
# 11. DRIVE OBSERVATION-LENGTH AUDIT
# ============================================================

print("\n" + "=" * 90)
print("DRIVE OBSERVATION LENGTH")
print("=" * 90)

drive_days = (
    official
    .groupby("serial_number")["date"]
    .nunique()
)

print("Minimum days/drive :", int(drive_days.min()))
print("Median days/drive  :", float(drive_days.median()))
print("Mean days/drive    :", f"{drive_days.mean():.2f}")
print("Maximum days/drive :", int(drive_days.max()))

for threshold in [1, 7, 14, 21, 30, 60, 90, 120]:
    count = int((drive_days >= threshold).sum())
    print(
        f"Drives with >= {threshold:3d} days:",
        f"{count:,}"
    )

# ============================================================
# 12. DATE-FILE INTEGRITY
# ============================================================

print("\n" + "=" * 90)
print("FILE-LEVEL AUDIT")
print("=" * 90)

file_audit_df = pd.DataFrame(file_audit)

if not file_audit_df.empty:
    print(
        file_audit_df[
            [
                "file",
                "selected_rows",
                "selected_min_date",
                "selected_max_date",
                "unique_drives",
                "failure_rows",
            ]
        ].to_string(index=False)
    )

# ============================================================
# 13. SAVE AUDIT TABLES
# ============================================================

daily.to_csv(
    RESULTS_DIR / "official_daily_coverage.csv",
    index=False
)

monthly.to_csv(
    RESULTS_DIR / "official_monthly_coverage.csv",
    index=False
)

models.to_csv(
    RESULTS_DIR / "official_model_distribution.csv"
)

capacity.to_csv(
    RESULTS_DIR / "official_capacity_distribution.csv"
)

file_audit_df.to_csv(
    RESULTS_DIR / "official_file_audit.csv",
    index=False
)

failure_rows[
    [
        "date",
        "serial_number",
        "model",
        "capacity_bytes",
        "failure",
    ]
].to_csv(
    RESULTS_DIR / "official_failure_rows.csv",
    index=False
)

pd.DataFrame({
    "serial_number": drive_days.index,
    "observed_days": drive_days.values,
}).to_csv(
    RESULTS_DIR / "official_drive_observation_days.csv",
    index=False
)

# ============================================================
# 14. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame(
    [
        ["period_start", str(actual_start.date())],
        ["period_end", str(actual_end.date())],
        ["csv_like_files_discovered", len(all_csv_candidates)],
        ["macos_metadata_excluded", len(excluded_metadata_files)],
        ["genuine_csv_files_retained", len(all_csvs)],
        ["calendar_days_expected", len(expected_dates)],
        ["calendar_days_found", unique_dates],
        ["missing_calendar_days", len(missing_dates)],
        ["hdd_day_records", total_rows],
        ["unique_drives", n_drives],
        ["failed_drives", n_failed],
        ["nonfailed_drives", n_nonfailed],
        ["unique_models", official["model"].nunique()],
        ["failure_rate_percent", failure_rate],
        ["failed_to_nonfailed_ratio", f"1:{ratio:.2f}"],
        ["failure_rows", len(failure_rows)],
        [
            "duplicate_date_serial_rows",
            len(duplicate_rows)
        ],
    ],
    columns=["metric", "value"],
)

summary.to_csv(
    RESULTS_DIR / "official_summary.csv",
    index=False
)

print("\n" + "=" * 90)
print("FINAL OFFICIAL BACKBLAZE SUMMARY")
print("=" * 90)

print(summary.to_string(index=False))

print("\nSaved results to:")
print(RESULTS_DIR)

print("\nOFFICIAL BACKBLAZE AUDIT COMPLETE")

