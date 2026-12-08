import pandas as pd
import hashlib
from pathlib import Path

FILE = Path(
    "/home/ndennis/.cache/kagglehub/datasets/"
    "backblaze/hard-drive-test-data/versions/1/harddrive.csv"
)

print("=" * 80)
print("BACKBLAZE KAGGLE MIRROR — PROVENANCE AUDIT")
print("=" * 80)

print("\nFILE")
print("Path:", FILE)
print("Size bytes:", FILE.stat().st_size)

# File fingerprint
sha256 = hashlib.sha256()
with open(FILE, "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        sha256.update(chunk)

print("SHA256:", sha256.hexdigest())

# Only load columns required for provenance/count audit
df = pd.read_csv(
    FILE,
    usecols=[
        "date",
        "serial_number",
        "model",
        "capacity_bytes",
        "failure",
    ],
    low_memory=False,
)

df["date"] = pd.to_datetime(df["date"])

print("\n" + "=" * 80)
print("TEMPORAL COVERAGE")
print("=" * 80)

print("Start date:", df["date"].min())
print("End date:", df["date"].max())
print("Unique dates:", df["date"].nunique())

expected = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
actual = pd.DatetimeIndex(sorted(df["date"].dropna().unique()))
missing_dates = expected.difference(actual)

print("Expected calendar days:", len(expected))
print("Missing calendar days:", len(missing_dates))

if len(missing_dates):
    print("Missing dates:")
    for d in missing_dates:
        print(" ", d.date())

print("\n" + "=" * 80)
print("RAW COUNTS")
print("=" * 80)

print("HDD-day rows:", f"{len(df):,}")
print("Unique drives:", f"{df['serial_number'].nunique():,}")
print("Unique models:", f"{df['model'].nunique():,}")

# Drives ever marked failure=1
failed_serials = set(
    df.loc[df["failure"] == 1, "serial_number"].dropna().unique()
)

all_serials = set(df["serial_number"].dropna().unique())

failed_drives = len(failed_serials)
nonfailed_drives = len(all_serials - failed_serials)

print("Failed drives:", f"{failed_drives:,}")
print("Non-failed drives:", f"{nonfailed_drives:,}")

ratio = nonfailed_drives / failed_drives if failed_drives else float("inf")
rate = failed_drives / len(all_serials) * 100

print("Failed:non-failed ratio:", f"1:{ratio:.2f}")
print("Drive-level failure rate:", f"{rate:.4f}%")

print("\n" + "=" * 80)
print("FAILURE-ROW AUDIT")
print("=" * 80)

failure_rows = df[df["failure"] == 1]

print("Rows with failure=1:", f"{len(failure_rows):,}")
print(
    "Unique serials with failure=1:",
    f"{failure_rows['serial_number'].nunique():,}"
)

multiple_failure_rows = (
    failure_rows.groupby("serial_number")
    .size()
    .sort_values(ascending=False)
)

print(
    "Drives with >1 failure row:",
    f"{(multiple_failure_rows > 1).sum():,}"
)

print("\n" + "=" * 80)
print("DAILY COVERAGE")
print("=" * 80)

daily = (
    df.groupby("date")
    .agg(
        rows=("serial_number", "size"),
        drives=("serial_number", "nunique"),
        failures=("failure", "sum"),
    )
    .reset_index()
)

print(daily.to_string(index=False))

print("\n" + "=" * 80)
print("MONTHLY COVERAGE")
print("=" * 80)

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly = (
    df.groupby("month")
    .agg(
        rows=("serial_number", "size"),
        unique_drives=("serial_number", "nunique"),
        failure_rows=("failure", "sum"),
    )
    .reset_index()
)

print(monthly.to_string(index=False))

print("\n" + "=" * 80)
print("MODEL DISTRIBUTION — TOP 30")
print("=" * 80)

models = (
    df.groupby("model")
    .agg(
        rows=("serial_number", "size"),
        unique_drives=("serial_number", "nunique"),
        failure_rows=("failure", "sum"),
    )
    .sort_values("unique_drives", ascending=False)
)

print(models.head(30).to_string())

# Save evidence tables
out = Path("results")
out.mkdir(exist_ok=True)

daily.to_csv(out / "kaggle_daily_coverage.csv", index=False)
monthly.to_csv(out / "kaggle_monthly_coverage.csv", index=False)
models.to_csv(out / "kaggle_model_distribution.csv")

print("\nSaved audit tables to:", out.resolve())
print("\nAUDIT COMPLETE")
