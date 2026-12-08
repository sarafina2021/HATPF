from pathlib import Path
import json
import math
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


ROOT = Path(".")

FILES = {
    "lstm": Path(
        "../10runs_backblaze_specialized_lstm/"
        "rq3_backblaze_lstm_results_10seeds/"
        "specialized_lstm_backblaze.json"
    ),
    "transformer": Path(
        "../10runs_homogeneous_backblaze/"
        "rq3_results_10seeds/"
        "homogeneous_transformer_backblaze.json"
    ),
}

EXPECTED_SEEDS = list(range(42, 52))
TOL = 1e-12


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def reconstruct_best_epoch(run):

    best = float(run["best_val_pr_auc"])

    matches = []

    for h in run["history"]:

        epoch = int(h["epoch"])
        val = float(h["val_pr_auc"])

        if math.isclose(
            val,
            best,
            rel_tol=0.0,
            abs_tol=TOL,
        ):
            matches.append(epoch)

    if len(matches) != 1:
        raise RuntimeError(
            f"Seed {run['seed']}: expected exactly one "
            f"history epoch matching best_val_pr_auc={best}; "
            f"found {matches}"
        )

    return matches[0]


rows = []

print("=" * 78)
print("E4 GATE 3 — CHECKPOINT-SELECTION STABILITY")
print("=" * 78)

for architecture, path in FILES.items():

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    runs = obj["runs"]

    if len(runs) != 10:
        raise RuntimeError(
            f"{architecture}: expected 10 runs; "
            f"found {len(runs)}"
        )

    seeds = sorted(int(r["seed"]) for r in runs)

    if seeds != EXPECTED_SEEDS:
        raise RuntimeError(
            f"{architecture}: unexpected seeds {seeds}"
        )

    for run in runs:

        seed = int(run["seed"])
        best_val = float(run["best_val_pr_auc"])

        tm = run["test_metrics"]

        test_pr = float(tm["pr_auc"])
        test_roc = float(tm["roc_auc"])

        epoch_selected = reconstruct_best_epoch(run)

        rows.append(
            {
                "architecture": architecture,
                "seed": seed,
                "best_val_prauc": best_val,
                "epoch_selected": epoch_selected,
                "test_prauc": test_pr,
                "test_rocauc": test_roc,
            }
        )


df = pd.DataFrame(rows)

df = df.sort_values(
    ["architecture", "seed"]
).reset_index(drop=True)


# ------------------------------------------------------------
# Integrity checks
# ------------------------------------------------------------

if len(df) != 20:
    raise RuntimeError(
        f"Expected 20 rows; found {len(df)}"
    )

if df.duplicated(
    ["architecture", "seed"]
).any():
    raise RuntimeError(
        "Duplicate architecture/seed rows detected."
    )

counts = df["architecture"].value_counts().to_dict()

if counts.get("lstm", 0) != 10:
    raise RuntimeError("Expected 10 LSTM rows.")

if counts.get("transformer", 0) != 10:
    raise RuntimeError("Expected 10 Transformer rows.")


# ------------------------------------------------------------
# Save requested E4 table
# ------------------------------------------------------------

out_csv = ROOT / "selection_stability.csv"

df.to_csv(
    out_csv,
    index=False,
    float_format="%.15g",
)


# ------------------------------------------------------------
# Correlations
# ------------------------------------------------------------

corr_rows = []

for architecture in ["lstm", "transformer"]:

    d = (
        df[df["architecture"] == architecture]
        .sort_values("seed")
        .copy()
    )

    x = d["best_val_prauc"].to_numpy()
    y = d["test_prauc"].to_numpy()

    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)

    corr_rows.append(
        {
            "architecture": architecture,
            "n": len(d),
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "spearman_rho": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
        }
    )


corr_df = pd.DataFrame(corr_rows)

corr_csv = ROOT / "selection_stability_correlations.csv"

corr_df.to_csv(
    corr_csv,
    index=False,
    float_format="%.15g",
)


# ------------------------------------------------------------
# Seed 48 audit
# ------------------------------------------------------------

seed48 = (
    df[df["seed"] == 48]
    .sort_values("architecture")
    .copy()
)

if len(seed48) != 2:
    raise RuntimeError(
        f"Expected two seed-48 rows; found {len(seed48)}"
    )


# ------------------------------------------------------------
# Human-readable audit
# ------------------------------------------------------------

print("\nSELECTION STABILITY TABLE")
print("-" * 78)

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}",
    )
)

print("\n" + "=" * 78)
print("VALIDATION PR-AUC ↔ TEST PR-AUC CORRELATION")
print("=" * 78)

for _, r in corr_df.iterrows():

    print(f"\n{r['architecture'].upper()}")
    print(f"  n             = {int(r['n'])}")
    print(f"  Pearson r     = {r['pearson_r']:.8f}")
    print(f"  Pearson p     = {r['pearson_p']:.8f}")
    print(f"  Spearman rho  = {r['spearman_rho']:.8f}")
    print(f"  Spearman p    = {r['spearman_p']:.8f}")


print("\n" + "=" * 78)
print("SEED 48 AUDIT")
print("=" * 78)

print(
    seed48.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}",
    )
)


# ------------------------------------------------------------
# Range / variability diagnostics
# ------------------------------------------------------------

print("\n" + "=" * 78)
print("RANGE DIAGNOSTICS")
print("=" * 78)

for architecture in ["lstm", "transformer"]:

    d = df[df["architecture"] == architecture]

    print(f"\n{architecture.upper()}")

    print(
        "  validation PR-AUC:",
        f"min={d['best_val_prauc'].min():.8f}",
        f"max={d['best_val_prauc'].max():.8f}",
        f"mean={d['best_val_prauc'].mean():.8f}",
        f"sd={d['best_val_prauc'].std(ddof=1):.8f}",
    )

    print(
        "  test PR-AUC:      ",
        f"min={d['test_prauc'].min():.8f}",
        f"max={d['test_prauc'].max():.8f}",
        f"mean={d['test_prauc'].mean():.8f}",
        f"sd={d['test_prauc'].std(ddof=1):.8f}",
    )

    print(
        "  selected epoch:   ",
        f"min={d['epoch_selected'].min()}",
        f"max={d['epoch_selected'].max()}",
        f"median={d['epoch_selected'].median():.1f}",
    )


# ------------------------------------------------------------
# Hashes
# ------------------------------------------------------------

print("\n" + "=" * 78)
print("OUTPUT FILES")
print("=" * 78)

for path in [
    out_csv,
    corr_csv,
    Path(__file__),
]:
    print(
        f"{sha256(path)}  {path}"
    )

print("\nE4 GATE 3 COMPUTATION: COMPLETE")
print("No replacement checkpoint rule has been selected.")
print("No new training was performed.")
