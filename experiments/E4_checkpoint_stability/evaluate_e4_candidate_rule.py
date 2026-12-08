from pathlib import Path
import json
import pandas as pd
import numpy as np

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

rows = []

print("=" * 78)
print("E4 GATE 5 — VALIDATION-ONLY CANDIDATE RULE AUDIT")
print("=" * 78)

for arch, path in FILES.items():

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    for run in obj["runs"]:

        seed = int(run["seed"])

        hist = pd.DataFrame(run["history"]).sort_values("epoch")

        epochs = hist["epoch"].astype(int).to_numpy()
        vals = hist["val_pr_auc"].astype(float).to_numpy()

        # Historical rule: single maximum validation PR-AUC.
        old_idx = int(np.argmax(vals))
        old_epoch = int(epochs[old_idx])
        old_score = float(vals[old_idx])

        # Candidate rule:
        # complete trailing 3-epoch mean, eligible from epoch 3 onward.
        rolling = (
            pd.Series(vals)
            .rolling(window=3, min_periods=3)
            .mean()
            .to_numpy()
        )

        eligible = np.where(~np.isnan(rolling))[0]

        if len(eligible) == 0:
            raise RuntimeError(
                f"{arch} seed {seed}: fewer than 3 epochs."
            )

        candidate_local = int(
            eligible[np.argmax(rolling[eligible])]
        )

        new_epoch = int(epochs[candidate_local])
        new_score = float(rolling[candidate_local])
        new_epoch_raw_val = float(vals[candidate_local])

        # Local stability diagnostics around the OLD selected epoch.
        old_left = max(0, old_idx - 1)
        old_right = min(len(vals), old_idx + 2)

        old_local_vals = vals[old_left:old_right]

        # Local stability diagnostics around NEW selected epoch.
        new_window_vals = vals[
            candidate_local - 2:
            candidate_local + 1
        ]

        rows.append({
            "architecture": arch,
            "seed": seed,

            "historical_epoch": old_epoch,
            "historical_best_val_prauc": old_score,

            "rolling3_epoch": new_epoch,
            "rolling3_mean_val_prauc": new_score,
            "rolling3_epoch_raw_val_prauc": new_epoch_raw_val,

            "epoch_changed": old_epoch != new_epoch,

            "historical_local_sd": (
                float(np.std(old_local_vals, ddof=1))
                if len(old_local_vals) > 1 else np.nan
            ),

            "rolling3_window_sd": (
                float(np.std(new_window_vals, ddof=1))
                if len(new_window_vals) > 1 else np.nan
            ),
        })


df = pd.DataFrame(rows).sort_values(
    ["architecture", "seed"]
).reset_index(drop=True)

if len(df) != 20:
    raise RuntimeError(
        f"Expected 20 rows; found {len(df)}"
    )

df.to_csv(
    "candidate_rule_validation_audit.csv",
    index=False,
    float_format="%.15g",
)

print("\nPER-SEED COMPARISON")
print("-" * 78)

print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.8f}",
    )
)

print("\n" + "=" * 78)
print("SUMMARY")
print("=" * 78)

for arch in ["lstm", "transformer"]:

    d = df[df["architecture"] == arch]

    changed = int(d["epoch_changed"].sum())

    print(f"\n{arch.upper()}")
    print(f"  runs                         = {len(d)}")
    print(f"  checkpoint epoch changed     = {changed}/10")
    print(
        "  historical median epoch      =",
        f"{d['historical_epoch'].median():.1f}"
    )
    print(
        "  rolling-3 median epoch        =",
        f"{d['rolling3_epoch'].median():.1f}"
    )
    print(
        "  mean historical local SD      =",
        f"{d['historical_local_sd'].mean():.8f}"
    )
    print(
        "  mean rolling-3 window SD       =",
        f"{d['rolling3_window_sd'].mean():.8f}"
    )

print("\n" + "=" * 78)
print("IMPORTANT")
print("=" * 78)

print("""
This audit uses VALIDATION HISTORY ONLY.

It does NOT evaluate whether the rolling-3 rule gives higher historical
test PR-AUC. Historical alternative checkpoints were not persisted, so
that question cannot be answered from the retained artifacts.

The purpose is only to determine whether the candidate rule behaves
sensibly and reduces dependence on isolated single-epoch validation peaks.

No replacement rule is frozen by this script.
""")

print("=" * 78)
print("E4 GATE 5 COMPLETE")
print("=" * 78)
