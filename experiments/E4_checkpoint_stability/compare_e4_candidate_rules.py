from pathlib import Path
import json
import numpy as np
import pandas as pd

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
print("E4 GATE 6 — VALIDATION-ONLY CANDIDATE-RULE SENSITIVITY")
print("=" * 78)

for arch, path in FILES.items():

    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    for run in obj["runs"]:

        seed = int(run["seed"])

        hist = (
            pd.DataFrame(run["history"])
            .sort_values("epoch")
            .reset_index(drop=True)
        )

        epochs = hist["epoch"].astype(int).to_numpy()
        vals = hist["val_pr_auc"].astype(float).to_numpy()

        # --------------------------------------------------------
        # A — historical single-epoch maximum
        # --------------------------------------------------------

        idx_a = int(np.argmax(vals))

        # --------------------------------------------------------
        # B — trailing rolling-3, partial windows allowed
        #
        # epoch 1: mean(epoch1)
        # epoch 2: mean(epoch1, epoch2)
        # epoch >=3: mean(last 3 epochs)
        # --------------------------------------------------------

        score_b = (
            pd.Series(vals)
            .rolling(window=3, min_periods=1)
            .mean()
            .to_numpy()
        )

        idx_b = int(np.argmax(score_b))

        # --------------------------------------------------------
        # C — trailing rolling-3, complete windows only
        # --------------------------------------------------------

        score_c = (
            pd.Series(vals)
            .rolling(window=3, min_periods=3)
            .mean()
            .to_numpy()
        )

        eligible_c = np.where(~np.isnan(score_c))[0]

        if len(eligible_c) == 0:
            raise RuntimeError(
                f"{arch} seed {seed}: fewer than 3 epochs"
            )

        idx_c = int(
            eligible_c[
                np.argmax(score_c[eligible_c])
            ]
        )

        # --------------------------------------------------------
        # D — local centered smoothing
        #
        # Interior epoch:
        # mean(previous, current, next)
        #
        # Boundaries:
        # available adjacent epochs only.
        #
        # NOTE:
        # This is diagnostic only because it requires the next
        # epoch and therefore is not naturally compatible with
        # online early stopping.
        # --------------------------------------------------------

        score_d = np.empty(len(vals), dtype=float)

        for i in range(len(vals)):
            left = max(0, i - 1)
            right = min(len(vals), i + 2)

            score_d[i] = float(
                np.mean(vals[left:right])
            )

        idx_d = int(np.argmax(score_d))

        rows.append({
            "architecture": arch,
            "seed": seed,

            "n_epochs": len(vals),

            "A_single_epoch": int(epochs[idx_a]),
            "A_score": float(vals[idx_a]),

            "B_trailing3_partial_epoch": int(epochs[idx_b]),
            "B_score": float(score_b[idx_b]),
            "B_raw_val": float(vals[idx_b]),

            "C_trailing3_complete_epoch": int(epochs[idx_c]),
            "C_score": float(score_c[idx_c]),
            "C_raw_val": float(vals[idx_c]),

            "D_centered3_epoch": int(epochs[idx_d]),
            "D_score": float(score_d[idx_d]),
            "D_raw_val": float(vals[idx_d]),

            "B_changed_from_A": int(idx_b != idx_a),
            "C_changed_from_A": int(idx_c != idx_a),
            "D_changed_from_A": int(idx_d != idx_a),

            "B_early_epoch": int(epochs[idx_b] < 3),
            "C_early_epoch": int(epochs[idx_c] < 3),
            "D_early_epoch": int(epochs[idx_d] < 3),
        })


df = pd.DataFrame(rows).sort_values(
    ["architecture", "seed"]
).reset_index(drop=True)

if len(df) != 20:
    raise RuntimeError(
        f"Expected 20 rows; found {len(df)}"
    )

df.to_csv(
    "candidate_rule_sensitivity.csv",
    index=False,
    float_format="%.15g",
)


print("\nPER-SEED RESULTS")
print("-" * 78)

cols = [
    "architecture",
    "seed",
    "n_epochs",
    "A_single_epoch",
    "B_trailing3_partial_epoch",
    "C_trailing3_complete_epoch",
    "D_centered3_epoch",
]

print(
    df[cols].to_string(index=False)
)


print("\n" + "=" * 78)
print("SUMMARY")
print("=" * 78)

for arch in ["lstm", "transformer"]:

    d = df[df["architecture"] == arch]

    print(f"\n{arch.upper()}")

    print(
        "  B changed from historical:",
        f"{d['B_changed_from_A'].sum()}/10"
    )

    print(
        "  C changed from historical:",
        f"{d['C_changed_from_A'].sum()}/10"
    )

    print(
        "  D changed from historical:",
        f"{d['D_changed_from_A'].sum()}/10"
    )

    print(
        "  B selected epoch <3:",
        f"{d['B_early_epoch'].sum()}/10"
    )

    print(
        "  C selected epoch <3:",
        f"{d['C_early_epoch'].sum()}/10"
    )

    print(
        "  D selected epoch <3:",
        f"{d['D_early_epoch'].sum()}/10"
    )

    print(
        "  median selected epoch A/B/C/D:",
        f"{d['A_single_epoch'].median():.1f} /",
        f"{d['B_trailing3_partial_epoch'].median():.1f} /",
        f"{d['C_trailing3_complete_epoch'].median():.1f} /",
        f"{d['D_centered3_epoch'].median():.1f}"
    )


print("\n" + "=" * 78)
print("PAIRWISE AGREEMENT")
print("=" * 78)

pairs = [
    (
        "B",
        "C",
        "B_trailing3_partial_epoch",
        "C_trailing3_complete_epoch",
    ),
    (
        "B",
        "D",
        "B_trailing3_partial_epoch",
        "D_centered3_epoch",
    ),
    (
        "C",
        "D",
        "C_trailing3_complete_epoch",
        "D_centered3_epoch",
    ),
]

for arch in ["lstm", "transformer"]:

    d = df[df["architecture"] == arch]

    print(f"\n{arch.upper()}")

    for a, b, ca, cb in pairs:

        agree = int(
            (d[ca] == d[cb]).sum()
        )

        print(
            f"  {a} vs {b}: {agree}/10 same epoch"
        )


print("\n" + "=" * 78)
print("IMPORTANT INTERPRETATION BOUNDARY")
print("=" * 78)

print("""
This is a VALIDATION-ONLY sensitivity analysis.

Historical test PR-AUC is deliberately NOT used to rank candidate rules.

Therefore this analysis cannot establish that B, C, or D improves
generalisation relative to the historical rule.

Its purpose is to expose behavioural consequences of plausible smoothing
definitions before one rule is prospectively frozen for subsequent
corrected experiments.

Rule D is diagnostic only because centered smoothing requires future-epoch
information and is less natural for prospective early stopping.
""")

print("=" * 78)
print("E4 GATE 6 COMPLETE")
print("No replacement rule frozen.")
print("=" * 78)
