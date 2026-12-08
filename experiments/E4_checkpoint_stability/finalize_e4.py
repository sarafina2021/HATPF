from pathlib import Path
import pandas as pd
import hashlib
import zipfile

ROOT = Path(".")
STUDENT = "Matias_REDACTED"
DATE = "20260904"

REQUIRED = [
    Path("selection_stability.csv"),
    Path("selection_stability_correlations.csv"),
    Path("selection_stability_scatter.png"),
    Path("E4_checkpoint_rule_freeze.txt"),
]

EXPECTED_FREEZE_SHA = (
    "85169bd31c7346ac04972871dbb27589"
    "f44c1b29d11ae126a90b307f3e2e169d"
)

EXPECTED_PLOT_SHA = (
    "c3a4ae6736630443182db7daaa6a7b789"
    "73bf4c5a78c6f50644d03ab53dbffdd"
)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)
    return h.hexdigest()


print("=" * 78)
print("E4 FINALIZATION")
print("=" * 78)

for p in REQUIRED:
    if not p.exists():
        raise FileNotFoundError(p)


# ------------------------------------------------------------------
# Validate stability table
# ------------------------------------------------------------------

df = pd.read_csv("selection_stability.csv")

expected_cols = [
    "architecture",
    "seed",
    "best_val_prauc",
    "epoch_selected",
    "test_prauc",
    "test_rocauc",
]

if list(df.columns) != expected_cols:
    raise RuntimeError(
        f"Unexpected selection_stability columns: {list(df.columns)}"
    )

if len(df) != 20:
    raise RuntimeError(
        f"Expected 20 stability rows, found {len(df)}"
    )

for arch in ["lstm", "transformer"]:

    d = df[df["architecture"] == arch]

    seeds = sorted(d["seed"].astype(int).tolist())

    if seeds != list(range(42, 52)):
        raise RuntimeError(
            f"{arch}: unexpected seeds {seeds}"
        )


# ------------------------------------------------------------------
# Validate correlations
# ------------------------------------------------------------------

corr = pd.read_csv(
    "selection_stability_correlations.csv"
)

if len(corr) != 2:
    raise RuntimeError(
        f"Expected 2 correlation rows, found {len(corr)}"
    )

values = {
    r["architecture"]: r
    for _, r in corr.iterrows()
}

lstm = values["lstm"]
tr = values["transformer"]

checks = [
    (
        abs(float(lstm["pearson_r"]) - 0.09246554)
        < 1e-7,
        "LSTM Pearson"
    ),
    (
        abs(float(lstm["spearman_rho"]) - 0.34545455)
        < 1e-7,
        "LSTM Spearman"
    ),
    (
        abs(float(tr["pearson_r"]) - (-0.13235791))
        < 1e-7,
        "Transformer Pearson"
    ),
    (
        abs(float(tr["spearman_rho"]) - (-0.13939394))
        < 1e-7,
        "Transformer Spearman"
    ),
]

for ok, label in checks:
    if not ok:
        raise RuntimeError(
            f"Correlation verification failed: {label}"
        )


# ------------------------------------------------------------------
# Validate seed 48
# ------------------------------------------------------------------

s48 = (
    df[df["seed"] == 48]
    .set_index("architecture")
)

if abs(
    float(s48.loc["lstm", "best_val_prauc"])
    - 0.04360339
) > 1e-7:
    raise RuntimeError("LSTM seed48 val mismatch")

if abs(
    float(s48.loc["lstm", "test_prauc"])
    - 0.14774212
) > 1e-7:
    raise RuntimeError("LSTM seed48 test mismatch")

if abs(
    float(s48.loc["transformer", "best_val_prauc"])
    - 0.04915012
) > 1e-7:
    raise RuntimeError("Transformer seed48 val mismatch")

if abs(
    float(s48.loc["transformer", "test_prauc"])
    - 0.00364961
) > 1e-7:
    raise RuntimeError("Transformer seed48 test mismatch")


# ------------------------------------------------------------------
# Validate frozen artifacts
# ------------------------------------------------------------------

freeze_sha = sha256(
    Path("E4_checkpoint_rule_freeze.txt")
)

plot_sha = sha256(
    Path("selection_stability_scatter.png")
)

if freeze_sha != EXPECTED_FREEZE_SHA:
    raise RuntimeError(
        "Frozen checkpoint-rule hash changed."
    )

if plot_sha != EXPECTED_PLOT_SHA:
    raise RuntimeError(
        "Scatter-plot hash changed."
    )


# ------------------------------------------------------------------
# Generate report
# ------------------------------------------------------------------

report = """# E4 — Checkpoint-Selection Stability

## Objective

E4 evaluates whether the historical Backblaze checkpoint-selection
procedure—selecting the epoch with the highest validation PR-AUC—showed
a stable relationship between validation quality and subsequent test
quality across stochastic training seeds.

The analysis covers seeds 42–51 for both the specialized LSTM and the
homogeneous Transformer.

## Historical checkpoint rule

For each historical run, the stored `best_val_pr_auc` was matched to the
epoch-level validation history to reconstruct the selected epoch.

Each architecture contained exactly 10 runs with seeds 42–51.

The historical result artifacts contained:

- epoch-level validation histories;
- stored best validation PR-AUC;
- final test PR-AUC and ROC-AUC for the selected checkpoint.

They did not contain:

- per-epoch test metrics; or
- persisted model/checkpoint files.

Consequently, alternative historical checkpoints cannot be evaluated
retrospectively from the retained artifacts alone.

## Validation-to-test stability

Across the 10 historical LSTM runs:

- Pearson r = 0.09246554, p = 0.79945214;
- Spearman rho = 0.34545455, p = 0.32822651.

Across the 10 historical Transformer runs:

- Pearson r = -0.13235791, p = 0.71548619;
- Spearman rho = -0.13939394, p = 0.70093188.

With only 10 runs per architecture, these tests have limited statistical
power. The non-significant p-values are therefore not interpreted as
evidence that no relationship exists.

Instead, the historical runs provide insufficient evidence of a reliable
positive validation-to-test association under the single-best-validation-
PR-AUC checkpoint rule.

The Transformer results are particularly unstable: the observed
relationship is slightly negative under both Pearson and Spearman
correlation.

## Seed 48 diagnostic

Seed 48 reproduces the specific instability identified during supervision.

Specialized LSTM:

- best validation PR-AUC = 0.04360339;
- selected epoch = 9;
- test PR-AUC = 0.14774212.

Homogeneous Transformer:

- best validation PR-AUC = 0.04915012;
- selected epoch = 5;
- test PR-AUC = 0.00364961.

Thus, a comparatively plausible validation score did not guarantee
comparable test ranking performance for the historical Transformer.

Seed 48 is explicitly labelled in the accompanying scatter plot.

## Interpretation

E4 does not establish that PR-AUC itself is an inappropriate validation
metric. PR-AUC remains appropriate for the highly imbalanced failure-
prediction setting.

The result instead identifies instability in selecting a checkpoint from
a single maximum epoch-level validation PR-AUC observation.

The historical artifacts are insufficient to determine retrospectively
which alternative checkpoint would have generalized better because
per-epoch test metrics and historical checkpoints were not retained.

Historical test performance was deliberately not used to rank replacement
checkpoint rules. This prevents the historical test set from becoming an
implicit model-selection set.

## Validation-only candidate-rule sensitivity

Plausible smoothing rules were inspected using validation histories only.

The selected prospective rule is the trailing three-epoch mean validation
PR-AUC with partial initial windows:

S_e = mean(PR-AUC_val,j), for j = max(1,e-2), ..., e.

Therefore:

- epoch 1 uses epoch 1 alone;
- epoch 2 uses the mean of epochs 1–2;
- epoch 3 onward uses the trailing three-epoch mean.

This rule was preferred because it:

1. remains causal;
2. is architecture-neutral;
3. reduces reliance on isolated epoch-level validation peaks;
4. does not arbitrarily exclude legitimate convergence at epochs 1–2;
5. does not require future-epoch information.

Historical test PR-AUC was not used to choose among candidate smoothing
definitions.

## Prospective rule for E5 onward

The replacement checkpoint rule was frozen before E5 experimentation.

Checkpoint selection:

e* = argmax_e S_e

Improvement is recognized only when:

S_e > best_S + 1e-6.

For differences within 1e-6, the earlier checkpoint is retained.

Early-stopping patience is evaluated using the same smoothed score S_e.

The exact selected model state must be retained or persisted.

Threshold optimization remains separate from checkpoint selection.

Test data must not participate in checkpoint selection, early stopping,
threshold selection, or any training decision.

The identical procedure must be applied to the specialized LSTM and
homogeneous Transformer.

Frozen rule SHA256:

85169bd31c7346ac04972871dbb27589f44c1b29d11ae126a90b307f3e2e169d

## Claim boundary

E4 establishes that the historical single-epoch checkpoint-selection
procedure did not demonstrate reliable validation-to-test stability across
the retained 10-seed experiment.

E4 does not establish that the prospective trailing-three-epoch rule
improves test PR-AUC. Its generalization behavior must be evaluated
prospectively under the corrected E5 protocol.

This distinction prevents retrospective optimization against historical
test outcomes.

## E4 status

Historical stability diagnosis: COMPLETE.

Prospective replacement rule: FROZEN BEFORE E5.

E5 test data: NOT USED in E4.

No new model training was performed for E4.
"""

report_path = Path("E4_report.md")
report_path.write_text(
    report,
    encoding="utf-8"
)


# ------------------------------------------------------------------
# Cover note
# ------------------------------------------------------------------

cover = """E4 CHECKPOINT-SELECTION STABILITY — COVER NOTE

Student: Matias
Student ID: REDACTED

Primary deliverables
--------------------
1. selection_stability.csv
   Historical validation/test stability table for both architectures,
   seeds 42–51.

2. selection_stability_scatter.png
   Validation PR-AUC versus test PR-AUC scatter plot with seed labels
   and explicit seed-48 identification.

3. E4_report.md
   Interpretation, methodological boundary, and prospective rule.

4. E4_checkpoint_rule_freeze.txt
   Frozen checkpoint-selection procedure to be inherited unchanged by
   corrected Backblaze experiments beginning with E5.

Supporting deliverable
----------------------
5. selection_stability_correlations.csv
   Pearson and Spearman correlation results.

Definition of Done
------------------
- 10 historical seeds per architecture verified.
- Historical selected epoch reconstructed from validation history.
- Pearson/Spearman relationship reported.
- Seed 48 explicitly audited.
- Historical checkpoint-artifact limitation documented.
- Historical test outcomes not used to optimize replacement rule.
- Prospective checkpoint rule frozen before E5.
- No new model training performed for E4.
"""

cover_path = Path("E4_Cover_Note.txt")
cover_path.write_text(
    cover,
    encoding="utf-8"
)


# ------------------------------------------------------------------
# Manifest
# ------------------------------------------------------------------

submission_files = [
    Path("selection_stability.csv"),
    Path("selection_stability_correlations.csv"),
    Path("selection_stability_scatter.png"),
    Path("E4_checkpoint_rule_freeze.txt"),
    Path("E4_report.md"),
    Path("E4_Cover_Note.txt"),
]

manifest_path = Path("E4_submission_sha256.txt")

manifest_text = "\n".join(
    f"{sha256(p)}  {p.name}"
    for p in submission_files
) + "\n"

manifest_path.write_text(
    manifest_text,
    encoding="utf-8"
)

submission_files.append(manifest_path)


# ------------------------------------------------------------------
# Package
# ------------------------------------------------------------------

zip_path = Path(
    f"{STUDENT}_E4_{DATE}.zip"
)

with zipfile.ZipFile(
    zip_path,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for p in submission_files:
        z.write(
            p,
            arcname=f"E4_submission/{p.name}"
        )


# ------------------------------------------------------------------
# ZIP integrity
# ------------------------------------------------------------------

with zipfile.ZipFile(zip_path, "r") as z:

    bad = z.testzip()

    if bad is not None:
        raise RuntimeError(
            f"ZIP integrity failure: {bad}"
        )

    names = z.namelist()

    if len(names) != len(submission_files):
        raise RuntimeError(
            "Unexpected number of ZIP entries."
        )


print("\nPRIMARY DELIVERABLES")
print("-" * 78)

for p in [
    Path("selection_stability.csv"),
    Path("selection_stability_scatter.png"),
    Path("E4_report.md"),
    Path("E4_checkpoint_rule_freeze.txt"),
]:
    print(f"PASS  {p}")


print("\nCORRELATION CHECK")
print("-" * 78)
print(
    f"LSTM Pearson       {float(lstm['pearson_r']):.8f}"
)
print(
    f"LSTM Spearman      {float(lstm['spearman_rho']):.8f}"
)
print(
    f"Transformer Pearson  {float(tr['pearson_r']):.8f}"
)
print(
    f"Transformer Spearman {float(tr['spearman_rho']):.8f}"
)


print("\nFROZEN RULE")
print("-" * 78)
print(freeze_sha)


print("\nPACKAGE")
print("-" * 78)
print("Archive:", zip_path)
print("SHA256 :", sha256(zip_path))
print("Entries:", len(submission_files))
print("ZIP integrity: PASS")


print("\n" + "=" * 78)
print("E4 FINALIZATION: PASS")
print("=" * 78)
print("Historical checkpoint instability: DOCUMENTED")
print("Replacement checkpoint rule: FROZEN")
print("Historical test used to rank replacement rules: NO")
print("New training performed in E4: NO")
print("E5 started: NO")
