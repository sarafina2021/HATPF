# E4 — Checkpoint-Selection Stability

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
