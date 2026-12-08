# E5 Bootstrap Confidence-Interval Addendum

## Purpose

This addendum completes the bootstrap-confidence-interval requirement for E5.

The original E5 experiment, training campaign, held-out evaluation, split-level
aggregation, and paired ten-split inference remain unchanged.

No model was retrained.
No checkpoint was reselected.
No threshold was reselected.
No split was regenerated.
No test metric was used to trigger a rerun.

## Selected Bootstrap Split

The split was selected prospectively using the frozen architecture-symmetric rule:

> Select the split with the highest arithmetic mean of the already-frozen
> LSTM and Transformer split-level mean PR-AUCs.

This rule did not use the LSTM-minus-Transformer difference, significance,
or an architecture-specific maximum.

Selected split: **106**

Observed five-seed split-level PR-AUC:

- Specialized LSTM: **0.0947825619**
- Homogeneous Transformer: **0.0583793529**
- LSTM minus Transformer: **+0.0364032090**

## Bootstrap Protocol

- Bootstrap replicates: **2,000**
- Bootstrap RNG seed: **20260914**
- Resampling unit: **assigned unique test drive**
- Assigned test drives: **12,176**
- Test drives contributing at least one eligible sequence: **12,077**
- Assigned test drives contributing zero eligible sequences: **99**
- Test sequences: **3,477,808**
- Positive test sequences: **1,339**
- Model seeds per architecture: **42–46**

All 12,176 assigned test drives were retained in the bootstrap sampling frame.
The 99 zero-sequence drives therefore remained eligible to be sampled and,
when selected, contributed no sequence observations.

The same drive-bootstrap replicate was used for both architectures and all
model seeds.

For each bootstrap replicate, PR-AUC was computed separately for each of the
five model seeds, and the five PR-AUC values were then averaged to obtain the
architecture-level bootstrap statistic.

## Bootstrap Results

### Specialized LSTM

Observed split-level mean PR-AUC:

**0.0947825619**

95% percentile bootstrap confidence interval:

**[0.0679712221, 0.1262695488]**

### Homogeneous Transformer

Observed split-level mean PR-AUC:

**0.0583793529**

95% percentile bootstrap confidence interval:

**[0.0402966788, 0.0854233410]**

### Marginal interval overlap

The two architecture-specific 95% bootstrap intervals **overlap**.

This overlap is reported directly because it was explicitly requested in the
E5 specification.

### Paired bootstrap difference

Because both architectures were evaluated on the same resampled drives, the
paired bootstrap difference provides the direct comparison.

Observed LSTM minus Transformer PR-AUC difference:

**+0.0364032090**

95% percentile bootstrap confidence interval:

**[+0.0209478299, +0.0515771137]**

The paired difference interval excludes zero.

Overlap of the two marginal architecture-specific confidence intervals does
not conflict with the paired difference interval excluding zero. The paired
analysis uses the within-bootstrap dependence created by evaluating both
architectures on the same resampled drives.

## Relation to Primary E5 Inference

The bootstrap analysis is supplementary.

The primary E5 inferential unit remains the ten independent drive-level split
means, with the five model seeds averaged within each split before
cross-split inference.

Primary ten-split PR-AUC results:

- Specialized LSTM:
  **0.0763395042 ± 0.0104642563**
- Homogeneous Transformer:
  **0.0571591854 ± 0.0105548228**
- Mean paired difference:
  **+0.0191803187**
- LSTM higher:
  **9 of 10 splits**
- Exact two-sided Wilcoxon signed-rank:
  **p = 0.00390625**
- Minimum attainable two-sided Wilcoxon p-value for n = 10:
  **0.001953125**

The bootstrap does not replace or alter this ten-split inference.

## Interpretation

The corrected Backblaze experiment supports a hardware-side specialization
benefit under the frozen E3/E4/E5 protocol.

The evidence does not establish universal superiority of the specialized
model family across modalities, nor does it validate same-server multimodal
fusion or a joint predictor P(Y|H,S).

The appropriate thesis-level conclusion remains that specialization benefit
is modality-dependent.

## Numerical Validation

All ten reconstructed held-out probability files reproduced their original
frozen PR-AUC and ROC-AUC values exactly.

Maximum absolute reproduction differences:

- PR-AUC: **0.0**
- ROC-AUC: **0.0**

The optimized weighted-average-precision bootstrap implementation was
validated against scikit-learn.

Maximum original AP reproduction difference:

**5.551115123125783e-17**

Maximum direct weighted-bootstrap validation difference:

**1.249000902703301e-16**

These differences are numerical floating-point noise only.

## Status

Bootstrap-confidence-interval requirement: **SATISFIED**

Primary E5 experiment modified: **NO**

Primary ten-split inference modified: **NO**
