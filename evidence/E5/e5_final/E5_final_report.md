# E5 — Corrected Backblaze Re-evaluation

Student: Matias
Student ID: REDACTED

## 1. Purpose

E5 re-evaluates the hardware-side specialization claim after correcting the
Backblaze data provenance and calendar-coverage problem identified during
supervision.

The experiment uses the corrected official Backblaze 2016 sequence dataset
from E1, the architecture-specific configurations selected under the equal
tuning protocol in E3, and the prospectively frozen checkpoint-selection rule
from E4.

E5 does not evaluate same-server multimodal fusion and does not establish
P(Y|H,S). Its empirical scope is the hardware-side comparison between the
specialized LSTM and the homogeneous Transformer control.

## 2. Upstream frozen evidence

E1:
- Official Backblaze 2016 data rebuilt from the quarterly archives.
- Full 366-day calendar coverage.
- 24,471,617 drive-day rows.
- 81,173 unique drives.
- 1,428 failed drives.
- Corrected sequence dataset:
  23,249,497 sequences, including 9,032 positive sequences.
- Sequence features preserve the original 23 SMART attributes.
- Missing-value and scaling statistics are fitted from training data only in
  the corrected protocol.

E2:
- Historical sequence construction was confirmed to retain only
  calendar-contiguous 14-day windows.
- The incomplete historical mirror caused both sample omission and failure-label
  contamination.
- Exact 7-day reconciliation identified 64 historical negative sequences across
  20 drives that should have been positive.

E3:
- Equal explicit tuning protocol was applied to both architectures.
- Selected specialized model: LSTM_03.
- Selected homogeneous control: TR_12.
- Configuration selection used validation data only.
- Held-out test data were not used for configuration selection.

E4:
- Historical single-epoch checkpoint selection showed insufficient evidence of
  reliable positive validation-to-test association.
- A replacement checkpoint rule was frozen prospectively:
  trailing three-epoch mean validation PR-AUC, with partial initial windows.
- The same checkpoint rule was applied to both architectures.
- Historical test performance was not used to choose the replacement rule.

## 3. E5 experimental design

Ten drive-level split seeds were used:

100, 101, 102, 103, 104, 105, 106, 107, 108, 109.

Each split used a 70/15/15 train/validation/test partition of unique drive
serial numbers, stratified by official drive-level failure status.

Within every split, five stochastic model seeds were evaluated:

42, 43, 44, 45, 46.

The design therefore contained:

10 splits x 5 model seeds x 2 architectures = 100 runs.

The five model-seed results were first averaged within each split. Statistical
inference was then performed across the resulting 10 paired split-level means.
The 50 raw runs per architecture were not treated as 50 independent data
partitions.

## 4. Training and model-selection protocol

The selected E3 configurations were retained unchanged.

Specialized LSTM (LSTM_03):
- learning rate: 3e-4
- weight decay: 1e-5
- dropout: 0.1
- batch size: 256
- hidden size: 128
- recurrent layers: 1

Homogeneous Transformer (TR_12):
- learning rate: 1e-3
- weight decay: 1e-4
- dropout: 0.2
- batch size: 128
- encoder layers: 2
- d_model: 64
- attention heads: 2
- feed-forward dimension: 128

Both architectures used:
- AdamW
- maximum 20 epochs
- gradient clipping at 1
- weighted binary cross entropy
- split-specific training-sequence class weighting
- validation-only checkpoint selection
- validation-only operating-threshold selection.

The E4 trailing-three-epoch validation PR-AUC rule selected checkpoints.
The restored selected checkpoint was used before threshold selection.

The operating threshold was selected using validation F1 over the frozen
0.05–0.95 threshold grid with 181 candidate thresholds.

Held-out test data did not select configurations, checkpoints, thresholds,
preprocessing statistics, or rerun eligibility.

## 5. Result-integrity audit

The independent post-evaluation audit verified:

- expected manifest runs: 100
- result JSON files: 100
- successfully audited results: 100
- audit errors: 0
- LSTM runs: 50
- Transformer runs: 50
- five model seeds per architecture per split
- split seeds: 100–109
- model seeds: 42–46
- evaluation-only status retained
- no test-use flags indicating model or protocol adaptation.

Audit result: PASS.

Audit CSV SHA-256:
bcc7500c6f103d38567b3cf59474ed46c9e8c8d0113cee3510cf22799d4f0457

## 6. Corrected Backblaze results

Results below are mean ± sample standard deviation across the 10 split-level
means, after first averaging the five model seeds within each split.

| Metric | Specialized LSTM | Homogeneous Transformer |
|---|---:|---:|
| PR-AUC | 0.076340 ± 0.010464 | 0.057159 ± 0.010555 |
| ROC-AUC | 0.827680 ± 0.011097 | 0.819154 ± 0.007790 |
| Precision | 0.158550 ± 0.015386 | 0.157598 ± 0.025502 |
| Recall | 0.188885 ± 0.020054 | 0.143287 ± 0.011798 |
| F1 | 0.167659 ± 0.009987 | 0.141166 ± 0.013694 |
| Accuracy | 0.999260 ± 0.000085 | 0.999311 ± 0.000049 |
| Brier score | 0.001288 ± 0.000157 | 0.001329 ± 0.000253 |
| Validation-selected threshold | 0.874500 ± 0.059127 | 0.767500 ± 0.047961 |

PR-AUC is the primary endpoint. Other metrics are secondary/descriptive.

Accuracy is not used as the primary model-comparison criterion because the
failure-prediction sequence population is highly imbalanced.

## 7. Primary paired inference

Primary endpoint: PR-AUC.

Inferential unit:
one drive-level split mean after averaging the five stochastic model seeds.

Number of paired inferential units: 10.

Specialized LSTM mean PR-AUC:
0.0763395042

Homogeneous Transformer mean PR-AUC:
0.0571591854

Mean paired PR-AUC difference (LSTM - Transformer):
+0.0191803187

SD of paired differences:
0.0119945363

Median paired difference:
+0.0196562675

95% t-based confidence interval for the mean paired difference:
[+0.0105999443,
 +0.0277606931]

Exact two-sided Wilcoxon signed-rank test:
W = 1.0000
p = 0.00390625

Direction consistency:
- LSTM higher: 9/10 splits
- Transformer higher: 1/10 splits
- exact ties: 0/10.

Sensitivity analysis:
paired t = 5.056760,
two-sided p = 0.00068404.

Descriptive paired standardized effect:
Cohen's dz = 1.599088.

The Wilcoxon signed-rank test is the primary inferential test. The paired
t-test and Cohen's dz are reported as sensitivity/descriptive analyses and
were not used to replace the primary test.

## 8. Interpretation

Under the corrected official Backblaze evaluation protocol, the specialized
LSTM achieved higher PR-AUC than the tuned homogeneous Transformer.

The specialized LSTM achieved mean PR-AUC
0.0763 ± 0.0105, compared with
0.0572 ± 0.0106 for the homogeneous
Transformer.

After stochastic model-seed variation was averaged within each drive-level
split, the mean paired PR-AUC advantage was
+0.0192.
The LSTM was higher in 9 of 10 splits, and the
exact two-sided Wilcoxon signed-rank test yielded
p = 0.0039.

These results support a robust hardware-side specialization benefit under the
corrected evaluation protocol.

They do not establish that LSTMs are universally superior to Transformers.
The inference is specific to the Backblaze SMART failure-prediction task,
the evaluated architecture families, the frozen search spaces, and the
specified temporal prediction protocol.

## 9. Claim boundary

E5 supports the following claim:

Category-specific temporal model alignment provides a reproducible
hardware-side specialization benefit relative to the evaluated homogeneous
Transformer control on corrected Backblaze SMART data.

E5 does NOT establish:

1. universal superiority of LSTMs over Transformers;
2. validated same-server hardware/software multimodal fusion;
3. a jointly estimated P(Y|H,S);
4. empirical predictive benefit from the score-level fusion operator g(·);
5. software-side specialization superiority.

The broader thesis claim therefore remains that specialization benefit is
modality-dependent and must be established separately for each operational
data modality.

## 10. Timing limitation

The supervisor-requested schema included train_seconds.

The frozen E5 production harness did not persist pure training-only wall-clock
time. Its persisted trainval_seconds quantity includes validation and
post-training validation-selection work.

Accordingly:
- train_seconds is reported as unavailable/NA;
- trainval_seconds is retained as the available operational timing quantity;
- no training-only timing value is reconstructed or fabricated after the fact.

This limitation concerns timing reporting and does not affect the predictive
performance comparison.

## 11. E5 conclusion

The corrected-data re-evaluation resolves the principal hardware-side
validity concerns raised after the historical Backblaze provenance audit.

The result is based on:
- corrected official data;
- drive-level partitioning;
- split-local preprocessing;
- equal explicit tuning;
- prospectively frozen checkpoint selection;
- validation-only threshold selection;
- 10 independent drive-level partitions;
- five stochastic training seeds nested within every split;
- held-out test evaluation without test-driven adaptation;
- split-level paired statistical inference.

Primary result:

Specialized LSTM:
0.0763 ± 0.0105 PR-AUC.

Homogeneous Transformer:
0.0572 ± 0.0106 PR-AUC.

Mean paired advantage:
+0.0192
(95% CI 0.0106 to
0.0278).

Exact two-sided Wilcoxon:
W = 1,
p = 0.0039.

Direction:
9/10 splits favor the specialized LSTM.

E5 scientific status: CLOSED.
