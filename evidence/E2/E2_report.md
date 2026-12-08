# E2 — Historical Backblaze Sequence Integrity and Failure-Label Contamination Audit

**Student:** Sarafina Naapopye Ndemutila  
**Student ID:** REDACTED  
**Research framework:** Heterogeneity-Aware Temporal Prediction Framework (HATPF)  
**Deliverable:** E2 — Historical sequence integrity and failure-label contamination  
**Status:** Computational PASS; Methodological PASS

---

## 1. Purpose

E2 audits the historical Backblaze hardware-prediction dataset and sequence-generation procedure used in the previous experiments.

The audit addresses two distinct questions:

1. Whether the historical 14-observation sequences were constructed from genuinely consecutive calendar days or merely from adjacent rows despite missing dates.
2. Whether incomplete failure-event coverage in the historical Kaggle mirror caused failure-related observations to be treated incorrectly as negative samples.

The audit also performs a controlled comparison between the historical Kaggle mirror and the complete official Backblaze source over the identical Jan. 1-Apr. 29, 2016 calendar interval.

The purpose of E2 is forensic validation of the historical data pipeline. It does not establish comparative model performance.

---

## 2. Historical Dataset and Sequence Rule

Both historical Backblaze model pipelines used the KaggleHub dataset:

`backblaze/hard-drive-test-data`

with the source file:

`harddrive.csv`

The exact historical file was located at:

`/home/ndennis/.cache/kagglehub/datasets/backblaze/hard-drive-test-data/versions/1/harddrive.csv`

The file contains:

- 3,179,295 raw rows;
- 65,993 unique drives;
- 205 drives carrying a `failure=1` label;
- 50 distinct calendar dates;
- a date range from Jan. 1 to Apr. 29, 2016.

Inspection of both historical model implementations confirmed the same sequence semantics.

For each drive, records were sorted by `serial_number` and `date`. A candidate sequence contained 14 observations. The implementation then explicitly tested whether every adjacent pair of dates differed by exactly one calendar day. Non-contiguous candidates were discarded.

For an emitted window ending on date \(t\), the historical target definition was:

\[
y =
\begin{cases}
1, & 1 \leq t_f - t \leq 7,\\
0, & \text{otherwise},
\end{cases}
\]

where \(t_f\) is the earliest known failure date for the drive.

Windows ending on or after a known failure date were excluded.

Therefore, the historical implementation was not intended to treat 14 arbitrary adjacent rows as a 14-day temporal sequence; it explicitly required daily calendar contiguity.

---

## 3. Exact Historical Reproduction

The historical sequence-generation rule was independently replayed on the exact historical Kaggle mirror.

The reproduction produced:

| Metric | Historical value | E2 reproduction |
|---|---:|---:|
| Raw rows | 3,179,295 | 3,179,295 |
| Unique drives | 65,993 | 65,993 |
| Labelled failed drives | 205 | 205 |
| Distinct calendar dates | 50 | 50 |
| Generated sequences | 1,470,042 | 1,470,042 |
| Positive sequences | 511 | 511 |
| Negative sequences | 1,469,531 | 1,469,531 |

The historical sequence and positive counts were therefore reproduced exactly.

**Acceptance status: PASS.**

---

## 4. Calendar-Span Integrity

For every one of the 1,470,042 reproduced historical sequences, E2 calculated:

\[
\text{span\_days}
=
t_{\text{last}}
-
t_{\text{first}}
+
1
\]

and:

\[
\text{missing\_days}
=
\text{span\_days}
-
14.
\]

The resulting calendar-span statistics were:

| Statistic | Calendar span |
|---|---:|
| Mean | 14.000000 days |
| Median | 14.000000 days |
| 95th percentile | 14.000000 days |
| Maximum | 14 days |
| Windows with span >14 days | 0 |
| Share with span >14 days | 0.00000000% |

Thus, every emitted historical sequence represented exactly 14 consecutive calendar days.

This result establishes that the historical sequence-construction implementation itself did not bridge missing calendar dates. Candidate windows crossing gaps in the mirror were rejected by the contiguity condition.

The historical hardware-data problem therefore cannot be attributed to temporally discontinuous emitted 14-day windows.

---

## 5. Official Failure Reconciliation

The official Backblaze Jan. 1-Apr. 29 source contains 463 failed drives, whereas the historical Kaggle mirror contains only 205 drives carrying a failure label.

The difference is:

\[
463 - 205 = 258
\]

official failed drives whose failure event was not represented as a historical Kaggle `failure=1` label.

Further reconciliation showed:

| Failure reconciliation metric | Count |
|---|---:|
| Official failed drives | 463 |
| Official failed drives present somewhere in Kaggle | 444 |
| Official failed drives completely absent from Kaggle | 19 |
| Official failure dates absent from Kaggle | 258 |
| Official failed drives without a Kaggle failure label | 258 |

The distinction between an absent drive and an absent failure event is important. Only 19 official failed drives were completely absent from the mirror. Most of the discrepancy arose because drives were represented somewhere in the mirror while their official failure event was unavailable to the historical labelling procedure.

---

## 6. Broad Failure-Label Exposure

Of the 258 official failed drives without a historical Kaggle failure label:

- 238 generated at least one historical negative sequence;
- these drives generated 1,907 historical negative sequences.

The 1,907 sequences represent the broad set of negative samples exposed to missing failure-event information.

They must not all be classified automatically as incorrect labels because the prediction target only defines a sequence as positive when failure occurs within the following seven calendar days. A sequence substantially earlier than the official failure date remains correctly negative even if the drive eventually fails.

Accordingly, a second audit compared each historical negative window with the corresponding official failure date.

---

## 7. Directly Observable Label Contamination

For each of the 1,907 broad-exposure negative sequences, E2 recomputed the target using the official failure date and the original seven-day prediction rule.

A historical negative was classified as a directly observable label error only when:

\[
1 \leq
t_{f,\mathrm{official}}
-
t_{\mathrm{window-end}}
\leq 7.
\]

The audit found:

| Metric | Result |
|---|---:|
| Broad potentially affected negative sequences | 1,907 |
| Directly observable negative-to-positive label errors | 64 |
| Drives contributing those label errors | 20 |
| Label errors as share of broad exposure set | 3.35605663% |
| Label errors as share of historical negative class | 0.00435513% |

The 64 directly observable errors were distributed by distance to the official failure date as follows:

| Days to official failure | Mislabeled negative sequences |
|---:|---:|
| 1 | 1 |
| 2 | 2 |
| 3 | 4 |
| 4 | 7 |
| 5 | 12 |
| 6 | 18 |
| 7 | 20 |
| **Total** | **64** |

The historical positive class contained only 511 samples. Therefore, although the 64 directly observable errors constitute only approximately 0.00436% of the very large negative class, their count is equivalent to approximately 12.52% of the historical positive count.

Correcting only these directly observable existing-window errors would change the corresponding counts from:

- 511 to 575 positives; and
- 1,469,531 to 1,469,467 negatives.

This counterfactual does not recover sequences that were never generated because calendar observations were absent from the mirror.

---

## 8. Controlled Same-Period Official Comparison

To separate the historical mirror problem from the longer full-year E1 observation period, E2 repeated sequence counting on the complete official Backblaze source over exactly the same Jan. 1-Apr. 29, 2016 interval.

The sequence rule was held constant:

- 14 consecutive calendar-day observations;
- stride = 1;
- seven-calendar-day future failure horizon;
- earliest known failure date;
- exclusion of failure-day and post-failure windows.

The official Jan.-Apr. dataset contains:

- 7,318,605 HDD-day records;
- 120 distinct calendar days;
- 66,073 unique drives;
- 463 failed drives.

The controlled comparison produced:

| Metric | Historical Kaggle mirror | Official Jan.-Apr. |
|---|---:|---:|
| Calendar days present | 50 | 120 |
| Total sequences | 1,470,042 | 6,460,407 |
| Positive sequences | 511 | 2,671 |
| Negative sequences | 1,469,531 | 6,457,736 |
| Positive sequence rate | 0.03476091% | 0.04134414% |

Relative to the historical mirror, the complete official same-period source produced:

- 4,990,365 additional valid sequences;
- 2,160 additional positive sequences;
- 4.394709 times as many total sequences; and
- 5.227006 times as many positive sequences.

The historical mirror therefore contained approximately 19.13% as many positive sequences as the complete official source under this same-period comparison.

These results show that the principal historical integrity problem was not that emitted windows crossed missing dates. Instead, the incomplete and structurally different mirror substantially altered the available sequence population and positive-event representation.

The difference in sequence counts should not be attributed solely to the 70 missing calendar dates because the historical mirror also contained duplicate date-drive records, whereas the official Jan.-Apr. source contained no duplicate `(date, serial_number)` rows. The controlled comparison therefore demonstrates source incompleteness and sample omission without assigning the entire difference to a single artefact.

---

## 9. Right-Edge Horizon Sensitivity

The primary same-period comparison treats Apr. 29 as both the final observation date and the final date on which a failure event is known. This matches the historical mirror's information boundary but introduces right-edge censoring for windows near the end of the period.

E2 therefore performed a sensitivity analysis in which observations remained restricted to Jan. 1-Apr. 29, while official failure-event ascertainment was extended through May 6, covering the complete seven-day future target horizon.

There were 32 official failures from Apr. 30 through May 6.

Under this horizon-aware sensitivity analysis:

| Metric | Closed Jan.-Apr. | Horizon-aware |
|---|---:|---:|
| Total sequences | 6,460,407 | 6,460,407 |
| Positive sequences | 2,671 | 2,794 |
| Negative sequences | 6,457,736 | 6,457,613 |
| Failed drives contributing positives | 392 | 424 |

Extending failure ascertainment through May 6 therefore identified 123 additional positive sequences.

This boundary effect does not change the primary conclusion concerning the historical mirror's incomplete sequence and positive-event population.

---

## 10. Interpretation

E2 separates three effects that should not be conflated.

### 10.1 Sequence-window integrity

No defect was detected in the calendar-contiguity rule of the historical sequence generator. All 1,470,042 emitted historical sequences span exactly 14 calendar days.

### 10.2 Existing-window label contamination

Missing official failure events caused at least 64 existing historical negative sequences to receive a label inconsistent with the original seven-day target definition when evaluated against official failure dates.

This is a directly observable lower-bound contamination count for already-emitted historical windows.

### 10.3 Source coverage and sample omission

The larger problem is source completeness. The historical mirror contained only 50 of the 120 dates in the comparison interval. Under the same temporal interval and sequence definition, the complete official source generated 6.46 million sequences and 2,671 positives, compared with 1.47 million sequences and 511 positives from the mirror.

Consequently, the historical model-development population materially differs from the population reconstructed from the complete official source.

---

## 11. Consequence for Previous Hardware Results

The previous Backblaze hardware-model performance results remain withdrawn.

This decision is not based solely on the 64 directly observable label errors. It follows primarily from the material difference in the underlying sample population produced by the incomplete historical mirror.

The previous model scores therefore must not be interpreted as estimates of performance on the corrected official Backblaze sequence population.

No mathematical correction is applied to the historical PR-AUC, ROC-AUC, or other model-performance values.

The hardware experiments will instead be rerun using the corrected official-source pipeline, with preprocessing statistics fitted only from the training partition after drive-level splitting as specified following E1.

---

## 12. Claim Boundary

E2 establishes:

1. the exact historical sequence and positive counts are reproducible;
2. the historical implementation enforced 14-calendar-day contiguity correctly;
3. the historical mirror materially underrepresented official failure events;
4. 64 existing historical negative sequences are directly demonstrable label errors under the original seven-day target definition;
5. the complete official Jan.-Apr. source generates substantially more total and positive sequences than the historical mirror over the same period; and
6. the historical hardware-performance results therefore require replacement by experiments on the corrected official-source pipeline.

E2 does **not** establish:

- the corrected LSTM or Transformer performance;
- whether the specialized LSTM remains superior to the homogeneous Transformer;
- the magnitude of any future model-performance difference;
- that the 64 directly observable label errors alone caused the historical performance difference; or
- that all sequence-count differences are caused exclusively by the 70 missing calendar dates.

These questions require the subsequent controlled modelling experiments.

---

## 13. E2 Acceptance Status

| Requirement | Result | Status |
|---|---|---|
| State actual historical sequence rule | Code-confirmed calendar-contiguous 14-day rule | PASS |
| Reproduce historical sequence population | 1,470,042 sequences; 511 positives | PASS |
| Mean historical calendar span | 14.000000 days | PASS |
| Median historical calendar span | 14.000000 days | PASS |
| P95 historical calendar span | 14.000000 days | PASS |
| Maximum historical calendar span | 14 days | PASS |
| Share of windows spanning >14 days | 0.00000000% | PASS |
| Reconcile official vs mirror failures | 463 vs 205; difference 258 | PASS |
| Quantify broad negative exposure | 1,907 sequences from 238 drives | PASS |
| Quantify directly observable label errors | 64 sequences from 20 drives | PASS |
| Quantify direct contamination share of negative class | 0.00435513% | PASS |
| Controlled same-period comparison | 6,460,407 vs 1,470,042 sequences | PASS |
| Controlled positive comparison | 2,671 vs 511 positives | PASS |
| Right-edge sensitivity | +123 positives with failure ascertainment through May 6 | PASS |
| Historical hardware-result disposition | Withdrawn pending corrected rerun | PASS |

**E2 computational status: PASS**

**E2 methodological status: PASS**

