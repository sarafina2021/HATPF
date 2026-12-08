# Backblaze 2016 Official-Source Rebuild Report

## Purpose and correction scope

The hardware branch was rebuilt from the official Backblaze 2016 quarterly archives because the previously used Kaggle mirror was temporally incomplete. The correction addresses data provenance, calendar coverage, sequence eligibility, and preprocessing boundaries while retaining the original 23 SMART variables, 14-day observation window, and seven-day prediction horizon.

The historical Kaggle mirror contained 3,179,295 raw rows but only 50 of the 120 calendar days from 1 January through 29 April 2016. It omitted 70 days. After deduplication it contained 3,058,798 drive-day rows, 65,993 unique drives, and 205 failed drives.

## Official archive and calendar audit

The four official 2016 quarterly archives produced 91 legitimate daily files in Q1, 91 in Q2, 92 in Q3, and 92 in Q4: exactly 366 distinct 2016 dates. Apple `__MACOSX` and `._*` entries were excluded as archive artefacts.

The official 1 January-29 April subset reproduced the D3 acceptance values: 120 calendar days, 7,318,605 records, 66,073 unique drives, 463 failed drives, and a 0.7007% drive-level failure rate. No duplicate `(date, serial_number)` rows were found.

The full official 2016 dataset contains 24,471,617 drive-day records, 81,173 unique drives, and 1,428 failed drives across all 366 dates, with zero duplicate drive-day rows.

## SHA256 archive record

    768bd8e2e95564012b1467c0f9c23e8c591526ca79a2c6cdadf707cbd8850699  data_Q1_2016.zip
    c2f0855fe979698a5c6b5643f76394254f57fbd1659cdb1efcd056bd9a592ab2  data_Q2_2016.zip
    70d0531317b3a8215adacefc78250cc50a87fe867f5293dbc14f75f0a1927607  data_Q3_2016.zip
    46de02b23ab6f93e30c8651582961cced35a304180b5b321c043c78eff6f3044  data_Q4_2016.zip

## SMART feature availability

All 23 SMART variables used in the historical specialized LSTM and homogeneous Transformer pipelines were retained. Several SMART attributes are vendor/model-specific, so their availability is reported explicitly rather than treating missingness as random.

| SMART feature | Null rows (%) | Models entirely null (%) |
|---|---:|---:|
| `smart_1_raw` | 0.0001% | 0.00% |
| `smart_9_raw` | 0.0001% | 0.00% |
| `smart_10_raw` | 0.0001% | 0.00% |
| `smart_199_raw` | 0.0001% | 0.00% |
| `smart_3_raw` | 0.0001% | 0.00% |
| `smart_4_raw` | 0.0001% | 0.00% |
| `smart_5_raw` | 0.0001% | 0.00% |
| `smart_12_raw` | 0.0001% | 0.00% |
| `smart_197_raw` | 0.0001% | 0.00% |
| `smart_198_raw` | 0.0001% | 0.00% |
| `smart_7_raw` | 0.0001% | 0.00% |
| `smart_242_raw` | 41.5986% | 77.92% |
| `smart_241_raw` | 41.5986% | 77.92% |
| `smart_240_raw` | 41.1672% | 72.73% |
| `smart_188_raw` | 41.5170% | 74.03% |
| `smart_194_raw` | 0.0011% | 0.00% |
| `smart_192_raw` | 0.1743% | 12.99% |
| `smart_193_raw` | 1.2823% | 16.88% |
| `smart_191_raw` | 39.9831% | 67.53% |
| `smart_190_raw` | 41.5167% | 72.73% |
| `smart_187_raw` | 41.5170% | 74.03% |
| `smart_184_raw` | 41.5170% | 74.03% |
| `smart_189_raw` | 41.5180% | 76.62% |

The E1 sequence artifact preserves missing SMART values as `NaN`. No full-dataset imputation or scaling is embedded in the artifact.

The historical scripts performed global median imputation before sequence construction and training-only standardisation afterward. The corrected experimental pipeline will instead fit preprocessing statistics only after drive-level partitioning using the training partition. This methodological change must be reported explicitly in later experiments rather than attributing any performance difference solely to the data-source correction.

## Sequence reconstruction

Sequences were constructed independently for each drive after sorting observations by calendar date. A sample is emitted only when its 14 observations form 14 consecutive calendar dates.

For a window ending on date `t`, the label is positive when the known failure date occurs between one and seven calendar days after `t`. Windows ending on or after the failure date are excluded.

A hard assertion verifies that every emitted observation window has an inclusive calendar span of exactly 14 days.

The official full-year rebuild generated 23,249,497 valid sequences, including 9,032 positive sequences. The positive sequence rate is 0.038848%.

Positive sequences were contributed by 1,307 unique failed drives, representing 91.53% of the 1,428 failed drives observed during full-year 2016.

The remaining 121 failed drives did not contribute an eligible positive sequence. E1 does not assign a single explanation to those exclusions because their exact causes have not yet been decomposed.

## Historical mirror versus official rebuild

| Metric | Historical Kaggle mirror | Official full-2016 rebuild |
|---|---:|---:|
| Generated sequences | 1,470,042 | 23,249,497 |
| Positive sequences | 511 | 9,032 |
| Positive sequence rate | 0.034761% | 0.038848% |
| Failed drives contributing positive sequences | 144 | 1,307 |

The official full-year rebuild contains 15.82 times as many valid sequences and 17.68 times as many positive sequences as the historical mirror.

Positive-sequence prevalence changes from 0.034761% to 0.038848%, a ratio of 1.118. Thus, the dominant change is recovery of temporal and failure-event coverage rather than a similarly large increase in positive-class prevalence.

These absolute count ratios are descriptive coverage comparisons, not controlled same-period effect sizes, because the historical mirror contains only 50 calendar days whereas the corrected artifact covers the complete 366-day official year.

## E1 conclusion and claim boundary

E1 establishes that the historical Backblaze mirror was inadequate for the hardware experiments. Within the January-April audit interval, it contained only 50 of 120 calendar days and 205 failed drives, whereas the official source contains all 120 days and 463 failed drives.

The official-source rebuild resolves the provenance and time-axis defect and produces a calendar-validated sequence artifact.

The previous hardware-model performance results are therefore not carried forward as validated comparative evidence. They must be rerun using the corrected official data together with later controls for tuning parity, checkpoint stability, drive-level resampling, and training-only preprocessing.

E1 establishes dataset provenance and sequence integrity. It does not establish predictive superiority of either architecture.

## E1 deliverables

- `audit_official_2016.csv`
- `provenance_comparison.xlsx`
- `rebuild_official_2016.py`
- `sequences_official_2016.npz`
- `rebuild_report.md`

**E1 computational status: PASS.**

Final methodological closure remains subject to explicit documentation of the preprocessing change described above.
