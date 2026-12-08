# HATPF

## A Heterogeneity-Aware Temporal Prediction Framework for Real-Time Server Failure Detection

HATPF is a research framework investigating the alignment of
temporal prediction models with heterogeneous server-monitoring
data, including hardware telemetry and software system logs.

This repository accompanies the master's thesis entitled
**A Heterogeneity-Aware Temporal Prediction Framework for
Real-Time Server Failure Detection**.

## 1. Research Overview

The research investigates whether predictive model suitability
depends on the characteristics, representation, and temporal
structure of heterogeneous server-monitoring data.

The framework comprises five conceptual layers:

1. Data Collection and Acquisition
2. Data Preprocessing
3. Category-Aware Representation
4. Temporal Prediction and Model Evaluation
5. Decision and Alert Generation

The experimental evaluation focuses on hardware failure
prediction and software-log anomaly detection using independent
benchmark datasets.

The repository provides experimental research code and supporting
evidence. It does not represent a validated production deployment
or a demonstrated real-time alerting system.

## 2. Benchmark Datasets

| Dataset | Category | Prediction Task |
|---|---|---|
| Backblaze 2016 | Hardware telemetry | Hard-drive failure prediction |
| BGL | Software system logs | Log-window anomaly detection |
| HDFS | Software system logs | Block-level anomaly detection |

The original datasets are not redistributed in this repository.

Dataset access:

- Backblaze Hard Drive Test Data:
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

- LogHub (BGL and HDFS):
  https://github.com/logpai/loghub

Users should consult the original dataset providers for access
conditions, attribution requirements, and applicable licenses.

## 3. Experimental Organization

| Experiment | Description |
|---|---|
| E1 | Reconstruction of the official Backblaze 2016 dataset |
| E2 | Historical dataset integrity and label-contamination analysis |
| E3 | Controlled hyperparameter tuning and model-selection parity |
| E4 | Validation-based checkpoint-selection stability |
| E5 | Corrected Backblaze neural temporal prediction |
| E6 | Classical hardware prediction baselines |
| E7-BGL | Software-log anomaly detection on BGL |
| E7-HDFS | Historical HDFS comparison and post hoc equivalence analysis |

## 4. Repository Structure

```text
HATPF/
├── experiments/
│   ├── E1_dataset_reconstruction/
│   ├── E2_historical_integrity/
│   ├── E3_tuning_parity/
│   ├── E4_checkpoint_stability/
│   ├── E5_backblaze/
│   ├── E6_classical_baselines/
│   ├── E7_BGL/
│   └── E7_HDFS/
├── dataset_audit/
├── evidence/
│   ├── E1/
│   ├── E2/
│   ├── E3/
│   ├── E4/
│   ├── E5/
│   ├── E6/
│   └── E7/
├── figures/
├── statistical_analysis/
│   ├── reproduce_chapter5.py
│   └── reproduced_chapter5_results.json
├── documentation/
├── README.md
└── .gitignore
```

The experiments directory contains the research implementation.

The evidence directory contains selected experimental protocols,
run-level results, statistical summaries, and supporting audit
records.

The figures directory contains selected thesis figures in PDF
and PNG formats.

## 5. Principal Experimental Findings

### Hardware Failure Prediction: Backblaze

Mean held-out PR-AUC across ten frozen drive-level splits:

| Model | Mean PR-AUC | Sample SD |
|---|---:|---:|
| LSTM | 0.076340 | 0.010464 |
| Random Forest | 0.074695 | 0.010338 |
| Transformer | 0.057159 | 0.010555 |
| XGBoost | 0.035403 | 0.009292 |

The LSTM achieved higher mean PR-AUC than the Transformer,
with an exact paired Wilcoxon p-value of 0.00390625.

The LSTM and Random Forest comparison did not establish
a statistically significant difference. This result does
not establish equivalence between the two models.

![Backblaze model comparison](figures/Figure_5_4_E6_Four_Model_Comparison.png)

### Software Anomaly Detection: BGL

| Model | Mean PR-AUC | Sample SD |
|---|---:|---:|
| Transformer | 0.783346 | 0.148682 |
| LSTM | 0.511154 | 0.026850 |

The Transformer achieved higher PR-AUC across all five
evaluated initialization seeds.

The exact two-sided Wilcoxon p-value was 0.0625.
The results therefore provide directional evidence under
the evaluated protocol rather than conventional statistical
significance at the 0.05 level.

![BGL paired comparison](figures/E7_BGL_paired_PRAUC.png)

### Software Anomaly Detection: HDFS

| Pipeline | Mean PR-AUC | Sample SD |
|---|---:|---:|
| Specialized LogBERT-LSTM | 0.997017 | 0.001820 |
| Homogeneous Transformer | 0.997096 | 0.001716 |

An exploratory post hoc paired equivalence analysis supported
equivalence of the two evaluated pipelines within the specified
absolute PR-AUC margin of +/-0.01.

This conclusion is restricted to the documented HDFS comparison,
ordered data partition, and five initialization seeds.

![HDFS equivalence analysis](figures/E7_HDFS_equivalence.png)

## 6. Statistical Reproducibility

The repository includes a publication-specific statistical
reproduction script that independently recalculates principal
Chapter 5 statistics from the frozen experimental records.

The script performs:

- Split-level aggregation of neural model results
- Exact paired Wilcoxon signed-rank tests
- Paired t-tests and confidence intervals
- Cohen's dz effect-size calculation
- Holm multiple-comparison correction
- Paired bootstrap confidence intervals
- Post hoc paired equivalence testing
- Numerical comparison against frozen reference results

### Install statistical analysis dependencies

A Python environment containing NumPy and SciPy is required.

```bash
python -m pip install -r requirements-statistics.txt
```

The verified statistical analysis environment used Python
3.13.13, NumPy 2.4.4, and SciPy 1.18.0.

### Execute the statistical reproduction

From the repository root:

```bash
python statistical_analysis/reproduce_chapter5.py \
    --output reproduced_results.json
```

### Verified execution result

```text
Total numerical checks: 188
Passed: 188
Failed: 0
Overall status: PASS
```

This verification was completed without model retraining,
checkpoint loading, GPU computation, or raw dataset access.

The E5 supplementary drive-bootstrap intervals are recalculated
from the stored bootstrap replicates rather than regenerated
from individual drive-level predictions.

Statistical reproduction is distinct from end-to-end
experimental reproduction.

## 7. Experimental Reproduction

The historical research scripts are provided for methodological
inspection and experimental reconstruction.

Full experimental execution requires the original datasets,
appropriate dependencies, sufficient storage, and suitable
computational resources.

Some historical scripts retain assumptions about the original
research workspace and generated intermediate artifacts.
Their paths and execution configuration may require adaptation.

Raw datasets, large intermediate arrays, model checkpoints,
and prediction-level binary artifacts are not included.

The original historical environment is not fully reconstructed
or independently validated across all experiments.

## 8. Scientific Scope and Limitations

- Hardware and software benchmarks are evaluated independently.
- No synchronized cross-category data fusion is demonstrated.
- Model suitability is dependent on the evaluated dataset,
  representation, and experimental protocol.
- BGL and HDFS initialization seeds share fixed test partitions
  and are not independent dataset replications.
- Backblaze split-level comparisons use resampled drive
  partitions that may overlap.
- HDFS equivalence testing is exploratory and post hoc.
- Real-time deployment, alert delivery, operational latency,
  and downtime reduction are not experimentally validated.

## 9. Evidence Integrity

Selected frozen experimental evidence is included to support
the numerical findings and methodological transparency of
the thesis.

The publication repository is a curated research snapshot,
rather than a complete copy of the original server workspace.

Original archive checksums refer to the corresponding
historical artifacts and should not be interpreted as checksums
of the curated publication repository.

## 10. Citation

Researchers using this repository should cite the accompanying
master's thesis:

*A Heterogeneity-Aware Temporal Prediction Framework for
Real-Time Server Failure Detection.*

Complete bibliographic and version-specific repository
information will accompany the finalized thesis release.

## 11. Acknowledgements

The research acknowledges Backblaze and the LogHub project
for providing the benchmark datasets used in the experimental
evaluation.

## 12. Additional Documentation

- [Reproducibility Guide](REPRODUCIBILITY.md)
- [Experimental Environment](documentation/ENVIRONMENT.md)
- [Publication Notes](documentation/PUBLICATION_NOTES.md)
