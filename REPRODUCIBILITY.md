# HATPF Reproducibility Guide

## 1. Purpose

This guide describes the procedures for inspecting the
experimental implementation and reproducing the principal
statistical findings reported in Chapter 5 of the thesis:

A Heterogeneity-Aware Temporal Prediction Framework for
Real-Time Server Failure Detection.

The repository distinguishes between statistical reproduction
from frozen experimental records and full experimental
reproduction from the original benchmark datasets.

## 2. Levels of Reproducibility

### Level 1: Statistical Reproduction

The principal Chapter 5 statistical analyses can be recalculated
using the included run-level results and stored bootstrap
replicates.

This procedure has been successfully verified.

It does not require:

- Raw benchmark datasets
- GPU acceleration
- Model checkpoints
- Model retraining
- Prediction generation
- Hyperparameter optimization
- Threshold reselection

### Level 2: Experimental Inspection

The repository provides historical experimental source code,
protocols, configuration manifests, evaluation records,
preprocessing metadata, and supporting audit evidence.

These artifacts allow researchers to inspect the methodological
procedures underlying Experiments E1-E7.

### Level 3: Full Experimental Reproduction

Full experimental reproduction requires reconstruction of the
original datasets, intermediate artifacts, execution environment,
and experiment-specific directory structure.

The historical scripts retain original workspace assumptions
and may require path adaptation.

End-to-end execution from a fresh repository clone has not
been independently validated.

## 3. Statistical Reproduction Environment

The verified statistical reproduction environment consists of:

- Python 3.13.13
- NumPy 2.4.4
- SciPy 1.18.0

No GPU is required for statistical reproduction.

Create an isolated Python environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-statistics.txt
```

On Windows PowerShell, activate the environment using:

```powershell
.venv\Scripts\Activate.ps1
```

## 4. Reproduce the Chapter 5 Statistical Results

From the repository root, execute:

```bash
python statistical_analysis/reproduce_chapter5.py \
    --output reproduced_results.json
```

The script reads the frozen experimental records and compares
recalculated statistics against the corresponding reference
results.

The original verified execution produced:

```text
Total numerical checks: 188
Passed: 188
Failed: 0
Overall status: PASS
Execution exit status: 0
```

The reference output is included at:

statistical_analysis/reproduced_chapter5_results.json

Numerical agreement is assessed using the comparison tolerances
implemented in the reproduction script.

## 5. Experimental Evidence

### E1: Official Backblaze Dataset Reconstruction

Source:

experiments/E1_dataset_reconstruction/

Evidence:

evidence/E1/

Includes dataset reconstruction code, source archive checksums,
date coverage records, missing-value provenance, and the
reconstruction report.

### E2: Historical Dataset Integrity

Source:

experiments/E2_historical_integrity/

Evidence:

evidence/E2/

Includes historical integrity audits, label-contamination
analysis, and aggregate forensic comparison results.

### E3: Controlled Hyperparameter Tuning

Source:

experiments/E3_tuning_parity/

Evidence:

evidence/E3/

Includes configuration manifests, tuning protocols,
training-only preprocessing summaries, model-selection
records, and 72 tuning result records.

### E4: Checkpoint-Selection Stability

Source:

experiments/E4_checkpoint_stability/

Evidence:

evidence/E4/

Includes validation-based checkpoint-selection procedures,
candidate-rule comparisons, and selection stability evidence.

### E5: Corrected Backblaze Neural Prediction

Source:

experiments/E5_backblaze/

Evidence:

evidence/E5/

Includes:

- Ten frozen drive-level splits
- Five model initialization seeds per architecture and split
- 100 training and validation result records
- 100 held-out test result records
- Primary paired split-level statistical inference
- Supplementary drive-level bootstrap evidence
- 2,000 stored bootstrap replicates
- Ten bootstrap prediction reconstruction result records

The primary statistical inference uses ten paired split-level
means, not 100 independent model-seed observations.

The supplementary bootstrap analysis uses split 106, selected
from the already-frozen results using an architecture-symmetric
selection criterion.

The statistical reproduction script recalculates confidence
intervals from the stored bootstrap replicates. It does not
regenerate individual drive-level predictions or resampling
weights.

### E6: Classical Hardware Prediction Baselines

Source:

experiments/E6_classical_baselines/

Evidence:

evidence/E6/

Includes:

- Random Forest and XGBoost experimental implementations
- Frozen feature-engineering protocols
- Validation-based threshold selection records
- 20 held-out classical model evaluation records
- Four-model paired comparison evidence
- Holm-adjusted pairwise statistical comparisons

The classical models are compared with the neural model
split-level means using the same ten frozen drive partitions.

### E7-BGL: Software-Log Anomaly Detection

Source:

experiments/E7_BGL/

Evidence:

evidence/E7/BGL/

Includes:

- Frozen representation and chronological split protocols
- Ten validation result records
- Ten validation threshold records
- Ten held-out test result records
- Paired seed-level statistical analysis

All initialization seeds share the same chronological test
partition. Seed-level statistical comparisons therefore
describe initialization sensitivity rather than independent
dataset replication.

### E7-HDFS: Historical Pipeline Comparison

Source:

experiments/E7_HDFS/

Evidence:

evidence/E7/HDFS/

Includes historical LogBERT-LSTM and Transformer source code,
run-level results, dataset audit summaries, and exploratory
post hoc equivalence analysis.

The equivalence margin is +/-0.01 absolute PR-AUC.

The equivalence analysis is restricted to the evaluated
pipelines, ordered partition, and five paired initialization
seeds.

## 6. Full Experimental Execution

The historical research implementation requires additional
dependencies and computational resources.

Consult:

- requirements.txt
- environment.yml
- documentation/ENVIRONMENT.md

These files describe the available environment information
and reconstructed dependency requirements.

Some historical scripts reference original workspace paths,
including:

- ~/hatpf_rebuild_2016/
- ~/FLCODES/anchor-1/

These paths document the original research environment.
They are not required for the standalone statistical
reproduction procedure.

The original directory structure, dataset locations,
intermediate artifact paths, and launcher configurations
must be reviewed before attempting full experimental execution.

Do not execute historical training or evaluation launchers
without first inspecting their input and output paths.

## 7. Data and Artifact Availability

The repository does not redistribute:

- Original benchmark datasets
- Large reconstructed sequence arrays
- Model checkpoints
- Serialized trained models
- Prediction-level binary artifacts
- Large intermediate materialization files

The original datasets are available from Backblaze and
the LogHub project, subject to their respective access
conditions and licenses.

## 8. Evidence Integrity

The repository is a curated publication snapshot of the
original research workspace.

Original experimental archive checksums are retained for
historical provenance.

Selected publication files have undergone administrative
identifier redaction. Original experimental artifacts remain
preserved separately.

Historical checksums for original files may therefore differ
from checksums of their redacted publication copies.

Consult documentation/PUBLICATION_NOTES.md for details.

## 9. Scientific Interpretation

The statistical reproduction procedure verifies numerical
consistency with the frozen experimental records.

It does not independently validate the underlying datasets,
regenerate model predictions, establish end-to-end experimental
reproduction, or demonstrate production deployment.

The experiments do not establish universal architectural
superiority, synchronized hardware-software fusion,
operational real-time performance, or downtime reduction.

All conclusions must be interpreted within the documented
experimental protocols and their limitations.
