# Software and Hardware Environment

## Historical E6 Environment

The following versions were recovered from frozen E6
protocols and individual execution records:

| Component | Version |
|---|---|
| Python | 3.13.13 |
| NumPy | 2.4.4 |
| Pandas | 3.0.5 |
| Scikit-learn | 1.9.0 |
| XGBoost | 3.4.1 |

Source:
- evidence/E6/protocol/E6_classical_protocol_freeze.json
- evidence/E6/phaseA_metadata/

## Server Environment Observed During Publication Preparation

The server contained two Conda environments:

| Component | base | gpu_env |
|---|---|---|
| Python | 3.13.13 | 3.10.20 |
| NumPy | 2.4.4 | 2.2.5 |
| PyTorch | 2.12.0+cu126 | 2.12.0+cu126 |
| Matplotlib | 3.11.0 | 3.10.9 |

The server contained two NVIDIA RTX 4090 GPUs.

These observations describe the environment available during
publication preparation and do not establish the exact
historical environment for every experiment.

## Reference Environment

The repository provides:

- requirements.txt
- requirements-analysis.txt
- environment.yml

These specifications were reconstructed from source-code
imports, historical metadata and available package versions.

PyTorch must be installed separately using a build appropriate
for the target operating system and CPU or CUDA configuration.

The reference environment has not been validated through a
complete end-to-end experimental rerun.

## Statistical Reproduction

Statistical analysis of the distributed numerical evidence
does not require GPU hardware or model retraining.

### Verified Statistical Environment

The publication-specific Chapter 5 statistical reproduction
was successfully executed using:

- Python 3.13.13
- NumPy 2.4.4
- SciPy 1.18.0

Install the minimal statistical dependencies using:

    python -m pip install -r requirements-statistics.txt

The requirements-analysis.txt file additionally includes
Pandas for general tabular evidence analysis.

The verified execution completed 188 numerical comparisons
with zero failures and exit status 0.

Detailed verification records:

- statistical_analysis/verification_report.txt
- statistical_analysis/reproduced_chapter5_results.json

This verification does not establish full experimental
reproduction from a newly installed environment.
