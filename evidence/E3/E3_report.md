# E3 — Equal-Budget Tuning-Parity Experiment

## Purpose

E3 addresses the alternative explanation that the historical Backblaze
comparison may have favoured the specialized LSTM because its configuration
was more favourable than that of the homogeneous Transformer.

The purpose of E3 is therefore not to establish final test-set superiority.
It is to establish a prospective and equal-budget hyperparameter-selection
protocol for the two architectures using the corrected official Backblaze
2016 data pipeline.

## Frozen data and preprocessing

The experiment uses the corrected official 2016 Backblaze sequence artifact
produced in E1 and the frozen drive-level partition produced for E3.

The split contains:

- training: 56,821 drives, including 1,000 failed drives;
- validation: 12,176 drives, including 214 failed drives;
- test: 12,176 drives, including 214 failed drives.

The corresponding sequence counts are:

- training: 16,290,424 sequences, 6,343 positive;
- validation: 3,481,480 sequences, 1,375 positive;
- test: 3,477,593 sequences, 1,314 positive.

The test partition was not used during tuning or configuration selection.

Preprocessing statistics were estimated using training drives only.
Training-drive medians were used for missing-value imputation and the
StandardScaler parameters were estimated from training sequences only.

## Equal tuning budget

Each architecture received 12 prospectively frozen configurations.

Each configuration was trained with seeds 42, 43, and 44, giving:

- 36 LSTM runs;
- 36 Transformer runs;
- 72 runs in total.

The shared tuning dimensions were:

- learning rate: {3e-4, 5e-4, 1e-3, 2e-3};
- weight decay: {1e-5, 1e-4, 1e-3};
- dropout: {0.1, 0.2, 0.3};
- batch size: {128, 256}.

Architecture-specific dimensions were:

LSTM:
- hidden size {64, 128, 256};
- number of layers {1, 2}.

Transformer:
- d_model {64, 128, 256};
- number of layers {1, 2};
- attention heads {2, 4};
- feed-forward ratio {2x, 4x}.

The positive-class weight was not treated as a tunable hyperparameter.
For the frozen 50:1 tuning proxy, pos_weight was fixed at 50.0 for both
architectures.

## Shared training and checkpoint protocol

Both architectures used:

- AdamW;
- maximum 20 epochs;
- early-stopping patience of 5 epochs;
- ReduceLROnPlateau with factor 0.5 and patience 2;
- gradient clipping with norm 1.0;
- weighted binary cross-entropy;
- checkpoint selection by natural-prevalence validation PR-AUC.

The training proxy contained all 6,343 positive training sequences and
317,150 negative training sequences, giving 323,493 training sequences.

The same frozen proxy indices were used by both architectures.

The proxy was used only for training. Configuration ranking used the complete
natural-prevalence validation population of 3,481,480 sequences.

Validation F1 was used only to determine an operating threshold after the
best validation-PR-AUC checkpoint had been restored. It did not select the
checkpoint or configuration.

## Prospective selection rule

For each configuration, the configuration score was the arithmetic mean of
the best-checkpoint validation PR-AUC across seeds 42, 43, and 44.

The configuration with the highest mean was selected.

The frozen tie-breaking rule was:

1. lower validation PR-AUC standard deviation;
2. fewer parameters;
3. lexicographically smaller config_id.

The test partition was not accessed during this process.

## Run-completeness audit

All 72 prospectively specified runs completed successfully.

The audit established:

- expected run keys: 72;
- observed run keys: 72;
- missing runs: 0;
- unexpected runs: 0;
- integrity errors: 0.

All checked runs used:

- 323,493 proxy training sequences;
- the complete 3,481,480-sequence validation population;
- pos_weight = 50.0;
- no test access during tuning.

## Configuration-selection results

### Specialized LSTM

The selected configuration was **LSTM_03**.

Mean validation PR-AUC:

**0.0779338829**

Standard deviation:

**0.0031383074**

Its frozen hyperparameters were:

- learning rate: 3e-4;
- weight decay: 1e-5;
- dropout: 0.1;
- batch size: 256;
- hidden size: 128;
- recurrent layers: 1.

The model contains 78,721 trainable parameters.

The three seed-specific validation PR-AUC values were approximately:

- seed 42: 0.078349;
- seed 43: 0.080844;
- seed 44: 0.074609.

The mean selected epoch was approximately 1.67.

### Homogeneous Transformer

The selected configuration was **TR_12**.

Mean validation PR-AUC:

**0.0550262471**

Standard deviation:

**0.0030441137**

Its frozen hyperparameters were:

- learning rate: 1e-3;
- weight decay: 1e-4;
- dropout: 0.2;
- batch size: 128;
- d_model: 64;
- encoder layers: 2;
- attention heads: 2;
- feed-forward ratio: 2x.

The model contains 68,673 trainable parameters.

The three seed-specific validation PR-AUC values were approximately:

- seed 42: 0.056666;
- seed 43: 0.051514;
- seed 44: 0.056899.

The mean selected epoch was 16.0.

## Selection margins

For the LSTM, LSTM_03 exceeded runner-up LSTM_09 by approximately
0.000987 mean validation PR-AUC.

For the Transformer, TR_12 exceeded runner-up TR_08 by approximately
0.000962 mean validation PR-AUC.

Both differences exceeded the frozen 1e-6 tie threshold, so no tie-breaker
was invoked.

## Interpretation

E3 closes the tuning-parity concern for the corrected Backblaze experiment.

The historical comparison used fixed configurations and therefore could not
exclude the explanation that one architecture had benefited from a more
favourable configuration.

E3 removes that specific alternative explanation by giving the specialized
LSTM and homogeneous Transformer equal prospective tuning budgets, identical
training seeds, identical shared hyperparameter dimensions, the same training
proxy, the same full validation population, and the same configuration
selection criterion.

Under this equal-budget validation protocol, LSTM_03 was selected for the
specialized LSTM and TR_12 for the homogeneous Transformer.

E3 does **not** establish final test-set superiority and does not use the test
partition to select either model. Test behaviour and checkpoint-selection
stability are addressed separately in the subsequent validation experiments.

## E3 completion status

E3 status: **PASS**

- 24 required configuration summaries: PASS
- 12 configurations per architecture: PASS
- 3 seeds per configuration: PASS
- 72 total tuning runs: PASS
- equal prospective tuning budget: PASS
- natural-prevalence validation used for ranking: PASS
- one selected configuration per architecture: PASS
- test used for configuration selection: NO
- selected LSTM: LSTM_03
- selected Transformer: TR_12
