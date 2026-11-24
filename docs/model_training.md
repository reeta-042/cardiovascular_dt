# Model training

All training is CPU-only MindSpore 2.9 with NumPy pinned to 1.26.x.

## Artifacts

| Artifact | Script | Data | Status |
|---|---|---|---|
| `phi_M_surrogate.ckpt` | `training/train_surrogate.py` | synthetic Windkessel theta->pressures | research-only |
| `backbone_features_best.ckpt` | `training/train_sensor_model.py` | synthetic pretraining + real held-out BP fine-tuning | research-only |
| `prior_aware_synthetic.ckpt` | `training/train_prior_aware_model.py` | synthetic features + synthetic EHR priors | synthetic-only |
| `sensor_cohort.ckpt` | `training/train_prior_aware_cohort.py` | paired synthetic ECG/PPG/EHR cohort | synthetic-only |
| `prior_aware_cohort.ckpt` | `training/train_prior_aware_cohort.py` | paired synthetic ECG/PPG/EHR cohort | synthetic-only |

`training/models.py` is the single source of model definitions
(`SurrogateNet`, `FeatureBackbone`, `Backbone`, `PriorAwareFeatureBackbone`)
and physiological ranges imported from the production solver.

## Pipeline

1. **Surrogate (phi_M)** maps normalized `theta = [R, C, HR, SV]` to
   `[SBP, DBP, MAP, PP]`. It is used for training/evaluation only; inference
   uses the exact solver.
2. **Sensor backbone** consumes the 12 ECG/PPG features from
   `sensor/feature_extraction.py`. Synthetic pretraining provides true R/C/SV
   supervision, then real BP fine-tuning anchors pressures while a
   regularization term prevents the R/C/SV sensitivity from collapsing.
3. **Prior-aware model** consumes
   `[12 features z-scored, prior mean in [0,1], prior std / theta span,
   prior quality]` (21 inputs) and predicts `theta`. It is a research model
   because the available paired cohort is synthetic.

### Paired synthetic cohort baseline

`data/synthetic/cohort_v1` contains 120 synthetic patients and 359 visits.
Each row contains ECG, PPG, EHR/static fields, noisy measured BP/HR, an EHR
prior produced through the normal `compile_ehr_record -> build_ehr_prior`
path, and latent theta/pressure truth used for evaluation. Patient IDs are
grouped across train/validation/test.

Run the paired baseline with:

```bash
python training/train_prior_aware_cohort.py --cohort-dir data/synthetic/cohort_v1
```

This trains both the sensor-only cohort model and the 21-input prior-aware
model, and compares them with sensor-only, prior-only, and Bayesian-fusion
baselines. The resulting `prior_aware_cohort.ckpt` and
`prior_aware_cohort_metrics.json` are the synthetic feasibility baseline.

## Splits and leakage

- Real training uses `training/splits.grouped_split`, splitting by
  `patient_ids` so no patient crosses train/val/test.
- The synthetic dataset has no patient identity, so
  `training/splits.index_split` is used and every result is labelled
  `synthetic_only`. This is an acknowledged limitation, not a hidden one.
- Normalization statistics are saved with the checkpoint
  (`deploy_feature_stats.npz`, `phi_M_norm_stats.npz`) and are versioned via
  their artifact entry in `deployment/artifact_loader.py`.

## Prior-aware experiment

```bash
python training/train_prior_aware_model.py --epochs 80 --batch-size 256 --lr 2e-3
```

What it does:
1. loads `synthetic_wave_features.npz` (features + true theta);
2. builds truth bridge variables with the exact numerical solver;
3. generates an oracle-plus-noise synthetic prior whose sigma shrinks with
   quality (quality uniform in `[0.25, 0.95]`);
4. trains a sensor-only baseline and the prior-aware model with the same
   architecture depth, epochs, and seed policy;
5. evaluates sensor-only, prior-only, Bayesian fusion, and prior-aware arms
   through the frozen phi_M surrogate on plausible test samples;
6. writes `prior_aware_synthetic.ckpt` and
   `prior_aware_synthetic_metrics.json`.

The metrics JSON always includes:

```json
{
  "validation_status": "synthetic_only",
  "clinical_retraining_status": "blocked_missing_real_paired_ehr_sensor_data"
}
```

## Reproducing the differentiable-physiology gate

`physiology/differentiable_windkessel.py` reads production constants through
`physiology.numerical_windkessel` at call time, so tests can shrink the grid
without editing production code. Gate 7 tests compare values and
finite-difference gradients and take about 105 seconds.

## What must not be claimed

- The prior-aware checkpoint is not a clinical model.
- Synthetic improvement does not establish clinical performance or guarantee
  transfer to real EHR data.
- Real paired EHR + ECG/PPG data is still required for clinical retraining.
- R/C/SV carry `validated=false` in every report.
