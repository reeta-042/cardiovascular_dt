# CardioSynx Dual-Model Benchmark Workflow

This package benchmarks **both shipped CardioSynx models** through their exact production serving paths (pure-NumPy `.npz` weights + Bayesian fusion + exact forward-Euler 2-element Windkessel ODE) so evaluation numbers match live API inference with zero train/serve skew:

- **`cardiosynx_sensor`** (`cardiosynx_sensor_weights.npz`) — sensor-only ECG/PPG path (`twin.sensor_observation.features_to_theta`)
- **`cardiosynx_prior_aware`** (`cardiosynx_weights.npz`) — paired ECG/PPG + EHR prior path (`twin.sensor_observation.features_and_prior_to_theta`)
- Reference baselines evaluated alongside them: **`population_mean`** (constant mean floor), **`prior_only`** (EHR/cuff prior alone), and **`bayesian_fusion`** (`fusion.bayesian_fusion.fuse`).

Every run computes **segment-level & patient-aggregated** RMSE, MAE/MAD, Mean Bias (ME), SDE, Pearson *r*, Spearman ρ, 95% bootstrap CIs, **IEEE 1708a-2019** grades (`A ≤ 5`, `B ≤ 6`, `C ≤ 7`, `D > 7 mmHg` MAD), **AAMI/ESH/ISO 81060-2** statistical criteria (`|ME| ≤ 5` and `SDE ≤ 8 mmHg`), **BHS** grades, **AHA/ACC systolic BP-band stratification**, patient-leakage verification, and (when `theta_true` is present) non-clinical `[R, C, HR, SV]` recovery checks.

Reports are written to `artifacts/benchmarks/` (gitignored) as both timestamped JSON (with SHA-256 model fingerprints) and Markdown tables.

---

## 1. Quick Start (Built-In Suites — Runs Today)

```bash
# Run all 3 built-in suites (real MIMIC-BP CalFree, real MIMIC-BP CalBased, synthetic cohort_v1)
python -m benchmark.run_benchmark --suite all --fail-on-leakage

# Fast dry run on 30 patients
python -m benchmark.run_benchmark --suite mimic_bp_calfree mimic_bp_calbased --max-patients 30

# Paired synthetic cohort ablation only (includes [R, C, HR, SV] recovery)
python -m benchmark.run_benchmark --suite cohort_v1
```

---

## 2. Plugging In External Benchmarks

Drop downloaded or converted external files under `data/external/` (already gitignored).

### A. Charlton 1D Navier-Stokes PWDB (Breaks the 0D Inverse Crime)
Export virtual subjects from PWDB (Zenodo DOI `10.5281/zenodo.2633174`) to a `.npz` containing:
- `ecg` `(N, T)` and `ppg` `(N, T)` + `fs` (e.g., `125.0`), **or** precomputed `features` `(N, 12)`
- `sbp` `(N,)` and `dbp` `(N,)` (or `labels_bp` `(N, 2)`)
- Optional ground-truth latent vectors: `hr`, `R`, `C`, `SV` (or `theta_true` `(N, 4)`)
- Optional calibration priors: `prior_sbp`, `prior_dbp`, `age`

```bash
python -m benchmark.run_benchmark --suite pwdb --data-path data/external/pwdb.npz --tag pwdb_1d
```

### B. PulseDB (`CalFree` and `CalBased` Real ECG + PPG + ABP)
Convert a PulseDB subset (`CalFree_Test_Subset.mat` or `CalBased_Test_Subset.mat`) to `.npz` with `Signals` `(N, 3, T)` (or `ecg`/`ppg`), `SBP`, `DBP`, `Subj_Name` (and optional `Age`, `Gender`, `fs=125`):

```bash
python -m benchmark.run_benchmark --suite pulsedb_calfree --data-path data/external/pulsedb_calfree.npz --tag pulsedb_cf
python -m benchmark.run_benchmark --suite pulsedb_calbased --data-path data/external/pulsedb_calbased.npz --tag pulsedb_cb
```

### C. ESP32 + ADS1292R + MAX30102 Hardware Pilot (With Skin-Tone Equity)
Create a manifest CSV (e.g. `data/hardware_pilot/manifest.csv`) pointing to either native **`CTB1` `.bin` packets** directly from the sensor box or `.npz` files (`ecg`, `ppg`, `fs`):

```csv
patient_id,ref_sbp,ref_dbp,ref_hr,prior_sbp,prior_dbp,prior_hr,age,sex,smoker,fitzpatrick_skin_tone,waveform_path,fs
P001,138,86,74,140,88,72,52,F,false,V,packets/p001_v2.bin,125
P002,118,76,68,120,78,70,34,M,false,VI,packets/p002_v2.npz,125
```

```bash
python -m benchmark.run_benchmark --suite hardware --data-path data/hardware_pilot/manifest.csv --tag hw_pilot_v1
```

When `fitzpatrick_skin_tone` is provided, the JSON report automatically includes subgroup MAE/RMSE/bias breakdowns to catch optical PPG pigmentation drift early.

---

## 3. Important Scientific Guardrails
1. **Never treat same-simulator `cohort_v1` as clinical validation** — it verifies algorithmic behavior only.
2. **Always check `sensor_only` vs. `population_mean`** on `CalFree` splits, and **`bayesian_fusion` / `cardiosynx_prior_aware` vs. `prior_only`** on `CalBased` / paired EHR splits.
3. **Always run with `--fail-on-leakage`** whenever train and test patient IDs are available so no subject crosses splits.
