# Sim-to-Real Classification of Energy-Waste Risk in GPU Datacenters

[Português](README.pt-BR.md)

Code, synthetic data and results for the paper *"Sim-to-Real Classification of Energy-Waste Risk in GPU Datacenters: From Calibrated Synthetic Telemetry to Marconi100"*, submitted to IEEE ICIT 2027, special session SS7 (AI-Enabled Applications and Digital Twins in Industry 4.0 and Beyond).

Authors: Gregory Gabriel Ozaki Coelho, Severino Alexandrino de Souza Neto, Wamberson Pacheco Araújo, Brayner Santana Brito, Ana Paula Guimarães Xavier, Gabriel Batista dos Santos, Kaio Sobral Moreira, Gustavo Pinheiro de Souza. ICET, Federal University of Amazonas (UFAM), Itacoatiara, Brazil.

The submitted version is tagged `icit2027-submissao`.

## What this is

GPU datacenters waste energy on reserved but idle GPUs, nodes powered without jobs, and jobs that fail after hours of work. Experts can describe this as rules, but rules break when telemetry is missing or noisy, and no labeled data exist to learn a replacement.

This repository:

1. **Generates synthetic node-hour telemetry** for a GPU node (4× NVIDIA V100). It samples eight latent operating scenarios and derives sensor readings from empirical physical relations fitted on real Marconi100 (M100) data.
2. **Labels each node-hour** as low, moderate or high risk with a transparent point-based rule index (R1–R7). The same code labels synthetic and real data.
3. **Trains classifiers only on synthetic data** and applies them, without retraining, to 1.36 million real node-hours of M100 (June 2022 for calibration, July 2022 held out).
4. **Compares rules, rules with median or physics-based fallbacks, and the classifier** under lost sensor groups and sensor noise.
5. Adds explainability, a node × hour fleet risk map and a what-if bound on the energy recoverable by releasing idle reserved GPUs.

### Main results

| | June (calibration) | July (held out) |
|---|---|---|
| Random Forest macro-F1, trained on 10k synthetic instances [95% CI] | 0.938 [0.929, 0.945] | 0.954 [0.950, 0.958] |
| High-risk recall | 0.91 | 0.91 |

- The synthetic set performs comparably to 1,000–3,000 real labels.
- Calibration and scenario priors drive the transfer: the uncalibrated generator gets 0.473.
- When a sensor group is lost, rules with a physics-based fallback are best. Under sensor noise of 10% or more, the classifier is best.
- Releasing idle reserved GPUs would recover at most 0.7–5 MWh per month (≤ 1.1% of node energy), depending on the assumed idle draw.

## Repository layout

```
src/generator/      synthetic generator (v2 calibrated, v1 uncalibrated), config.yaml, risk index
src/preprocessing/  download of M100 ExaData from Zenodo and node-hour aggregation
src/models/         training, evaluation and every analysis in the paper
data/synthetic/     synthetic datasets (v1 and v2) with summaries
results/tables/     result tables (June at the top level, July in 22-07/)
results/figures/    figures
paper/              LaTeX source (IEEEtran): main.tex (English, submitted), main_pt.tex (Portuguese, for review)
docs/               generator specification
```

`data/raw/` and `data/interim/` are not committed. The M100 data is downloaded from Zenodo.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the paper

All commands run from the repository root.

**1. Synthetic data** (already committed; this regenerates it bit-identically, sha256 `bc630d105e16…`):

```bash
python src/generator/generate.py --out data/synthetic/synthetic_v2.csv
```

**2. Real data (M100 ExaData, Zenodo).** The downloader reads only the needed files from inside the remote `.tar` (about 4.5 GB per month):

```bash
FILTROS="cpu_idle load_one _power_usage _gpu_utilization _gpu_temp _fb_used _fb_total power_management_limit metric=ambient metric=fan0_0 metric=total_power job_info_marconi100 Compressor_Utilization weather_pub/metric=temp"
for MES in 22-06 22-07; do
  python src/preprocessing/tar_remoto.py baixar $MES data/raw $FILTROS
  python src/preprocessing/preprocess_m100.py --mes $MES
done
```

**3. Analyses.** For July, add `--real data/interim/m100_22-07_node_hour.csv --out results/tables/22-07` (or `.../22-07/revisao` for `revisao2.py`).

| Script | Paper |
|---|---|
| `src/models/train_eval.py` | Table II (transfer, synthetic CV) |
| `src/models/bootstrap_ci.py` | 95% node-bootstrap CIs |
| `src/models/baselines_lc.py` | shallow baselines, learning curve (Fig. 1), paired upper bound |
| `src/models/errors_by_rule.py` | per-class metrics, errors by rule |
| `src/models/generator_ablation.py` | Table III (generator ablation) |
| `src/models/fit_quality.py` | R² and RMSE of the generator relations |
| `src/models/rules_vs_ml.py` | Table IV (rules, fallbacks, classifier under degraded telemetry) |
| `src/models/sensitivity_thresholds.py` | threshold sensitivity (±20%) |
| `src/models/revisao2.py` | operational model, high cutoff, calibration, paired RF vs. XGBoost, what-if sensitivity |
| `src/models/explain.py` | permutation importance, SHAP, sensor-group ablation |
| `src/models/extras.py` | fleet risk map (Fig. 2), what-if savings, upper bound |

Thresholds and physical coefficients live in `src/generator/config.yaml`. To adapt the pipeline to another facility, refit them from that facility's own telemetry.

## Data

- **M100 ExaData**: A. Borghesi et al., "M100 ExaData: a data collection campaign on the CINECA's Marconi100 Tier-0 supercomputer", *Scientific Data* 10, 288 (2023). Monthly archives on Zenodo (June 2022: record 7590555; July 2022: record 7590565), under their own license.
- **Synthetic data** in `data/synthetic/` is produced by this repository.

## Citation

If you use this code, please cite the paper (reference to be updated after the review):

```
G. G. O. Coelho et al., "Sim-to-Real Classification of Energy-Waste Risk in GPU Datacenters:
From Calibrated Synthetic Telemetry to Marconi100," submitted to IEEE ICIT 2027.
```
