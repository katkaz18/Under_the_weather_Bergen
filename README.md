# "Under the Weather?" — analysis code
Weather has long been hypothesized to influence momentary affect, but evidence from intensive longitudinal designs is limited, particularly in clinical populations characterized by emotional dysregulation. This study, conducted in a city characterized by high rainfall, examined within-person associations between weather and momentary affect and its fluctuations in adults with ADHD, bipolar disorder (BD), borderline personality disorder (BPD), and healthy controls (HC).

## Order to run

| # | File | What it does |
|---|------|--------------|
| 1 | `01_primary_valence_models.py` | Model 1b (one weather variable at a time) and the full centered model (manuscript Model 1, `result_2_cw`) |
| 2 | `02_SSD_transdiagnostic.py` | Transdiagnostic instability: SSD → gamma GLMM (SSD > 0) + log(SSD + 1) sensitivity; writes `run_ssd_transdiagnostic.R` |
| 2R | `02R_ssd_transdiagnostic_models.R` | Run in R after sections 1–3 of script 2: gamma GLMM and log(SSD + 1) models, variance components, gamma dispersion |
| 3 | `03_diagnostic_group_models.py` | Data for the exploratory diagnostic-group models (lags, SSD, person-mean centering); writes `tmp_valence.csv` and `tmp_ssd.csv`; analysis-sample checks (observations per group, included vs excluded) |
| 3R | `03R_group_models.R` | Run in R after script 3: group models (valence lmer + SSD gamma GLMM with allFit), log(SSD + 1) group sensitivity model |
| 4 | `04_load_group_results.py` | Reads the R output into `all_results` |
| 5 | `05_forest_plots_group_models.py` | Figures 4 and 5: coefficients with 95% CI |
| 6 | `06_Table1_and_included_vs_excluded.R` | Table 1 (49), included vs excluded (49 vs 44) |
| 8 | `08_fixed_effects_tables.R` | Fixed-effect tables as Word files for Model 1, transdiagnostic SSD, group models |
| 9 | `09_analysis_sample.py` | Analysis sample: observations per diagnostic group, included vs excluded (49 vs 44) |

## Data
The data are not included in this repository because they contain sensitive health information and GPS-derived location data.
