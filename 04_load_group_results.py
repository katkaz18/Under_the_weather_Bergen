# =============================================================================
# "Under the Weather?" —load diagnostic-group results
# Run AFTER run_models.R. Creates all_results, used by the forest plots.
# =============================================================================
import pandas as pd
import numpy as np

BASE = "./work_weather"

# ── Load results from R output CSVs ──────────────────────────────────────────
def read_results(csv_path, model_label, outcome):
    """Read lme4 coefficients from CSV written by R."""
    df = pd.read_csv(csv_path)
    pcol = [c for c in df.columns if c.startswith('Pr(')][0]
    df = df.rename(columns={'Estimate': 'B', 'Std. Error': 'SE', pcol: 'p'})
    df['z']       = df['B'] / df['SE']
    df['Model']   = model_label
    df['Outcome'] = outcome
    df['sig']     = df['p'] < 0.05

    WEATHER = ['Temperature_lag1_cw', 'SunshineDuration_cw', 'Rain_lag1_cw']
    def ptype(p):
        p = str(p)
        if ':' in p:                       return 'exploratory_interaction'
        if any(w in p for w in WEATHER):   return 'weather_primary'
        if 'DiagnosticGroup' in p:         return 'group_main'
        if 'Intercept' in p:               return 'intercept'
        return 'covariate'
    df['Type'] = df['Parameter'].apply(ptype)
    return df

m1 = read_results(BASE + "/results_model1.csv", "Model 1", "Valence")
m2 = read_results(BASE + "/results_model2.csv", "Model 2", "SSD (Gamma)")
all_results = pd.concat([m1, m2], ignore_index=True)

print("\n── Weather main effects (uncorrected p) ───────────────────")
w = all_results[all_results["Type"] == "weather_primary"]
print(w[["Model","Parameter","B","SE","z","p","sig"]].round(3).to_string(index=False))

print("\n── Group main effects vs HC ────────────────────────────────")
g = all_results[all_results["Type"] == "group_main"]
print(g[["Model","Parameter","B","SE","z","p","sig"]].round(3).to_string(index=False))

print("\n── Exploratory: Group × Weather interactions ───────────────")
i = all_results[all_results["Type"] == "exploratory_interaction"]
print(i[["Model","Parameter","B","SE","z","p","sig"]].round(3).to_string(index=False))
