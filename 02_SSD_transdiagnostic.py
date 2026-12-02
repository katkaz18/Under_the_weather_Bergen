# =============================================================================
# "Under the Weather?" — Notebook 03c (03c-instability-SSD-transdiagnostic.ipynb)
# AFFECTIVE INSTABILITY, all participants pooled (no group terms)
#   Main:        SSD, Gamma GLMM (log link), SSD > 0
#   Sensitivity: log(SSD + 1), LMM (REML), keeps SSD = 0
# =============================================================================


# ── SECTION 1: setup and data ───────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = './work_weather/data/'
BASE     = './work_weather'

# Same weather predictors as the affect and diagnostic-group models
WEATHER_VARS = ['Temperature_lag1', 'SunshineDuration', 'Rain_lag1']

ema_complete = pd.read_csv(DATA_DIR + 'ema_analysis_ready.csv')
ema_complete = ema_complete[ema_complete['is_missing'] == False].copy()

# Sunshine/daylight to hours if stored in seconds
for col in ['SunshineDuration', 'DaylightDuration']:
    if col in ema_complete.columns and ema_complete[col].max() > 100:
        ema_complete[col] = ema_complete[col] / 3600
        print(f"{col} converted to hours")

print(f"Shape: {ema_complete.shape}")
print(f"Participants: {ema_complete['Participant'].nunique()}")


# ── SECTION 2: lags, SSD, centering, checks ────
ema_complete['FormTrigger_dt'] = pd.to_datetime(ema_complete['FormTrigger_dt'])

# Create lagged variables
ema_complete = ema_complete.sort_values(['Participant', 'FormTrigger_dt'])

# Lag-1 (previous EMA time point, ~72 minutes earlier)
ema_complete['Valence_lag1'] = ema_complete.groupby('Participant')['ValenceMoment'].shift(1)


# Weather lags (if available)
if 'Temperature2m' in ema_complete.columns:
    ema_complete['Temperature_lag1'] = ema_complete.groupby('Participant')['Temperature2m'].shift(1)
    ema_complete['Temperature_lag3'] = ema_complete.groupby('Participant')['Temperature2m'].shift(3)

if 'Rain' in ema_complete.columns:
    ema_complete['Rain_lag1'] = ema_complete.groupby('Participant')['Rain'].shift(1)

print("Lagged variables created.")

# SSD from the same previous prompt as the affect model's prior mood
ema_complete['SSD'] = (ema_complete['ValenceMoment'] - ema_complete['Valence_lag1']) ** 2

def center_within(df, variables, id_col='Participant'):
    """Person mean (_pm) and within-person deviation (_cw)."""
    df = df.copy()
    for v in variables:
        df[f'{v}_pm'] = df.groupby(id_col)[v].transform('mean')
        df[f'{v}_cw'] = df[v] - df[f'{v}_pm']
    return df

# Samples: all SSD (sensitivity) and SSD > 0 (Gamma)
ssd_all = ema_complete.dropna(subset=['SSD'] + WEATHER_VARS)[['Participant', 'SSD'] + WEATHER_VARS]
ssd_pos = ssd_all[ssd_all['SSD'] > 0].copy()

# Centering within each sample, so centered predictors average 0 per person in that sample
ssd_all = center_within(ssd_all, WEATHER_VARS)
ssd_pos = center_within(ssd_pos, WEATHER_VARS)
CW = [f'{v}_cw' for v in WEATHER_VARS]

print(f"SSD sample (all) : {len(ssd_all):,} obs | {ssd_all['Participant'].nunique()} participants")
print(f"SSD sample (> 0) : {len(ssd_pos):,} obs | {ssd_pos['Participant'].nunique()} participants")
print(f"SSD = 0          : {(ssd_all['SSD'] == 0).sum():,} ({(ssd_all['SSD'] == 0).mean()*100:.1f}%)")
print(f"Skewness SSD: {skew(ssd_all['SSD']):.2f} | log(SSD+1): {skew(np.log1p(ssd_all['SSD'])):.2f}")
print("\nSSD descriptives:")
print(ssd_all['SSD'].describe().round(2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(ssd_all['SSD'], bins=50, edgecolor='black', color='steelblue')
axes[0].set(xlabel='SSD', ylabel='Frequency', title='SSD')
axes[1].hist(np.log1p(ssd_all['SSD']), bins=50, edgecolor='black', color='coral')
axes[1].set(xlabel='log(SSD + 1)', ylabel='Frequency', title='log(SSD + 1)')
plt.tight_layout()
plt.show()


# ── SECTION 3: write data and R script → then run it in RStudio ─────────────
ssd_pos[['Participant', 'SSD'] + CW].to_csv(BASE + '/tmp_ssd_trans_pos.csv', index=False)
ssd_all[['Participant', 'SSD'] + CW].to_csv(BASE + '/tmp_ssd_trans_all.csv', index=False)
print(f"Data saved: {len(ssd_pos):,} rows (SSD > 0) | {len(ssd_all):,} rows (all SSD)")

rhs = " + ".join(CW)
r_code = f"""
library(lme4)
library(lmerTest)

BASE <- "{BASE}"
d_pos <- read.csv(paste0(BASE, "/tmp_ssd_trans_pos.csv"))
d_all <- read.csv(paste0(BASE, "/tmp_ssd_trans_all.csv"))
cat("N (SSD > 0):", nrow(d_pos), " | N (all SSD):", nrow(d_all), "\\n")

# === MAIN: SSD, Gamma GLMM (log link) ===
cat("\\n=== MAIN: SSD instability (Gamma GLMM) ===\\n")
m_gamma <- glmer(
    SSD ~ {rhs} + (1|Participant),
    data    = d_pos,
    family  = Gamma(link = "log"),
    control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
)
print(summary(m_gamma))
print(VarCorr(m_gamma))
c1 <- as.data.frame(coef(summary(m_gamma))); c1$Parameter <- rownames(c1)
write.csv(c1, paste0(BASE, "/results_ssd_trans_gamma.csv"), row.names = FALSE)

# === SENSITIVITY: log(SSD + 1), LMM (REML), keeps SSD = 0 ===
cat("\\n=== SENSITIVITY: log(SSD + 1) ===\\n")
m_log <- lmer(
    log1p(SSD) ~ {rhs} + (1|Participant),
    data = d_all, REML = TRUE
)
print(summary(m_log))
print(VarCorr(m_log))
c2 <- as.data.frame(coef(summary(m_log))); c2$Parameter <- rownames(c2)
write.csv(c2, paste0(BASE, "/results_ssd_trans_log.csv"), row.names = FALSE)

cat("\\nDone. Results saved to results_ssd_trans_gamma.csv and results_ssd_trans_log.csv\\n")
"""
with open(BASE + '/run_ssd_transdiagnostic.R', 'w') as f:
    f.write(r_code)
print(f"R script saved to: {BASE}/run_ssd_transdiagnostic.R")
print("Next step: open it in RStudio and run (Ctrl+Shift+Enter)")
# >>> Then run 02R_ssd_transdiagnostic_models.R in RStudio (same models + variance
#     components, allFit check and diagnostics). It replaces the script written here.


# ── SECTION 4: load results (after the R script) ────────────────────────────
def read_results(csv_path, model_label):
    df = pd.read_csv(csv_path)
    pcol = [c for c in df.columns if c.startswith('Pr(')][0]
    df = df.rename(columns={'Estimate': 'B', 'Std. Error': 'SE', pcol: 'p'})
    df['z'] = df['B'] / df['SE']
    df['Model'] = model_label
    return df[['Model', 'Parameter', 'B', 'SE', 'z', 'p']]

res_gamma = read_results(BASE + '/results_ssd_trans_gamma.csv', 'SSD (Gamma)')
res_log   = read_results(BASE + '/results_ssd_trans_log.csv',   'log(SSD + 1)')
all_results = pd.concat([res_gamma, res_log], ignore_index=True)

all_results['sig'] = all_results['p'] < 0.05

# Gamma: multiplicative change in expected SSD per unit above the person's average
all_results['Ratio'] = np.where(all_results['Model'] == 'SSD (Gamma)', np.exp(all_results['B']), np.nan)

print(all_results[all_results['Parameter'].isin(CW)]
      [['Model', 'Parameter', 'B', 'SE', 'z', 'p', 'sig', 'Ratio']]
      .round(4).to_string(index=False))

all_results.to_csv(BASE + '/results_ssd_transdiagnostic.csv', index=False)
print(f"\nResults saved to: {BASE}/results_ssd_transdiagnostic.csv")


# ── SECTION 5: figure ───────────────────────────────────────────────────────
# NOTE: this figure still has a z-statistic axis. If you put it in the paper,
# relabel the axis (the log model's value is actually t) or redraw with CIs.
VAR_COLORS = {'Temperature_lag1_cw': '#185FA5', 'SunshineDuration_cw': '#BA7517',
              'Rain_lag1_cw': '#0F6E56', 'DaylightDuration_cw': '#534AB7'}
VAR_LABELS = {'Temperature_lag1_cw': 'Temperature (lag 1)', 'SunshineDuration_cw': 'Sunshine duration',
              'Rain_lag1_cw': 'Rain (lag 1)', 'DaylightDuration_cw': 'Daylight duration'}

fig, axes = plt.subplots(1, 2, figsize=(13, 3 + 0.5 * len(CW)), sharey=True)
for ax, model_label in zip(axes, ['SSD (Gamma)', 'log(SSD + 1)']):
    d = all_results[(all_results['Model'] == model_label) & all_results['Parameter'].isin(CW)]
    d = d.set_index('Parameter').loc[CW[::-1]]
    y = range(len(d))
    for i, (p, z, s) in enumerate(zip(d.index, d['z'], d['sig'])):
        ax.barh(i, z, color=VAR_COLORS.get(p, 'gray'), alpha=0.88 if s else 0.40, height=0.6)
        if s:
            ax.annotate('*', (z + (0.15 if z >= 0 else -0.25), i), fontsize=14, va='center', fontweight='bold')
    ax.axvline(0, color='black', linewidth=1.0)
    for x in (1.96, -1.96):
        ax.axvline(x, color='gray', linewidth=0.8, linestyle='--', alpha=0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels([VAR_LABELS.get(p, p) for p in d.index], fontsize=10)
    ax.set_xlabel('z-statistic', fontsize=10)
    ax.set_title(model_label, fontsize=11, fontweight='bold')
    ax.set_xlim(-6, 6)
    ax.grid(axis='x', alpha=0.2)

fig.suptitle('Affective instability (SSD) — transdiagnostic, within-person weather effects\n'
             '* = p < .05', fontsize=12, fontweight='bold')
plt.tight_layout()
import os
os.makedirs(BASE + '/figs', exist_ok=True)
plt.savefig(BASE + '/figs/fig_ssd_transdiagnostic.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"Saved: {BASE}/figs/fig_ssd_transdiagnostic.png")
