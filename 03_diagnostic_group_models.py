# =============================================================================
# "Under the Weather?"
# DIAGNOSTIC-GROUP ANALYSIS: data preparation (lags, SSD, person-mean centering)
# and analysis-sample checks. Writes tmp_valence.csv and tmp_ssd.csv for
# 03R_group_models.R and 06_Table1_and_included_vs_excluded.R.
# Then run 03R_group_models.R in RStudio.
# =============================================================================

# ── Diagnostic-group analysis: data (same lags + person-mean centering) ──
import pandas as pd
import numpy as np

BASE     = "./work_weather"
DATA_DIR = BASE + "/data/"
WEATHER_VARS = ['Temperature_lag1', 'SunshineDuration', 'Rain_lag1']

ema_complete = pd.read_csv(DATA_DIR + 'ema_analysis_ready.csv')
ema_complete = ema_complete[ema_complete['is_missing'] == False].copy()

for col in ['SunshineDuration', 'DaylightDuration']:
    if col in ema_complete.columns and ema_complete[col].max() > 100:
        ema_complete[col] = ema_complete[col] / 3600

# Create lagged variables (identical to notebook 03)
ema_complete['FormTrigger_dt'] = pd.to_datetime(ema_complete['FormTrigger_dt'])
ema_complete = ema_complete.sort_values(['Participant', 'FormTrigger_dt'])
ema_complete['Valence_lag1']     = ema_complete.groupby('Participant')['ValenceMoment'].shift(1)
ema_complete['Temperature_lag1'] = ema_complete.groupby('Participant')['Temperature2m'].shift(1)
ema_complete['Rain_lag1']        = ema_complete.groupby('Participant')['Rain'].shift(1)

# SSD from the same previous prompt
ema_complete['SSD'] = (ema_complete['ValenceMoment'] - ema_complete['Valence_lag1']) ** 2

def center_within(df, variables, id_col='Participant'):
    df = df.copy()
    for v in variables:
        df[f'{v}_pm'] = df.groupby(id_col)[v].transform('mean')
        df[f'{v}_cw'] = df[v] - df[f'{v}_pm']
    return df

req = ['Participant', 'DiagnosticGroup', 'ValenceMoment', 'SSD'] + WEATHER_VARS
data_ul = ema_complete.dropna(subset=req)[req].copy()
data_ssd    = data_ul[data_ul['SSD'] > 0].copy()

# Person-mean centering within each sample
data_ul = center_within(data_ul, WEATHER_VARS)
data_ssd    = center_within(data_ssd, WEATHER_VARS)
CW = [f'{v}_cw' for v in WEATHER_VARS]

print(f"Valence dataset : {len(data_ul):,} obs | {data_ul['Participant'].nunique()} participants")
print(f"SSD dataset     : {len(data_ssd):,} obs | {data_ssd['Participant'].nunique()} participants")
print("Participants per group:")
print(data_ul.groupby('DiagnosticGroup')['Participant'].nunique().to_string())

# Write data
cols = ['Participant', 'DiagnosticGroup', 'ValenceMoment', 'SSD'] + CW
data_ul[cols].to_csv(BASE + "/tmp_valence.csv", index=False)
data_ssd[cols].to_csv(BASE + "/tmp_ssd.csv", index=False)


# ────────────────────────────────────────────────────────────────────────────
# OBSERVATIONS PER DIAGNOSTIC GROUP IN THE ANALYSIS SAMPLE 
# ────────────────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np

BASE = "./work_weather"
v = pd.read_csv(BASE + "/tmp_valence.csv")

obs_by_group = v.groupby('DiagnosticGroup').agg(
    participants=('Participant', 'nunique'),
    observations=('Participant', 'size'))
obs_by_group.loc['Total'] = obs_by_group.sum()
print(obs_by_group)


# ────────────────────────────────────────────────────────────────────────────
# INCLUDED (49) vs EXCLUDED (44), quick Python check 
# The Word table comes from 06_Table1_and_included_vs_excluded.R.
# ────────────────────────────────────────────────────────────────────────────
DATA_DIR = './work_weather/data/'
ema = pd.read_csv(DATA_DIR + 'ema_analysis_ready.csv')

ema['pid'] = ema['Participant'].astype(str).str.lower().str.strip()
ema['missing'] = ema['is_missing'].astype(str).str.lower().eq('true')
included_ids = set(v['Participant'].astype(str).str.lower().str.strip())

part = ema.groupby('pid').agg(
    DiagnosticGroup=('DiagnosticGroup', 'first'),
    gender=('gender', 'first'),
    scheduled=('missing', 'size'),
    answered=('missing', lambda x: (~x).sum()),
    mean_valence=('ValenceMoment', 'mean')).reset_index()
part['compliance_pct'] = part['answered'] / part['scheduled'] * 100
part['Sample'] = np.where(part['pid'].isin(included_ids), 'Included', 'Excluded')

print(f"Participants total: {len(part)} | matched as included: {part['Sample'].eq('Included').sum()}")
print(part['Sample'].value_counts())

print("\nDiagnostic group, n (%):")
ct = pd.crosstab(part['DiagnosticGroup'], part['Sample'])
print(ct.astype(str) + ' (' + (pd.crosstab(part['DiagnosticGroup'], part['Sample'], normalize='columns') * 100).round(1).astype(str) + '%)')

print("\nGender, n (%):")
ct = pd.crosstab(part['gender'], part['Sample'])
print(ct.astype(str) + ' (' + (pd.crosstab(part['gender'], part['Sample'], normalize='columns') * 100).round(1).astype(str) + '%)')

print("\nPerson-level means (SD):")
for var in ['compliance_pct', 'answered', 'mean_valence']:
    s = part.groupby('Sample')[var].agg(['mean', 'std']).round(2)
    print(var); print(s)
