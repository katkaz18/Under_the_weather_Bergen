# =============================================================================
# "Under the Weather?"
# PRIMARY MODEL: momentary valence ("Model 1" in the manuscript = the full
# weather model), all time-varying predictors person-mean centered, 
# statsmodels MixedLM (REML), random intercept per participant.
# =============================================================================

# ────────────────────────────────────────────────────────────────────────────
# SETUP — imports 
# ────────────────────────────────────────────────────────────────────────────
# Core imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Statistical modeling
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLM

import os
from IPython.display import display

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

pd.set_option('display.max_columns', None)
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

import warnings
warnings.filterwarnings('ignore')


# ────────────────────────────────────────────────────────────────────────────
# LOAD DATA 
# ────────────────────────────────────────────────────────────────────────────
# Load data
DATA_DIR = './work_weather/data/'

try:
    ema_df = pd.read_csv(DATA_DIR + 'ema_analysis_ready.csv')
    print("Loaded analysis-ready data from Notebook 02")
except FileNotFoundError:
    try:
        ema_df = pd.read_csv(DATA_DIR + 'ema_cleaned.csv')
        print("Loaded cleaned data from Notebook 01")
    except FileNotFoundError:
        ema_df = pd.read_csv(DATA_DIR + 'DynAMoND_Bergen_Forms_18.02.csv')
        print("Loaded raw EMA data - will need preprocessing")

# Load participant data
participants_df = pd.read_csv(DATA_DIR + 'diagnosis_gender_part_23.02.csv')

print(f"\nEMA data shape: {ema_df.shape}")
print(f"Participants: {ema_df['Participant'].nunique()}")


# ────────────────────────────────────────────────────────────────────────────
# PREPARE DATA, answered prompts only 
# ────────────────────────────────────────────────────────────────────────────
# Prepare data if not already processed
if 'FormTrigger_dt' not in ema_df.columns:
    ema_df['FormTrigger_dt'] = pd.to_datetime(ema_df['FormTrigger'], errors='coerce')
    ema_df['FormTrigger_hour'] = ema_df['FormTrigger_dt'].dt.hour
    ema_df['FormTrigger_dayofweek'] = ema_df['FormTrigger_dt'].dt.dayofweek
    ema_df['is_weekend'] = ema_df['FormTrigger_dayofweek'].isin([5, 6]).astype(int)

# Create missing indicator if not present
if 'is_missing' not in ema_df.columns:
    if 'IsMissing' in ema_df.columns:
        ema_df['is_missing'] = ema_df['IsMissing'].fillna(False)
    else:
        ema_df['is_missing'] = ema_df['ValenceMoment'].isna()

# Filter to complete cases for analysis
ema_complete = ema_df[ema_df['is_missing'] == False].copy()
print(f"\nComplete cases for analysis: {len(ema_complete):,}")


# ────────────────────────────────────────────────────────────────────────────
# WEATHER VARIABLES + sunshine/daylight to hours 
# Run ONCE: re-running divides by 3600 a second time.
# ────────────────────────────────────────────────────────────────────────────
# Check available weather variables
weather_vars = ['Temperature2m', 'CloudCover', 'Rain', 'Precipitation', 
                'RelativeHumidity2m', 'WindSpeed10m', 'DaylightDuration', 'SunshineDuration', 'PrecipitationSum',
               'RainSum', 'Temperature2mMean']
available_weather = [v for v in weather_vars if v in ema_complete.columns]

#converting sunshine and daylight duration to hours
ema_complete['SunshineDuration'] = ema_complete['SunshineDuration'] / 3600
ema_complete['DaylightDuration'] = ema_complete['DaylightDuration'] / 3600

print(f"Available weather variables: {available_weather}")


# ────────────────────────────────────────────────────────────────────────────
# LAGGED VARIABLES 
# Lags over ANSWERED prompts within participant. Affect_lag1 = prior valence
# ────────────────────────────────────────────────────────────────────────────
# Create lagged variables
ema_complete = ema_complete.sort_values(['Participant', 'FormTrigger_dt'])

# Lag-1 (previous EMA time point, ~72 minutes earlier)
ema_complete['Affect_lag1'] = ema_complete.groupby('Participant')['ValenceMoment'].shift(1)

# Weather lags (if available)
if 'Temperature2m' in ema_complete.columns:
    ema_complete['Temperature_lag1'] = ema_complete.groupby('Participant')['Temperature2m'].shift(1)
    ema_complete['Temperature_lag3'] = ema_complete.groupby('Participant')['Temperature2m'].shift(3)

if 'Rain' in ema_complete.columns:
    ema_complete['Rain_lag1'] = ema_complete.groupby('Participant')['Rain'].shift(1)

print("Lagged variables created.")
print(f"Variables with lag1: Valence, Temperature, CloudCover, Rain and more")
print(f"Variables with lag3: Valence, Temperature")

# Model data: answered prompts with current and prior valence 
required_cols = ['ValenceMoment', 'Affect_lag1', 'Participant']
model_data = ema_complete.dropna(subset=required_cols).copy()
print(f"\nObservations for modeling: {len(model_data):,}")
print(f"Participants: {model_data['Participant'].nunique()}")


# ────────────────────────────────────────────────────────────────────────────
# PERSON-MEAN CENTERING + MODEL 1b (centered, one weather variable at a time) + FULL MODEL (centered) = manuscript Model 1 
# ────────────────────────────────────────────────────────────────────────────
# ── Person-mean centering ──────────────────────────────────────────
def center_within(df, variables, id_col='Participant'):
    """Split each predictor into person mean (_pm) and within-person deviation (_cw)."""
    df = df.copy()
    for v in variables:
        df[f'{v}_pm'] = df.groupby(id_col)[v].transform('mean')
        df[f'{v}_cw'] = df[v] - df[f'{v}_pm']
    return df

weather_predictors = ['Temperature_lag1', 'Rain_lag1', 'SunshineDuration', 'DaylightDuration']
all_predictors = ['Affect_lag1'] + weather_predictors

# Same analysis sample as before (rows complete on outcome + all predictors)
model_data_cw = model_data.dropna(subset=['ValenceMoment', 'Participant'] + all_predictors).copy()
model_data_cw = center_within(model_data_cw, all_predictors)

# Check: within-person means of centered predictors should be ~0
print("Max |person mean| of centered predictors (should be ~0):")
print(model_data_cw.groupby('Participant')[[f'{v}_cw' for v in all_predictors]].mean().abs().max())
print(f"\nObservations: {len(model_data_cw):,} | Participants: {model_data_cw['Participant'].nunique()}")


# ── Model 1b: one weather predictor per model, centered ────────────
summary_rows = []
for var in weather_predictors:
    formula = f"ValenceMoment ~ Affect_lag1_cw + {var}_cw"
    result = smf.mixedlm(formula, data=model_data_cw,
                         groups=model_data_cw['Participant']).fit(reml=True)
    print("\n" + "="*60)
    print(f"MODEL 1b (centered): {var}")
    print(f"Formula: {formula} + (1|Participant)")
    print("="*60)
    print(result.summary())

    ci = result.conf_int().loc[f'{var}_cw']
    summary_rows.append({'Predictor': f'{var}_cw',
                         'Coef': result.fe_params[f'{var}_cw'],
                         'SE': result.bse_fe[f'{var}_cw'],
                         'CI_lower': ci[0], 'CI_upper': ci[1],
                         'p-value': result.pvalues[f'{var}_cw']})

display(pd.DataFrame(summary_rows).set_index('Predictor').round(4))


# ── Model 2: all weather predictors together, centered ─────────────
formula_2_cw = "ValenceMoment ~ " + " + ".join(f'{v}_cw' for v in all_predictors)
result_2_cw = smf.mixedlm(formula_2_cw, data=model_data_cw,
                          groups=model_data_cw['Participant']).fit(reml=True)
print("\n" + "="*60)
print("MODEL 2 (centered)")
print(f"Formula: {formula_2_cw} + (1|Participant)")
print("="*60)
print(result_2_cw.summary())


# ────────────────────────────────────────────────────────────────────────────
# VARIANCE COMPONENTS of the full centered model
# ────────────────────────────────────────────────────────────────────────────
res = result_2_cw   # <- replace with your centered full model

group_var = res.cov_re.iloc[0, 0]
resid_var = res.scale
print("Full weather model (valence, centered)")
print(f"  Participant variance: {group_var:.2f} (SD {np.sqrt(group_var):.2f})")
print(f"  Residual variance:    {resid_var:.2f} (SD {np.sqrt(resid_var):.2f})")
print(f"  ICC:                  {group_var / (group_var + resid_var):.3f}")


# ────────────────────────────────────────────────────────────────────────────
# FIGURE: fixed effects of the full centered model, 95% CI 
# (2) figure saved to figs/fig_model1_centered_fixed_effects.png.
# ────────────────────────────────────────────────────────────────────────────
# Extract and visualize fixed effects
if result_2_cw is not None:
    # Get coefficients and confidence intervals
    coef_df = pd.DataFrame({
        'Coefficient': result_2_cw.fe_params,
        'Std Error': result_2_cw.bse_fe,
        'p-value': result_2_cw.pvalues
    })
    coef_df['CI_lower'] = coef_df['Coefficient'] - 1.96 * coef_df['Std Error']
    coef_df['CI_upper'] = coef_df['Coefficient'] + 1.96 * coef_df['Std Error']
    coef_df['Significant'] = coef_df['p-value'] < 0.05
    
    print("\nFixed Effects Summary:")
    print(coef_df.round(4))
    
    # Plot coefficients (excluding intercept)
    plot_coef = coef_df.drop(['Intercept', 'Group Var'], errors='ignore')   # 'Group Var' is the random-intercept variance, not a fixed effect
    
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = range(len(plot_coef))
    
    colors = ['#2ecc71' if sig else '#95a5a6' for sig in plot_coef['Significant']]
    ax.barh(y_pos, plot_coef['Coefficient'], xerr=1.96*plot_coef['Std Error'],
            color=colors, edgecolor='black', capsize=3)
    ax.axvline(0, color='red', linestyle='--', linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_coef.index)
    ax.set_xlabel('Coefficient (95% CI)')
    ax.set_title('Fixed Effects from Full Mixed Model\n(Green = Significant, Gray = Not Significant)')
    
    plt.tight_layout()
    FIGS_DIR = './work_weather/figs/'
    os.makedirs(FIGS_DIR, exist_ok=True)
    fig.savefig(FIGS_DIR + 'fig_model1_centered_fixed_effects.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print("Saved: " + FIGS_DIR + 'fig_model1_centered_fixed_effects.png')


# ────────────────────────────────────────────────────────────────────────────
# save fixed-effect estimates for the Word tables 
# Same column names as the R output files
# ────────────────────────────────────────────────────────────────────────────
BASE = "./work_weather"
fe_names = list(result_2_cw.fe_params.index)            # fixed effects only (no 'Group Var')
fe_out = pd.DataFrame({
    'Estimate':   result_2_cw.fe_params.values,
    'Std. Error': result_2_cw.bse_fe.loc[fe_names].values,
    'z value':    (result_2_cw.fe_params / result_2_cw.bse_fe.loc[fe_names]).values,
    'Pr(>|z|)':   result_2_cw.pvalues.loc[fe_names].values,
    'Parameter':  fe_names,
})
fe_out.to_csv(BASE + '/results_model1_primary.csv', index=False)
print(fe_out.round(4).to_string(index=False))
print(f"Saved: {BASE}/results_model1_primary.csv  "
      f"({int(result_2_cw.nobs):,} obs, {model_data_cw['Participant'].nunique()} participants)")

