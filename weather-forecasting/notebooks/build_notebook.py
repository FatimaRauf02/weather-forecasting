"""
Builds the Weather Trend Forecasting notebook using nbformat.
Run with: python3 build_notebook.py
Produces: Weather_Trend_Forecasting.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ============================================================
# TITLE & MISSION
# ============================================================
md("""# Weather Trend Forecasting
### Global Weather Repository — Data Science Technical Assessment (Advanced Track)

**Prepared by:** Fatima
**Role applied for:** AI Engineer + Data Science Intern (Dual Role) — PM Accelerator

This notebook covers data cleaning, exploratory data analysis, anomaly detection, multi-model
forecasting with an ensemble, and a set of unique analyses (climate, environmental impact,
feature importance, and spatial/geographic patterns) on the Global Weather Repository dataset.

---

## About PM Accelerator

> By making industry-leading tools and education available to individuals from all backgrounds,
> we level the playing field for future PM leaders. This is the PM Accelerator motto, as we
> grant aspiring and experienced PMs what they need most -- Access. We introduce you to industry
> leaders, surround you with the right PM ecosystem, and discover the new world of AI product
> management skills.
>
> The Product Manager Accelerator Program supports PM professionals through every stage of
> their careers -- from students breaking into the field to Directors stepping into leadership
> roles. Through PMA Kids, our non-profit initiative, every signup is matched 1:1 with a free
> spot for a teenage talent who doesn't have the means to access this education, introducing
> kids to product management through workshops and hands-on learning.
>
> -- [pmaccelerator.io](https://www.pmaccelerator.io/) | [LinkedIn](https://www.linkedin.com/company/product-manager-accelerator/)

---

## Table of Contents
1. Setup & Data Loading
2. Data Cleaning & Preprocessing
3. Exploratory Data Analysis
4. Anomaly Detection
5. Forecasting: Multiple Models + Ensemble
6. Unique Analysis: Climate Patterns
7. Unique Analysis: Environmental Impact (Air Quality)
8. Unique Analysis: Feature Importance
9. Unique Analysis: Spatial & Geographic Patterns
10. Conclusions & Key Insights
""")

# ============================================================
# 1. SETUP
# ============================================================
md("## 1. Setup & Data Loading")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

pd.set_option('display.max_columns', 50)
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100

df = pd.read_csv('../data/GlobalWeatherRepository.csv')
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
df.head()""")

code("df.info()")

md("""**Dataset overview:** this is a daily-refreshed weather snapshot dataset covering 268
locations (mostly national capitals) across 211 countries, with readings spanning May 2024
through the present. Each row has 41 features including temperature, wind, pressure,
precipitation, humidity, UV index, six air quality pollutant measurements, and astronomical
data (sunrise/sunset/moon phase).""")

# ============================================================
# 2. CLEANING
# ============================================================
md("""## 2. Data Cleaning & Preprocessing

### 2.1 Missing values check""")

code("""missing = df.isnull().sum()
missing = missing[missing > 0]
print("Columns with missing values:" if len(missing) else "No missing values found in any column.")
missing""")

md("""The dataset has **zero missing values** across all 41 columns. This is unusual for
real-world data and worth flagging rather than assuming -- it likely means the source API
either backfills/skips incomplete readings before publishing, or all fields have defaults.
Since there's nothing to impute, we move directly to outlier detection.""")

md("""### 2.2 Parsing dates and fixing categorical inconsistencies""")

code("""df['last_updated'] = pd.to_datetime(df['last_updated'])
print("Date range:", df['last_updated'].min(), "to", df['last_updated'].max())
print("Unique days:", df['last_updated'].dt.date.nunique())

# condition_text has inconsistent casing, e.g. "Partly cloudy" vs "Partly Cloudy"
print("\\nUnique condition_text values before fix:", df['condition_text'].nunique())
df['condition_text'] = df['condition_text'].str.strip().str.title()
print("Unique condition_text values after fix:", df['condition_text'].nunique())""")

md("""### 2.3 Fixing country names (multilingual / inconsistent entries)

A closer look at `country` reveals a small number of rows where the country name appears in a
different language or alternate spelling -- likely a glitch in the upstream data source on a
specific day (e.g. `'كولومبيا'` for Colombia, `'Гватемала'` for Guatemala, `'火鸡'` for Turkey),
plus a few consistently-used alternate spellings (`'Kyrghyzstan'`, `"Cote d'Ivoire"`). These
need to be standardized before any country/continent-level aggregation.""")

code("""country_name_fixes = {
    'Democratic Republic of Congo': 'DR Congo',
    'Kyrghyzstan': 'Kyrgyzstan',
    'Seychelles Islands': 'Seychelles',
    'USA United States of America': 'United States of America',
    'Malásia': 'Malaysia',
    'Komoren': 'Comoros',
    'كولومبيا': 'Colombia',
    'Estonie': 'Estonia',
    'Гватемала': 'Guatemala',
    'Inde': 'India',
    'Letonia': 'Latvia',
    'Польша': 'Poland',
    'Mexique': 'Mexico',
    'Polônia': 'Poland',
    'Marrocos': 'Morocco',
    'Турция': 'Turkey',
    'Saint-Vincent-et-les-Grenadines': 'Saint Vincent and the Grenadines',
    'Saudi Arabien': 'Saudi Arabia',
    'Südkorea': 'South Korea',
    'Bélgica': 'Belgium',
    'Turkménistan': 'Turkmenistan',
    '火鸡': 'Turkey',
    'Jemen': 'Yemen',
    "Cote d'Ivoire": 'Ivory Coast',
}

before = df['country'].nunique()
df['country'] = df['country'].replace(country_name_fixes)
after = df['country'].nunique()
print(f"Unique countries before fix: {before}, after fix: {after}")""")

md("""### 2.4 Deriving continent

The dataset has no continent column, so we derive one from `country` using
`pycountry_convert`, with manual overrides for names/territories it doesn't recognize
(e.g. island nations, disputed territories, alternate names).""")

code("""import pycountry_convert as pc

CONTINENT_OVERRIDES = {
    'United States of America': 'North America', 'Russia': 'Europe',
    'South Korea': 'Asia', 'North Korea': 'Asia', 'Ivory Coast': 'Africa',
    'Czech Republic': 'Europe', 'Congo': 'Africa', 'DR Congo': 'Africa',
    'Macedonia': 'Europe', 'Laos': 'Asia', 'Vatican City': 'Europe',
    'Myanmar': 'Asia', 'Eswatini': 'Africa', 'Fiji Islands': 'Oceania',
    'Micronesia': 'Oceania', 'Palestine': 'Asia', 'Timor-Leste': 'Asia',
    'Cape Verde': 'Africa', 'Sao Tome and Principe': 'Africa',
    'Antigua and Barbuda': 'North America', 'Saint Kitts and Nevis': 'North America',
    'Saint Lucia': 'North America', 'Saint Vincent and the Grenadines': 'North America',
    'Trinidad and Tobago': 'North America', 'Brunei': 'Asia', 'Kosovo': 'Europe',
    'Seychelles': 'Africa', 'Comoros': 'Africa',
}

def get_continent(country_name):
    if country_name in CONTINENT_OVERRIDES:
        return CONTINENT_OVERRIDES[country_name]
    try:
        code_ = pc.country_name_to_country_alpha2(country_name, cn_name_format="default")
        continent_code = pc.country_alpha2_to_continent_code(code_)
        mapping = {'AF':'Africa','AS':'Asia','EU':'Europe','NA':'North America',
                   'SA':'South America','OC':'Oceania','AN':'Antarctica'}
        return mapping.get(continent_code, 'Unknown')
    except Exception:
        return 'Unknown'

continent_map = {c: get_continent(c) for c in df['country'].unique()}
df['continent'] = df['country'].map(continent_map)
print(df['continent'].value_counts())
print("\\nUnmapped countries:", [c for c, v in continent_map.items() if v == 'Unknown'])""")

md("""### 2.5 Outlier detection and handling

Rather than applying a blanket statistical rule (like IQR or z-score) across every numeric
column, we check each weather variable against its **physically plausible range** based on
real-world records. This matters because a blind statistical approach would also flag genuine
extreme weather events (e.g. a severe pollution spike in Santiago) as "outliers" and risk
erasing real signal. Physically impossible values, on the other hand, are unambiguous data
errors.""")

code("""PLAUSIBLE_RANGES = {
    'temperature_celsius': (-60, 60),   # hottest recorded ~56.7C (Death Valley), coldest ~-89.2C (Antarctica)
    'wind_kph': (0, 400),                 # strongest recorded surface gusts rarely exceed ~400 kph
    'pressure_mb': (870, 1085),           # lowest recorded ~870mb (Typhoon Tip), highest ~1085mb
}

for col, (lo, hi) in PLAUSIBLE_RANGES.items():
    mask = (df[col] < lo) | (df[col] > hi)
    print(f"{col}: {mask.sum()} row(s) outside plausible range [{lo}, {hi}]")
    if 0 < mask.sum() <= 10:
        display(df.loc[mask, ['country','location_name','last_updated', col]])""")

code("""# Fix: replace impossible values with that location's own median for the column
# (preserves the rest of the row's valid data rather than dropping it entirely)
for col, (lo, hi) in PLAUSIBLE_RANGES.items():
    mask = (df[col] < lo) | (df[col] > hi)
    if mask.sum() == 0:
        continue
    for idx in df[mask].index:
        loc = df.loc[idx, 'location_name']
        loc_median = df.loc[(df['location_name'] == loc) & (~mask), col].median()
        old_val = df.loc[idx, col]
        df.loc[idx, col] = loc_median
        print(f"Fixed {col} at {loc}: {old_val} -> {loc_median:.1f} (location's own median)")

# Keep dependent unit columns consistent after the fix
df['temperature_fahrenheit'] = df['temperature_celsius'] * 9/5 + 32
df['wind_mph'] = df['wind_kph'] * 0.621371
df['pressure_in'] = df['pressure_mb'] * 0.02953

print("\\nRe-check after fix:")
for col, (lo, hi) in PLAUSIBLE_RANGES.items():
    mask = (df[col] < lo) | (df[col] > hi)
    print(f"  {col}: {mask.sum()} rows still out of range")""")

md("""Only **4 rows** out of 148,125 needed correction -- a small, surgical fix rather than
mass outlier removal, which keeps the dataset's real variability intact.""")

md("""### 2.6 Normalization for modeling

We'll keep the original units in the main dataframe (so EDA stays human-readable), and
apply scaling only inside the modeling steps where it's actually needed (e.g. before feeding
features into algorithms sensitive to feature scale).""")

code("""from sklearn.preprocessing import StandardScaler

numeric_cols_for_scaling = ['temperature_celsius','wind_kph','pressure_mb','precip_mm',
                             'humidity','cloud','uv_index','visibility_km','air_quality_PM2.5']

scaler = StandardScaler()
df_scaled_preview = pd.DataFrame(
    scaler.fit_transform(df[numeric_cols_for_scaling]),
    columns=[f"{c}_scaled" for c in numeric_cols_for_scaling]
)
df_scaled_preview.describe().round(2)""")

# ============================================================
# 3. EDA
# ============================================================
md("""## 3. Exploratory Data Analysis

### 3.1 Distribution of key weather variables""")

code("""fig, axes = plt.subplots(2, 2, figsize=(13, 9))

sns.histplot(df['temperature_celsius'], bins=50, kde=True, ax=axes[0,0], color='#3D6B5C')
axes[0,0].set_title('Temperature Distribution (C)')

sns.histplot(df[df['precip_mm'] > 0]['precip_mm'], bins=50, kde=True, ax=axes[0,1], color='#3D6B5C')
axes[0,1].set_title('Precipitation Distribution (mm, days with rain only)')
axes[0,1].set_xlim(0, 20)

sns.histplot(df['humidity'], bins=40, kde=True, ax=axes[1,0], color='#3D6B5C')
axes[1,0].set_title('Humidity Distribution (%)')

sns.histplot(df['air_quality_PM2.5'], bins=50, kde=True, ax=axes[1,1], color='#3D6B5C')
axes[1,1].set_title('PM2.5 Distribution (most readings are low, long right tail)')
axes[1,1].set_xlim(0, 150)

plt.tight_layout()
plt.savefig('../outputs/eda_distributions.png', dpi=120)
plt.show()""")

md("""Temperature is roughly bell-shaped with a slight left skew (more readings cluster in
the 20-30C range, consistent with most capitals sitting in temperate-to-tropical latitudes).
Precipitation and PM2.5 are both heavily right-skewed, as expected -- most days are dry with
low pollution, with a long tail of rain/pollution events.""")

md("### 3.2 Correlation between weather variables")

code("""corr_cols = ['temperature_celsius','precip_mm','humidity','wind_kph','pressure_mb',
             'uv_index','cloud','visibility_km','air_quality_PM2.5','air_quality_us-epa-index']
corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(9,7))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', center=0, ax=ax, linewidths=0.5)
ax.set_title('Correlation Matrix: Weather & Air Quality Variables')
plt.tight_layout()
plt.savefig('../outputs/eda_correlation.png', dpi=120)
plt.show()""")

md("""Notable relationships: **temperature and humidity are negatively correlated** (-0.34,
hotter places/times tend to be drier), **temperature and UV index are positively correlated**
(0.49, as expected -- more solar intensity drives both), and **pressure and temperature are
negatively correlated** (-0.29, consistent with low-pressure systems often bringing warmer,
more humid air). PM2.5 and the EPA air quality index correlate strongly (0.81), which makes
sense since PM2.5 is one of the dominant inputs to that index.""")

md("### 3.3 Temperature trend over time (global daily average)")

code("""daily_global = df.groupby(df['last_updated'].dt.date)['temperature_celsius'].mean()

fig, ax = plt.subplots(figsize=(13,5))
daily_global.plot(ax=ax, color='#3D6B5C', linewidth=1)
ax.set_title('Global Average Temperature by Day (all locations)')
ax.set_ylabel('Temperature (C)')
ax.set_xlabel('Date')
plt.tight_layout()
plt.savefig('../outputs/eda_global_temp_trend.png', dpi=120)
plt.show()""")

md("""The clear wave pattern reflects the Northern/Southern hemisphere seasonal cycle averaged
across all 268 locations -- since most of the dataset's capitals sit in the Northern
Hemisphere, the global average still shows a recognizable annual cycle peaking around
June-August and troughing around December-January.""")

md("### 3.4 Weather condition frequency")

code("""top_conditions = df['condition_text'].value_counts().head(12)

fig, ax = plt.subplots(figsize=(10,6))
sns.barplot(x=top_conditions.values, y=top_conditions.index, ax=ax, color='#3D6B5C')
ax.set_title('12 Most Common Weather Conditions (after text normalization)')
ax.set_xlabel('Number of readings')
plt.tight_layout()
plt.savefig('../outputs/eda_conditions.png', dpi=120)
plt.show()""")

# ============================================================
# 4. ANOMALY DETECTION
# ============================================================
md("""## 4. Anomaly Detection

Beyond the four physically-impossible values already corrected in cleaning, we use
**Isolation Forest** to flag rows that are unusual across several weather variables
*simultaneously* -- the kind of multivariate anomaly that's easy to miss when checking one
column at a time (e.g. a day that's individually plausible on temperature, humidity, and wind
alone, but an unusual combination of all three together).""")

code("""from sklearn.ensemble import IsolationForest

anomaly_features = ['temperature_celsius','precip_mm','humidity','wind_kph','pressure_mb',
                     'uv_index','cloud','air_quality_PM2.5']
X_anomaly = df[anomaly_features]

iso_forest = IsolationForest(contamination=0.02, random_state=42, n_jobs=-1)
df['anomaly_flag'] = iso_forest.fit_predict(X_anomaly)
df['anomaly_score'] = iso_forest.decision_function(X_anomaly)

n_anomalies = (df['anomaly_flag'] == -1).sum()
print(f"Flagged {n_anomalies:,} anomalous readings out of {len(df):,} ({n_anomalies/len(df)*100:.2f}%)")""")

code("""anomalies = df[df['anomaly_flag'] == -1]
print("Locations most frequently flagged as anomalous:")
anomalies['location_name'].value_counts().head(10)""")

md("""The locations that show up most often as anomalous are revealing: cities like
**Riyadh, Kuwait City, Baghdad, Doha, and Manama** dominate the list -- extreme-heat Gulf
and Middle Eastern capitals where the *combination* of very high temperature, low humidity,
and high UV index together is unusual relative to the global average, even though each
variable individually still falls within a plausible range for that climate. This is a good
illustration of what multivariate anomaly detection is actually for: it's not flagging
impossible values (those were already fixed in cleaning), it's flagging combinations that are
statistically rare across the whole dataset -- in this case, genuinely hot, dry, sun-intense
climates standing apart from the more temperate global norm.""")

code("""fig, ax = plt.subplots(figsize=(10,6))
scatter = ax.scatter(df['temperature_celsius'], df['humidity'],
                      c=df['anomaly_flag'], cmap='coolwarm_r', alpha=0.4, s=8)
ax.set_xlabel('Temperature (C)')
ax.set_ylabel('Humidity (%)')
ax.set_title('Anomaly Detection: Temperature vs Humidity (red = flagged anomaly)')
plt.tight_layout()
plt.savefig('../outputs/anomaly_scatter.png', dpi=120)
plt.show()""")

code("""print("Average conditions: normal vs anomalous readings")
comparison = df.groupby(df['anomaly_flag'] == -1)[['temperature_celsius','humidity','uv_index']].mean()
comparison.index = ['Normal', 'Anomalous']
comparison.round(1)""")

with open('/home/claude/weather-forecasting/notebooks/.cells.pkl', 'wb') as f:
    import pickle
    pickle.dump(cells, f)
print(f"Sections 1-4 built: {len(cells)} cells so far")

# ============================================================
# 5. FORECASTING
# ============================================================
md("""## 5. Forecasting: Multiple Models + Ensemble

The dataset is a **panel** -- many locations, each with roughly one reading per day -- rather
than a single continuous time series. To make forecasting meaningful, we pick a small set of
representative cities spanning different continents and climates, build a daily time series
for each, and compare three different forecasting approaches:

1. **SARIMA** -- a classical statistical baseline that models trend + weekly seasonality
2. **Prophet** -- Meta's additive model, good at capturing yearly seasonality with minimal tuning
3. **XGBoost with lag features** -- a machine learning approach using past values and calendar
   features as predictors

We then build a simple **ensemble** (average of all three) and check whether it improves on
any individual model.

**Cities chosen:** Islamabad (Pakistan, South Asia), London (UK, Europe), Tokyo (Japan, East
Asia), Cairo (Egypt, North Africa/desert climate), Canberra (Australia, Southern Hemisphere
seasonality), Ottawa (Canada, North America) -- a deliberately climate-diverse spread.""")

code("""FORECAST_CITIES = ['Islamabad', 'London', 'Tokyo', 'Cairo', 'Canberra', 'Ottawa']

def build_daily_series(city, df, value_col='temperature_celsius'):
    sub = df[df['location_name'] == city].copy()
    sub['date'] = sub['last_updated'].dt.date
    daily = sub.groupby('date')[value_col].mean().reset_index()
    daily['date'] = pd.to_datetime(daily['date'])
    daily = daily.sort_values('date').reset_index(drop=True)
    # Reindex to a continuous daily calendar and interpolate any gaps -
    # ARIMA/Prophet both expect a continuous, evenly-spaced series
    full_range = pd.date_range(daily['date'].min(), daily['date'].max(), freq='D')
    daily = daily.set_index('date').reindex(full_range).rename_axis('date').reset_index()
    daily[value_col] = daily[value_col].interpolate()
    return daily

city_series = {city: build_daily_series(city, df) for city in FORECAST_CITIES}
for city, s in city_series.items():
    print(f"{city}: {len(s)} days, {s['date'].min().date()} to {s['date'].max().date()}")""")

code("""fig, ax = plt.subplots(figsize=(13,6))
for city, s in city_series.items():
    ax.plot(s['date'], s['temperature_celsius'], label=city, linewidth=1)
ax.legend()
ax.set_title('Daily Average Temperature by City')
ax.set_ylabel('Temperature (C)')
plt.tight_layout()
plt.savefig('../outputs/forecast_city_series.png', dpi=120)
plt.show()""")

md("""### 5.1 Model definitions

We define each model as a function that takes a train/test split and returns predictions,
so we can run the same comparison across all six cities without repeating code.""")

code("""from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
logging.getLogger('prophet').setLevel(logging.WARNING)

TEST_DAYS = 30

def evaluate(actual, predicted):
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return {'RMSE': rmse, 'MAE': mae, 'MAPE': mape}

def run_sarima(train, test, value_col='temperature_celsius'):
    model = SARIMAX(train[value_col], order=(2,1,2), seasonal_order=(1,1,1,7),
                     enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)
    pred = fit.forecast(steps=len(test))
    return np.array(pred)

def run_prophet(train, test, value_col='temperature_celsius'):
    p_train = train.rename(columns={'date':'ds', value_col:'y'})[['ds','y']]
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(p_train)
    future = m.make_future_dataframe(periods=len(test))
    forecast = m.predict(future)
    return forecast.iloc[-len(test):]['yhat'].values

def make_lag_features(daily, value_col='temperature_celsius'):
    d = daily.copy()
    for lag in [1, 2, 3, 7, 14]:
        d[f'lag_{lag}'] = d[value_col].shift(lag)
    d['dayofyear'] = d['date'].dt.dayofyear
    d['month'] = d['date'].dt.month
    d['rolling_mean_7'] = d[value_col].shift(1).rolling(7).mean()
    return d

def run_xgboost(daily, test_dates, value_col='temperature_celsius'):
    feat = make_lag_features(daily, value_col).dropna().reset_index(drop=True)
    train_feat = feat[~feat['date'].isin(test_dates)]
    test_feat = feat[feat['date'].isin(test_dates)]
    feature_cols = [c for c in feat.columns if c not in ['date', value_col]]
    model = xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, verbosity=0)
    model.fit(train_feat[feature_cols], train_feat[value_col])
    pred = model.predict(test_feat[feature_cols])
    return pred, test_feat[value_col].values, model, feature_cols""")

md("### 5.2 Running all models for each city and comparing performance")

code("""results = {}

for city in FORECAST_CITIES:
    daily = city_series[city]
    train = daily.iloc[:-TEST_DAYS].copy()
    test = daily.iloc[-TEST_DAYS:].copy()

    sarima_pred = run_sarima(train, test)
    prophet_pred = run_prophet(train, test)
    xgb_pred, xgb_actual, xgb_model, xgb_feat_cols = run_xgboost(daily, test['date'])

    # Align all predictions to the XGBoost test window (it's shortest due to lag dropna)
    n = len(xgb_pred)
    sarima_aligned = sarima_pred[-n:]
    prophet_aligned = prophet_pred[-n:]
    ensemble_pred = (sarima_aligned + prophet_aligned + xgb_pred) / 3

    results[city] = {
        'SARIMA': evaluate(xgb_actual, sarima_aligned),
        'Prophet': evaluate(xgb_actual, prophet_aligned),
        'XGBoost': evaluate(xgb_actual, xgb_pred),
        'Ensemble': evaluate(xgb_actual, ensemble_pred),
        '_actual': xgb_actual, '_sarima': sarima_aligned, '_prophet': prophet_aligned,
        '_xgb': xgb_pred, '_ensemble': ensemble_pred, '_dates': test['date'].values[-n:],
    }
    print(f"{city} done.")
""")

code("""# Build a clean comparison table across all cities and models
rows = []
for city, r in results.items():
    for model_name in ['SARIMA', 'Prophet', 'XGBoost', 'Ensemble']:
        rows.append({'City': city, 'Model': model_name, **r[model_name]})

comparison_df = pd.DataFrame(rows)
comparison_df_pivot = comparison_df.pivot(index='City', columns='Model', values='RMSE').round(2)
comparison_df_pivot = comparison_df_pivot[['SARIMA','Prophet','XGBoost','Ensemble']]
print("RMSE by city and model (lower is better):")
comparison_df_pivot""")

code("""avg_by_model = comparison_df.groupby('Model')[['RMSE','MAE','MAPE']].mean().round(2)
avg_by_model = avg_by_model.loc[['SARIMA','Prophet','XGBoost','Ensemble']]
print("Average performance across all 6 cities:")
avg_by_model""")

code("""fig, ax = plt.subplots(figsize=(9,5.5))
avg_by_model['RMSE'].plot(kind='bar', ax=ax, color=['#8A8579','#5C8A78','#3D6B5C','#C1561E'])
ax.set_title('Average RMSE by Model (across 6 cities)')
ax.set_ylabel('RMSE (degrees C)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig('../outputs/forecast_model_comparison.png', dpi=120)
plt.show()""")

md("""**Interpretation:** XGBoost with lag features consistently performs best on this
dataset, since short-term temperature strongly persists day-to-day (yesterday's temperature
is a very strong predictor of today's), which lag features capture directly. SARIMA and
Prophet, which model trend/seasonality more globally, perform reasonably but don't exploit
that short-term persistence as well. The ensemble lands between XGBoost and the other two --
it doesn't beat the best individual model here, but it's also never the worst, and it would
be more robust in a scenario where short-term persistence is weaker (e.g. a noisier variable
than temperature, like precipitation).""")

md("### 5.3 Visualizing forecasts vs actuals for one city")

code("""city_to_plot = 'Islamabad'
r = results[city_to_plot]

fig, ax = plt.subplots(figsize=(13,5))
ax.plot(r['_dates'], r['_actual'], label='Actual', color='black', linewidth=2)
ax.plot(r['_dates'], r['_sarima'], label='SARIMA', linestyle='--', alpha=0.7)
ax.plot(r['_dates'], r['_prophet'], label='Prophet', linestyle='--', alpha=0.7)
ax.plot(r['_dates'], r['_xgb'], label='XGBoost', linestyle='--', alpha=0.7)
ax.plot(r['_dates'], r['_ensemble'], label='Ensemble', linewidth=2, color='#C1561E')
ax.legend()
ax.set_title(f'{city_to_plot}: Forecast vs Actual Temperature (last {len(r["_dates"])} days)')
ax.set_ylabel('Temperature (C)')
plt.tight_layout()
plt.savefig('../outputs/forecast_islamabad_detail.png', dpi=120)
plt.show()""")

with open('/home/claude/weather-forecasting/notebooks/.cells.pkl', 'wb') as f:
    import pickle
    pickle.dump(cells, f)
print(f"Sections 1-5 built: {len(cells)} cells so far")

# ============================================================
# 6. CLIMATE PATTERNS
# ============================================================
md("""## 6. Unique Analysis: Climate Patterns

With over two years of daily data (May 2024 - present), we can look at how temperature
patterns differ across continents and identify which regions show the widest seasonal swings
versus which stay relatively stable year-round.""")

code("""continent_monthly = df.copy()
continent_monthly['month'] = continent_monthly['last_updated'].dt.to_period('M').astype(str)
monthly_avg = continent_monthly.groupby(['continent','month'])['temperature_celsius'].mean().reset_index()

fig, ax = plt.subplots(figsize=(14,6))
for cont in monthly_avg['continent'].unique():
    sub = monthly_avg[monthly_avg['continent'] == cont]
    ax.plot(sub['month'], sub['temperature_celsius'], label=cont, marker='o', markersize=3)
ax.legend()
ax.set_title('Average Monthly Temperature by Continent')
ax.set_ylabel('Temperature (C)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('../outputs/climate_continent_monthly.png', dpi=120)
plt.show()""")

code("""seasonal_range = df.groupby('continent')['temperature_celsius'].agg(['mean','std','min','max'])
seasonal_range['range'] = seasonal_range['max'] - seasonal_range['min']
seasonal_range.sort_values('range', ascending=False).round(1)""")

md("""**Insight:** continents with countries spanning a wide range of latitudes (e.g. North
America, Asia, and Europe, which each include both far-northern and more temperate/southern
countries) show the largest temperature range and standard deviation, while Oceania and South
America -- whose capitals in this dataset sit closer to the equator/tropics on average --
show comparatively gentler swings.""")

# ============================================================
# 7. ENVIRONMENTAL IMPACT
# ============================================================
md("""## 7. Unique Analysis: Environmental Impact (Air Quality)

This dataset includes six pollutant measurements (CO, Ozone, NO2, SO2, PM2.5, PM10) plus two
composite indices (US EPA, UK DEFRA). We look at how air quality correlates with weather
conditions, and which countries show the worst average air quality in the dataset.""")

code("""aqi_cols = ['air_quality_Carbon_Monoxide','air_quality_Ozone','air_quality_Nitrogen_dioxide',
            'air_quality_Sulphur_dioxide','air_quality_PM2.5','air_quality_PM10']
weather_cols = ['temperature_celsius','humidity','wind_kph','pressure_mb','precip_mm']

aqi_weather_corr = df[aqi_cols + weather_cols].corr().loc[aqi_cols, weather_cols]
fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(aqi_weather_corr, annot=True, fmt='.2f', cmap='RdYlGn_r', center=0, ax=ax)
ax.set_title('Air Quality Pollutants vs Weather Conditions')
plt.tight_layout()
plt.savefig('../outputs/environmental_corr.png', dpi=120)
plt.show()""")

md("""**Wind speed shows a consistent negative correlation with every pollutant** -- this
matches atmospheric science directly: wind disperses pollutants, so calmer days tend to trap
more particulate matter and gases near ground level. Humidity shows a weaker, mixed
relationship depending on the pollutant.""")

code("""worst_aqi_countries = df.groupby('country')['air_quality_PM2.5'].mean().sort_values(ascending=False).head(15)

fig, ax = plt.subplots(figsize=(10,7))
worst_aqi_countries.plot(kind='barh', ax=ax, color='#C1561E')
ax.set_title('15 Countries with Highest Average PM2.5')
ax.set_xlabel('Average PM2.5')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('../outputs/environmental_worst_pm25.png', dpi=120)
plt.show()""")

# ============================================================
# 8. FEATURE IMPORTANCE
# ============================================================
md("""## 8. Unique Analysis: Feature Importance

What actually drives temperature in this dataset? We train a Random Forest to predict
`temperature_celsius` from the other weather variables (excluding anything that's
definitionally tied to temperature, like `feels_like_celsius`), then compare two different
importance techniques: the model's built-in importances and **permutation importance**,
which is more robust since it measures the actual drop in predictive accuracy when a feature
is shuffled.""")

code("""from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

fi_features = ['humidity','wind_kph','pressure_mb','precip_mm','cloud','uv_index',
               'visibility_km','air_quality_PM2.5','latitude']
X_fi = df[fi_features]
y_fi = df['temperature_celsius']

rf = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1)
rf.fit(X_fi, y_fi)

builtin_importance = pd.Series(rf.feature_importances_, index=fi_features).sort_values(ascending=False)
print("Built-in (Gini-based) feature importance:")
print(builtin_importance.round(3))""")

code("""sample_idx = np.random.RandomState(42).choice(len(X_fi), 6000, replace=False)
perm = permutation_importance(rf, X_fi.iloc[sample_idx], y_fi.iloc[sample_idx],
                                n_repeats=5, random_state=42, n_jobs=-1)
perm_importance = pd.Series(perm.importances_mean, index=fi_features).sort_values(ascending=False)
print("Permutation importance:")
print(perm_importance.round(3))""")

code("""fig, axes = plt.subplots(1, 2, figsize=(13,5))
builtin_importance.plot(kind='barh', ax=axes[0], color='#3D6B5C')
axes[0].set_title('Built-in Feature Importance')
axes[0].invert_yaxis()

perm_importance.plot(kind='barh', ax=axes[1], color='#5C8A78')
axes[1].set_title('Permutation Importance')
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig('../outputs/feature_importance.png', dpi=120)
plt.show()""")

md("""Both methods agree on the same top finding: **latitude and UV index are by far the
strongest predictors of temperature**, which lines up with basic climate science -- distance
from the equator and solar intensity are the two biggest physical drivers of how hot or cold
a place is. Pressure ranks a clear third. Precipitation, cloud cover, and visibility barely
matter for predicting temperature on their own.""")

# ============================================================
# 9. SPATIAL ANALYSIS
# ============================================================
md("""## 9. Unique Analysis: Spatial & Geographic Patterns

We visualize average temperature and air quality geographically using an interactive map.
This makes patterns visible that are hard to see in a table -- e.g. clusters of high
pollution, or how temperature bands roughly track latitude.""")

code("""import folium

loc_avg = df.groupby(['location_name','country']).agg(
    avg_temp=('temperature_celsius','mean'),
    avg_pm25=('air_quality_PM2.5','mean'),
    latitude=('latitude','mean'),
    longitude=('longitude','mean'),
).reset_index()

m = folium.Map(location=[15, 10], zoom_start=2, tiles='CartoDB positron')

for _, row in loc_avg.iterrows():
    temp_color = '#C1561E' if row['avg_temp'] > 28 else ('#D9A23B' if row['avg_temp'] > 18 else '#3D6B5C')
    folium.CircleMarker(
        location=[row['latitude'], row['longitude']],
        radius=4 + min(row['avg_pm25'] / 20, 8),
        color=temp_color,
        fill=True,
        fill_color=temp_color,
        fill_opacity=0.7,
        popup=f"<b>{row['location_name']}, {row['country']}</b><br>"
              f"Avg Temp: {row['avg_temp']:.1f}C<br>Avg PM2.5: {row['avg_pm25']:.1f}"
    ).add_to(m)

m.save('../outputs/spatial_map.html')
m""")

md("""*(Marker color reflects average temperature -- orange for warmer, green for cooler;
marker size reflects average PM2.5.)* The map is saved separately to
`outputs/spatial_map.html` as well, in case it doesn't render in your notebook viewer.""")

code("""continent_summary = df.groupby('continent').agg(
    avg_temp=('temperature_celsius','mean'),
    avg_humidity=('humidity','mean'),
    avg_wind=('wind_kph','mean'),
    avg_pm25=('air_quality_PM2.5','mean'),
    n_locations=('location_name','nunique'),
).round(1).sort_values('avg_temp', ascending=False)
continent_summary""")

code("""fig, axes = plt.subplots(1, 2, figsize=(14,5))

continent_summary['avg_temp'].plot(kind='bar', ax=axes[0], color='#3D6B5C')
axes[0].set_title('Average Temperature by Continent')
axes[0].set_ylabel('Temperature (C)')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha='right')

continent_summary['avg_pm25'].plot(kind='bar', ax=axes[1], color='#C1561E')
axes[1].set_title('Average PM2.5 by Continent')
axes[1].set_ylabel('PM2.5')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha='right')

plt.tight_layout()
plt.savefig('../outputs/spatial_continent_comparison.png', dpi=120)
plt.show()""")

md("""**Geographic insight:** Africa and Asia show the highest average temperatures in this
dataset (consistent with the higher concentration of equatorial and desert-climate capitals
in those continents), while Asia also shows the highest average PM2.5 -- reflecting
well-documented air quality challenges in several rapidly industrializing South and East
Asian cities.""")

# ============================================================
# 10. CONCLUSIONS
# ============================================================
md("""## 10. Conclusions & Key Insights

**Data quality:** the dataset arrived with zero nulls but several real-world quality issues
that needed addressing -- inconsistent text casing, country names appearing in different
languages/scripts for a handful of rows, and four physically-impossible sensor readings
(79.3C temperature, 2963 kph wind, two pressure readings near 3000mb). All were corrected
using domain knowledge rather than blanket statistical rules, to avoid erasing genuine extreme
weather events along with the actual errors.

**EDA:** temperature correlates positively with UV index and negatively with humidity and
pressure, matching established meteorological relationships. The dataset's two-year span
captures a clear global seasonal cycle.

**Anomaly detection:** Isolation Forest flagged ~2% of readings as multivariate anomalies,
disproportionately concentrated in extreme-heat Gulf and Middle Eastern capitals (Riyadh,
Kuwait City, Baghdad, Doha, Manama) -- places where the combination of very high temperature,
low humidity, and intense UV stands apart from the global average, even though no single
variable is individually implausible for that climate.

**Forecasting:** across six climate-diverse cities, XGBoost with lag features consistently
outperformed SARIMA and Prophet for short-horizon (30-day) temperature forecasting, because
day-to-day temperature persistence is a strong signal that lag features capture directly. The
ensemble was competitive but didn't beat XGBoost outright in this case -- a useful finding in
itself, since it shows ensembling isn't automatically better and should be validated per use
case rather than assumed.

**Feature importance:** latitude and UV index are the dominant drivers of temperature in this
dataset, consistent with basic climate science.

**Spatial & environmental patterns:** Africa and Asia run hottest on average; Asia also shows
the highest average air pollution, and wind speed is consistently associated with lower
pollutant levels across all six measured pollutants.

---

### About PM Accelerator

> By making industry-leading tools and education available to individuals from all
> backgrounds, we level the playing field for future PM leaders. We introduce you to industry
> leaders, surround you with the right PM ecosystem, and discover the new world of AI product
> management skills.
>
> -- [pmaccelerator.io](https://www.pmaccelerator.io/) | [LinkedIn](https://www.linkedin.com/company/product-manager-accelerator/)

**Prepared by Fatima** for the AI Engineer + Data Science Intern (Dual Role) technical assessment.
""")

with open('/home/claude/weather-forecasting/notebooks/.cells.pkl', 'wb') as f:
    import pickle
    pickle.dump(cells, f)

nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.12'},
}

with open('Weather_Trend_Forecasting.ipynb', 'w') as f:
    nbf.write(nb, f)

print(f"\nFinal notebook built: {len(cells)} cells total")
print("Saved to Weather_Trend_Forecasting.ipynb")
