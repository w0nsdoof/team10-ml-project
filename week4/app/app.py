"""Team 10 — hourly bike-share demand forecast with a SHAP explanation (Streamlit)."""
from datetime import date
from pathlib import Path
from threading import RLock

import __main__
import joblib
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / 'week3' / 'artifacts' / 'best_bike_pipeline.joblib'
DATA_PATH = ROOT / 'week3' / 'hour.csv'

WEATHER = {1: 'Clear / few clouds', 2: 'Mist / cloudy', 3: 'Light rain or snow', 4: 'Heavy rain / ice'}
SEASON = {1: 'winter', 2: 'spring', 3: 'summer', 4: 'fall'}
WEEKDAY = {0: 'Sunday', 1: 'Monday', 2: 'Tuesday', 3: 'Wednesday', 4: 'Thursday', 5: 'Friday', 6: 'Saturday'}
# UCI Readme.txt scales for the normalised weather columns
TEMP_MAX, ATEMP_MAX, HUM_MAX, WIND_MAX = 41.0, 50.0, 100.0, 67.0
FEATURE_COLUMNS = ['season', 'yr', 'mnth', 'hr', 'holiday', 'weekday', 'workingday',
                   'weathersit', 'temp', 'atemp', 'hum', 'windspeed']


# The Week 3 pipeline was pickled from a notebook, so joblib looks these functions up in __main__.
def add_high_demand_period(X):
    X = X.copy()
    X['high_demand_period'] = (
        (
            (X['workingday'] == 1) &
            (X['hr'].between(7, 9) | X['hr'].between(16, 19))
        ) |
        (
            (X['workingday'] == 0) &
            X['hr'].between(11, 17)
        )
    ).astype(int)
    return X


def high_demand_names(transformer, input_features):
    return np.append(input_features, 'high_demand_period')


def replace_zero_with_nan(x):
    return np.where(x == 0, np.nan, x)


for _f in (add_high_demand_period, high_demand_names, replace_zero_with_nan):
    setattr(__main__, _f.__name__, _f)

st.set_page_config(page_title='Team 10 · Bike demand forecast', page_icon='🚲', layout='centered')


@st.cache_resource
def load_model():
    pipe = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(pipe.named_steps['model'].regressor_)
    names = [n.split('__', 1)[1] for n in pipe[:-1].get_feature_names_out()]
    hum_median = pipe.named_steps['preprocessor'].named_transformers_['hum'].named_steps['imputer'].statistics_[0]
    return pipe, explainer, names, hum_median


@st.cache_resource
def get_plot_lock():
    # One lock for all sessions: pyplot's figure state is global. Streamlit also calls plt.close('all') after
    # every script run, from any session's thread, so that call has to wait for the lock too.
    lock = RLock()
    close = plt.close

    def locked_close(*args, **kwargs):
        with lock:
            return close(*args, **kwargs)

    plt.close = locked_close
    return lock


def plain(name, value):
    """Feature name and value in words, for the top-three list."""
    if name == 'yr':
        return f'year {2011 + int(value)}'
    if name in ('temp', 'hum', 'windspeed'):
        return {'temp': f'temperature {value:g} °C', 'hum': f'humidity {value:g} %',
                'windspeed': f'wind {value:g} km/h'}[name]
    if name in ('workingday', 'holiday', 'high_demand_period'):
        yes, no = {'workingday': ('working day', 'weekend or holiday'),
                   'holiday': ('public holiday', 'not a public holiday'),
                   'high_demand_period': ('peak window (commute or weekend midday)', 'outside the peak window')}[name]
        return yes if value else no
    col, level = name.rsplit('_', 1)
    level = int(level)
    label = {'hr': f'hour {level}:00', 'season': SEASON.get(level), 'mnth': f'month {level}',
             'weekday': WEEKDAY.get(level), 'weathersit': WEATHER.get(level, '').lower()}[col]
    return f'it is {label}' if value else f'it is not {label}'


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=['dteday'])
    X = df.drop(columns=['cnt', 'casual', 'registered', 'instant', 'dteday'])
    # Same split as Week 3, so the app can say whether an hour was unseen during training
    _, X_test = train_test_split(X, test_size=0.2, random_state=42, stratify=X['season'])
    df['in_test'] = df.index.isin(X_test.index)
    return df


pipe, explainer, feature_names, HUM_MEDIAN = load_model()
df = load_data()

st.title('🚲 Hourly bike-share demand forecast')
st.caption(
    'Washington D.C. Capital Bikeshare, 2011–2012 (UCI Bike Sharing dataset). '
    'Model: tuned XGBoost inside our scikit-learn pipeline — test RMSE 40.77 bikes/hour, R² 0.949. '
    'Team 10, CSE2218 Machine Learning, KBTU.'
)

st.subheader('1 · Choose an hour')
c1, c2 = st.columns(2)
day = c1.date_input('Date', value=date(2011, 8, 15), min_value=date(2011, 1, 1),
                    max_value=date(2012, 12, 31), format='YYYY-MM-DD')
hour = c2.slider('Hour of day', 0, 23, 19, format='%d:00')

day_rows = df[df['dteday'] == pd.Timestamp(day)]
cal = day_rows.iloc[0]
record = day_rows[day_rows['hr'] == hour]
record = record.iloc[0] if len(record) else None

st.markdown(
    f"**{WEEKDAY[int(cal['weekday'])]}**, {SEASON[int(cal['season'])]} · "
    f"{'working day' if cal['workingday'] else 'weekend / holiday'}"
    f"{' · public holiday' if cal['holiday'] else ''}"
)

st.subheader('2 · Weather for that hour')
if record is not None:
    st.caption('Pre-filled with the weather recorded for this hour — change it to ask "what if".')
    w0, t0, h0, s0 = (int(record['weathersit']), round(record['temp'] * TEMP_MAX, 1),
                      int(round(record['hum'] * HUM_MAX)), float(round(record['windspeed'] * WIND_MAX)))
    hum_dropout = h0 == 0  # 0 % is a sensor dropout; the pipeline imputes the training median
    if hum_dropout:
        h0 = int(round(HUM_MEDIAN * HUM_MAX))
else:
    st.caption('No record for this hour in the dataset (system downtime) — using typical values.')
    w0, t0, h0, s0 = 1, 20.0, 60, 13.0
    hum_dropout = False

key = f'{day}_{hour}'  # new widget keys reset the defaults when the hour changes
c1, c2 = st.columns(2)
weathersit = c1.selectbox('Weather situation', list(WEATHER), index=w0 - 1,
                          format_func=lambda k: WEATHER[k], key=f'w_{key}')
temp_c = c2.slider('Temperature (°C)', 0.0, 41.0, t0, 0.1, key=f't_{key}')
hum_pct = c1.slider('Humidity (%)', 1, 100, h0, key=f'h_{key}')
wind_kmh = c2.slider('Wind speed (km/h)', 0.0, 57.0, s0, 1.0, key=f's_{key}')
if hum_dropout and hum_pct == h0:
    st.caption(f'Humidity was recorded as 0 % (sensor dropout); the model uses the training median, {h0} %.')
if weathersit == 4:
    st.caption('Heavy rain / ice occurs in only 3 of the 17,379 hours, so the model has barely seen it '
               'and its forecast for this option is unreliable.')

unchanged = record is not None and (weathersit, temp_c, hum_pct, wind_kmh) == (w0, t0, h0, s0)
inputs = {
    'season': int(cal['season']), 'yr': int(cal['yr']), 'mnth': int(cal['mnth']), 'hr': hour,
    'holiday': int(cal['holiday']), 'weekday': int(cal['weekday']), 'workingday': int(cal['workingday']),
    'weathersit': weathersit, 'temp': temp_c / TEMP_MAX, 'atemp': temp_c / ATEMP_MAX,
    'hum': hum_pct / HUM_MAX, 'windspeed': wind_kmh / WIND_MAX,
}
if record is not None:  # sliders round the weather; keep the exact recorded value of every control left untouched
    for cols, value, default in ((['weathersit'], weathersit, w0), (['temp', 'atemp'], temp_c, t0),
                                 (['hum'], hum_pct, h0), (['windspeed'], wind_kmh, s0)):
        if value == default:
            inputs.update({c: type(inputs[c])(record[c]) for c in cols})
row = pd.DataFrame([inputs])[FEATURE_COLUMNS]

pred = max(float(pipe.predict(row)[0]), 0.0)  # expm1 can dip just below zero for near-empty hours

st.subheader('3 · Prediction')
c1, c2 = st.columns(2)
c1.metric('Predicted rentals', f'{pred:.0f} bikes/hour')
if record is not None:
    c2.metric('Actually recorded', f"{int(record['cnt'])} bikes/hour",
              delta=f"{round(pred) - int(record['cnt']):+d} (predicted − actual)" if unchanged else None, delta_color='off')
    c2.caption(('Test-set hour (not seen in training).' if record['in_test'] else 'Training-set hour.')
               + ('' if unchanged else ' Recorded with the original weather.'))

st.subheader('4 · Why? (SHAP explanation)')
x_proc = pipe[:-1].transform(row)
sv = explainer(pd.DataFrame(x_proc, columns=feature_names))[0]
display = pd.Series(x_proc[0], index=feature_names)
r = row.iloc[0]  # label the plot in °C / % / km/h with the exact values the model received
display['temp'], display['hum'], display['windspeed'] = (
    round(r['temp'] * TEMP_MAX, 1), round((r['hum'] or HUM_MEDIAN) * HUM_MAX), round(r['windspeed'] * WIND_MAX, 1))

st.markdown(
    f"The model works on `log(1 + rentals)`. It starts from its baseline, the average of `log(1 + rentals)` "
    f"(**{np.expm1(sv.base_values):.0f} bikes**; the plain average hour is 190 bikes), "
    f"and each feature pushes the forecast up (red) or down (blue). "
    f"A push of +0.5 multiplies demand by about 1.65×, −0.5 by about 0.61×."
)
with get_plot_lock():
    try:
        shap.plots.waterfall(
            shap.Explanation(values=sv.values, base_values=sv.base_values,
                             data=display.values, feature_names=feature_names),
            max_display=10, show=False,
        )
        fig = plt.gcf()
        fig.set_size_inches(8, 5)
        st.pyplot(fig)
    finally:  # a rerun can interrupt st.pyplot; never leave a figure open for the next draw
        plt.close('all')

top = pd.Series(sv.values, index=feature_names).sort_values(key=np.abs, ascending=False).head(3)
st.markdown('**Top three drivers in plain words**')
for name, v in top.items():
    words = plain(name, display[name])
    st.markdown(f"- {words[0].upper() + words[1:]} → {'raises' if v > 0 else 'lowers'} demand "
                f"×{np.exp(v):.2f} (`{name}`, SHAP {v:+.2f})")
st.caption('Temperature in °C, humidity in %, wind in km/h; one-hot columns show 1 = yes, 0 = no.')
st.caption('Project notebooks and proposal: [ml.w0nsdoof.com/docs](/docs/)')
