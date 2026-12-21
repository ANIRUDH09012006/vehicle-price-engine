"""Local vehicle estimate and holdout dashboard."""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = 'http://127.0.0.1:8035'


def request(path, data):
    with requests.Session() as client:
        client.trust_env = False
        response = client.post(API + path, json=data, allow_redirects=False, timeout=10)
        if response.status_code != 200:
            raise ValueError(response.json().get('detail', 'The estimate service rejected the request.'))
        return response.json()


st.set_page_config(page_title='Vehicle price engine', layout='wide')
st.title('Vehicle price engine')
estimate, evaluation = st.tabs(['Estimate', 'Holdout performance'])
with estimate:
    with st.form('vehicle'):
        a, b, c = st.columns(3)
        sale_day = a.date_input('Sale date', value=None)
        year = a.number_input('Model year', min_value=1900, max_value=2100, step=1, value=2012)
        make = b.text_input('Make')
        model = b.text_input('Model')
        state = c.text_input('Auction state', max_chars=2)
        odometer = c.number_input('Odometer', min_value=0, max_value=10_000_000, step=100, value=45000)
        trim = a.text_input('Trim', placeholder='Optional')
        body = b.text_input('Body style', placeholder='Optional')
        transmission = c.text_input('Transmission', placeholder='Optional')
        condition = a.number_input('Condition score', min_value=0.0, max_value=50.0, value=None)
        submit = st.form_submit_button('Estimate price')
    if submit:
        if sale_day is None or not all(value.strip() for value in (make, model, state)):
            st.warning('Enter a sale date, make, model and state.')
        else:
            payload = dict(saledate=sale_day.isoformat(), year=year, odometer=odometer,
                           condition=condition, make=make, model=model, state=state,
                           trim=trim or None, body=body or None, transmission=transmission or None)
            try:
                result = request('/predict', payload)
            except (ValueError, requests.RequestException):
                st.error('Estimate unavailable. Check the inputs and local API.')
            else:
                st.metric('Estimated sale price', f"${result['estimate']:,.2f}")
                st.caption(f"Training through {result['training_through']} · history before {result['history_before']}")
                try:
                    explanation = request('/explain', payload)
                except (ValueError, requests.RequestException):
                    st.warning('Explanation unavailable for this estimate.')
                else:
                    deltas = pd.Series(explanation['contributions'], name='USD contribution')
                    deltas = deltas.loc[deltas.abs().sort_values(ascending=False).index]
                    st.bar_chart(deltas)
                    st.caption(f"TreeSHAP baseline ${explanation['baseline']:,.2f}.")

with evaluation:
    path = Path(os.environ.get('VEHICLE_METRICS', 'outputs/replay.json'))
    try:
        report = json.loads(path.read_text())
        model_metrics = report['results']['lightgbm_with_history']
        median = report['results']['median']
    except (ValueError, OSError, KeyError):
        st.info('Run the full benchmark and point VEHICLE_METRICS at the resulting JSON.')
    else:
        left, middle, right = st.columns(3)
        left.metric('LightGBM MAE', f"${model_metrics['mae']:,.2f}")
        middle.metric('Training median baseline MAE', f"${median['mae']:,.2f}")
        right.metric('Held-out auction records', f"{report['test_rows']:,}")
        slices = report.get('holdout_error_slices')
        if not slices:
            st.info('Rerun the benchmark to generate error slices.')
        else:
            names = {'age_years': 'Vehicle age', 'odometer': 'Odometer', 'state': 'Auction state'}
            field = st.selectbox('Group by', tuple(names), format_func=names.get)
            data = pd.DataFrame(slices[field])
            st.plotly_chart(px.bar(data, x='group', y='mae', hover_data=['n'],
                                   labels={'group': names[field], 'mae': 'Mean absolute error (USD)', 'n': 'Records'}),
                            use_container_width=True)
            st.dataframe(data, hide_index=True, use_container_width=True)
