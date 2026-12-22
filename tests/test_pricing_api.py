from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('fastapi')
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from src.api import create_app
from src.features import add_features, make_history_features
from src.full_benchmark import fit_encoder
from src.pricing_bundle import BASE, HISTORY, History, PricingBundle, encode_features


def test_bundle_matches_offline_history_and_serves_estimate(tmp_path):
    sales = pd.DataFrame([
        ('2025-01-01', 'ford', 'focus'),
        ('2025-01-02', 'ford', 'focus'),
        ('2025-01-31', 'ford', 'focus'),
        ('2025-01-31', 'honda', 'civic'),
        ('2025-02-01', 'ford', 'focus'),
    ], columns=['sale_day', 'make', 'model'])
    sales['sale_day'] = pd.to_datetime(sales['sale_day'])
    sales = sales.assign(row_id=range(len(sales)), state='ca', year=2020,
                         odometer=25000., condition=42., trim='se',
                         body='sedan', transmission='auto')
    sales = add_features(sales)
    sales[HISTORY] = make_history_features(sales)[HISTORY]
    encoder = fit_encoder(sales)
    features = encode_features(sales, encoder, BASE + HISTORY)
    model = DummyRegressor().fit(features, np.full(len(sales), 12000.50))
    bundle = PricingBundle(encoder, model, History.from_sales(sales), 'fixture', date(2025, 1, 31))
    artifact = tmp_path/'pricing.joblib'
    bundle.save(artifact)
    payload = dict(saledate='2025-02-01', year=2020, odometer=25000, condition=42,
                   state='CA', make='Ford', model='Focus', trim='SE',
                   body='Sedan', transmission='Auto')
    np.testing.assert_array_equal(bundle.matrix(payload), features[-1:])
    assert bundle.matrix(payload)[0, len(BASE) + 2] == pytest.approx(2/3)
    with TestClient(create_app(artifact)) as client:
        health = client.get('/health')
        assert health.status_code == 200
        result = client.post('/predict', json=payload)
        assert result.json()['estimate'] == 12000.50
        assert result.json()['model_id'] == health.json()['model_id']
        assert client.post('/explain', json=payload).json()['model_id'] == health.json()['model_id']
        assert result.json()['history_before'] == '2025-02-01'
        assert client.post('/predict', json={**payload, 'sellingprice': 12000}).status_code == 422
        assert client.post('/predict', json={**payload, 'saledate': '2025-02-03'}).status_code == 422
    with TestClient(create_app(tmp_path/'unavailable')) as client:
        assert client.get('/health').status_code == 503
