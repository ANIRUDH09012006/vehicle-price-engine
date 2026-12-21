"""Create a small deterministic trusted model for the container smoke test."""
from pathlib import Path
import sys

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.preprocessing import OrdinalEncoder

from src.features import add_features, make_history_features
from src.pricing_bundle import BASE, CATS, HISTORY, History, PricingBundle, encode_features

days = pd.date_range('2025-01-01', periods=45)
sales = pd.DataFrame({
    'row_id': range(len(days)), 'sale_day': days, 'year': 2020,
    'odometer': [20000 + i * 100 for i in range(len(days))], 'condition': 35,
    'state': 'ca', 'make': 'ford', 'model': 'focus', 'trim': '__unknown__',
    'body': '__unknown__', 'transmission': '__unknown__',
})
sales = add_features(sales)
sales[HISTORY] = make_history_features(sales)[HISTORY]
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(sales[CATS])
X = encode_features(sales, encoder, BASE + HISTORY)
model = LGBMRegressor(n_estimators=3, n_jobs=1, verbosity=-1).fit(X, 30000 - sales.odometer)
PricingBundle(encoder, model, History.from_sales(sales), 'synthetic-fixture', days[-1].date()).save(Path(sys.argv[1]))
