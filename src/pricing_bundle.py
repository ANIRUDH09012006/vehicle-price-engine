"""Shared preprocessing and trusted local model bundles for pricing."""
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import tempfile

import joblib
import numpy as np
import pandas as pd

from .clean import clean
from .features import add_features

CATS = ['make', 'model', 'trim', 'body', 'transmission', 'state']
BASE = ['age', 'log1p_odometer', 'mileage_per_year', 'condition', 'sale_month', 'sale_year']
HISTORY = ['log_group_volume', 'log_state_volume', 'activity_share', 'history_available']


def encode_features(frame, encoder, columns):
    """Keep the categorical codes after the numeric columns."""
    return np.column_stack([frame[columns].to_numpy(dtype=np.float32),
                            encoder.transform(frame[CATS])])


@dataclass
class History:
    first_day: date
    last_day: date
    state: dict
    group: dict

    @classmethod
    def from_sales(cls, sales):
        dates = sales['sale_day'].dt.date
        return cls(
            dates.min(), dates.max(),
            sales.groupby([dates, 'state'], sort=False).size().to_dict(),
            sales.groupby([dates, 'make', 'model', 'state'], sort=False).size().to_dict(),
        )

    def features(self, row):
        day = row.sale_day.date()
        window_start = day - timedelta(days=30)
        if window_start < self.first_day or day > self.last_day + timedelta(days=1):
            raise ValueError('Auction history does not cover the full requested 30-day window')
        days = [window_start + timedelta(days=i) for i in range(30)]
        group = sum(self.group.get((d, row.make, row.model, row.state), 0) for d in days)
        state = sum(self.state.get((d, row.state), 0) for d in days)
        return [np.log1p(group), np.log1p(state), group / state if state else 0.0, int(state > 0)]


@dataclass
class PricingBundle:
    encoder: object
    model: object
    history: History
    source_sha256: str
    train_end: date

    def matrix(self, payload):
        # The placeholder only satisfies the shared cleaning schema and never
        # reaches the predictor. Public inputs cannot set it.
        frame, _ = clean(pd.DataFrame([{**payload, 'sellingprice': 1}]))
        if frame.empty:
            raise ValueError('Invalid sale date')
        frame = add_features(frame)
        frame[HISTORY] = [self.history.features(frame.iloc[0])]
        return encode_features(frame, self.encoder, BASE + HISTORY)

    def predict(self, payload):
        return float(self.model.predict(self.matrix(payload))[0])

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / 'pricing.joblib'
            joblib.dump(self, temporary, compress=3)
            temporary.replace(path)


def error_slices(frame, truth, predictions):
    """Aggregate holdout errors without exporting row-level estimates."""
    cuts = {
        'age_years': pd.cut(frame.age, [-1, 3, 7, 12, np.inf], labels=['0–3', '4–7', '8–12', '13+']),
        'odometer': pd.cut(np.expm1(frame.log1p_odometer).round(6), [-1, 25000, 75000, 150000, np.inf],
                           labels=['≤25k', '25k–75k', '75k–150k', '>150k']),
        'state': frame.state,
    }
    errors = np.abs(np.asarray(truth) - np.asarray(predictions))
    result = {}
    for name, values in cuts.items():
        groups = pd.DataFrame({'group': values.astype('object').fillna('Missing').to_numpy(), 'error': errors})
        result[name] = [
            {'group': str(group), 'n': int(len(rows)), 'mae': float(rows.error.mean())}
            for group, rows in groups.groupby('group', sort=True)
        ]
    return result
