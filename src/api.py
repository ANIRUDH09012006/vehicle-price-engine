"""Serve predictions from an operator-provisioned local pricing bundle."""
from datetime import date
from hashlib import sha256
import math
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
import joblib
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .pricing_bundle import BASE, CATS, HISTORY, PricingBundle


class EstimateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    saledate: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$')
    year: int = Field(ge=1900, le=9999)
    odometer: FiniteFloat = Field(ge=0, le=10_000_000)
    condition: FiniteFloat | None = Field(default=None, ge=0, le=50)
    make: str = Field(min_length=1, max_length=128)
    model: str = Field(min_length=1, max_length=128)
    state: str = Field(min_length=1, max_length=128)
    trim: str | None = Field(default=None, max_length=128)
    body: str | None = Field(default=None, max_length=128)
    transmission: str | None = Field(default=None, max_length=128)


def create_app(bundle_path: Path | None = None) -> FastAPI:
    path = bundle_path or Path(os.environ.get('VEHICLE_BUNDLE', 'outputs/pricing.joblib'))
    # joblib files are executable. Only load an operator-provisioned artifact.
    bundle = joblib.load(path) if path.is_file() else None
    if bundle is not None and not isinstance(bundle, PricingBundle):
        raise ValueError('Expected a pricing bundle from the full benchmark')
    app = FastAPI(title='Vehicle Pricing')
    model_id = None if bundle is None else 'lightgbm-with-history-' + sha256(
        (bundle.source_sha256 + bundle.train_end.isoformat() + bundle.model.__class__.__name__).encode()
    ).hexdigest()[:16]

    @app.get('/health')
    def health():
        if bundle is None:
            raise HTTPException(503, 'Pricing bundle unavailable')
        return {'ready': True, 'history_through': bundle.history.last_day, 'model_id': model_id}

    def prepare(request):
        if bundle is None:
            raise HTTPException(503, 'Pricing bundle unavailable')
        try:
            sale_day = date.fromisoformat(request.saledate)
            if request.year > sale_day.year + 1:
                raise ValueError('Vehicle year exceeds sale year plus one')
            features = bundle.matrix(request.model_dump())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return sale_day, features

    @app.post('/predict')
    def predict(request: EstimateRequest):
        sale_day, features = prepare(request)
        estimate = float(bundle.model.predict(features)[0])
        if not math.isfinite(estimate):
            raise HTTPException(500, 'Model returned an invalid estimate')
        return {
            'model_id': model_id,
            'estimate': round(estimate, 2),
            'currency': 'USD',
            'training_through': bundle.train_end,
            'history_before': sale_day,
            'source_sha256': bundle.source_sha256,
        }

    @app.post('/explain')
    def explain(request: EstimateRequest):
        _, features = prepare(request)
        contributions = bundle.model.predict(features, pred_contrib=True)[0]
        baseline = float(contributions[-1])
        parts = dict(zip(BASE + HISTORY + CATS, map(float, contributions[:-1])))
        estimate = float(bundle.model.predict(features)[0])
        if not math.isfinite(estimate) or not math.isclose(
            baseline + math.fsum(parts.values()), estimate, abs_tol=1e-5
        ):
            raise HTTPException(500, 'TreeSHAP contributions did not match prediction')
        return {'model_id': model_id, 'estimate': estimate, 'baseline': baseline, 'contributions': parts, 'currency': 'USD'}

    return app
