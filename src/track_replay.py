"""Log the benchmark and a served TreeSHAP replay to a local MLflow store."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import mlflow

from .api import create_app


def run(bundle: Path, metrics: Path, example: Path, tracking: Path) -> str:
    report = json.loads(metrics.read_text())
    payload = json.loads(example.read_text())
    with TestClient(create_app(bundle)) as client:
        prediction = client.post('/predict', json=payload)
        prediction.raise_for_status()
        explanation = client.post('/explain', json=payload)
        explanation.raise_for_status()
    predicted, explained = prediction.json(), explanation.json()
    if predicted['source_sha256'] != report['source_sha256']:
        raise ValueError('Bundle and benchmark source digests differ')
    if round(explained['estimate'], 2) != predicted['estimate']:
        raise ValueError('Benchmark model does not explain the served estimate')

    with bundle.open('rb') as handle:
        bundle_digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    model = report['results']['lightgbm_with_history']
    mlflow.set_tracking_uri(tracking.resolve().as_uri())
    mlflow.set_experiment('vehicle-pricing')
    with mlflow.start_run() as replay:
        run_id = replay.info.run_id
        mlflow.log_params({
            'model': 'lightgbm_with_history', 'bundle_sha256': bundle_digest,
            'source_sha256': report['source_sha256'], 'train_rows': report['train_rows'],
            'test_rows': report['test_rows'], 'num_leaves': report['selected_lightgbm_num_leaves'],
        })
        mlflow.log_metrics({k: model[k] for k in ('mae', 'rmse', 'r2', 'mae_reduction_vs_median_pct')})
        mlflow.log_metric('treeshap_additivity_error', abs(
            explained['baseline'] + math.fsum(explained['contributions'].values()) - explained['estimate']))
        mlflow.log_dict(explained, 'explanation.json')
    saved = mlflow.get_run(run_id).data
    if saved.params['bundle_sha256'] != bundle_digest or saved.metrics['mae'] != model['mae']:
        raise RuntimeError('Could not reload tracked benchmark evidence')
    return run_id


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('bundle', 'metrics', 'example', 'tracking'):
        parser.add_argument('--' + argument, type=Path, required=True)
    args = parser.parse_args()
    print(run(args.bundle, args.metrics, args.example, args.tracking))
