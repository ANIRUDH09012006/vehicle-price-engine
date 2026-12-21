"""Measure cross-period VIN overlap without using VIN as a model feature."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .split import chronological_split


def audit(source: Path) -> dict:
    with source.open('rb') as handle:
        source_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
    frame = pd.read_csv(source, usecols=['saledate', 'sellingprice', 'vin'], dtype={'vin': 'string'})
    day = pd.to_datetime(frame.saledate, format='mixed', utc=True, errors='coerce').dt.floor('D')
    price = pd.to_numeric(frame.sellingprice, errors='coerce')
    valid = day.notna() & price.notna() & np.isfinite(price) & price.gt(0)
    frame = frame.loc[valid, ['vin']].reset_index(drop=True)
    frame['sale_day'] = day.loc[valid].reset_index(drop=True)
    frame['row_id'] = np.arange(len(frame))
    split = chronological_split(frame).split.to_numpy()
    vin = frame.vin.str.strip().str.upper().replace('', pd.NA)
    groups = {name: set(vin.loc[split == name].dropna()) for name in ('train', 'validation', 'test')}
    heldout = vin.loc[split == 'test']
    known_train = heldout.isin(groups['train'])
    known_validation = heldout.isin(groups['validation'])
    return {
        'source_sha256': source_sha256, 'raw_rows': int(len(valid)),
        'retained_rows': int(len(frame)),
        'rows_by_split': {name: int((split == name).sum()) for name in groups},
        'nonempty_distinct_vins': {name: len(values) for name, values in groups.items()},
        'test_rows_with_vin': int(heldout.notna().sum()),
        'test_rows_seen_in_train': int(known_train.sum()),
        'test_rows_seen_in_validation': int(known_validation.sum()),
        'test_rows_seen_in_both': int((known_train & known_validation).sum()),
        'test_distinct_vins_seen_in_train': len(groups['test'] & groups['train']),
        'test_distinct_vins_seen_in_validation': len(groups['test'] & groups['validation']),
        'vin_is_predictor': False,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.source), indent=2) + '\n')
