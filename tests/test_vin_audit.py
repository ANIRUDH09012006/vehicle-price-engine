import pandas as pd

from src.vin_audit import audit


def test_cross_period_overlap_ignores_missing_vin_and_bad_price(tmp_path):
    source = tmp_path / 'cars.csv'
    pd.DataFrame({
        'saledate': ['2020-01-01', '2020-01-01', '2020-01-02', '2020-01-02',
                     '2020-01-03', '2020-01-03', '2020-01-03', '2020-01-04'],
        'sellingprice': [1, 2, 3, 4, 5, 6, 7, -1],
        'vin': ['A', ' ', 'B', 'A', 'a', 'B', None, 'A'],
    }).to_csv(source, index=False)
    result = audit(source)
    assert result['retained_rows'] == 7
    assert result['rows_by_split'] == {'train': 2, 'validation': 2, 'test': 3}
    assert result['test_rows_with_vin'] == 2
    assert result['test_rows_seen_in_train'] == 1
    assert result['test_rows_seen_in_validation'] == 2
    assert result['test_rows_seen_in_both'] == 1
    assert result['vin_is_predictor'] is False
