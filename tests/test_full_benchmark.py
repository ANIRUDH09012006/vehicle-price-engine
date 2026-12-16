import pandas as pd
from src.full_benchmark import encode, score, CATS

def test_train_only_encoding():
    train = pd.DataFrame({c: ['known'] * 12 for c in CATS} | {'age': list(range(12))})
    test = pd.DataFrame({c: ['future'] for c in CATS} | {'age': [15]})
    a, [b] = encode(train, [test], ['age'])
    assert a.shape == (12,7)
    assert b[0,0] == 15
    assert (b[0,1:] == -1).all()

def test_percent_error_units():
    out = score([100, 200], [110, 180])
    assert out['mae'] == 15
    assert abs(out['mape_pct'] - 10) < 1e-9
