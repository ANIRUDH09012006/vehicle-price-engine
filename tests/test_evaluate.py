from src.evaluate import metrics
def test_metrics():
    assert metrics([1,2],[1,3])['mae']==.5
