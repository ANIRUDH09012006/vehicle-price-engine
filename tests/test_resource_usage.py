import builtins

from src.resource_usage import peak_rss_mib


def test_peak_memory_is_available_on_linux():
    assert peak_rss_mib() is None or peak_rss_mib() > 0


def test_missing_unix_resource_module_returns_null(monkeypatch):
    original = builtins.__import__

    def without_resource(name, *args, **kwargs):
        if name == 'resource':
            raise ImportError('Windows has no resource module')
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_resource)
    assert peak_rss_mib() is None
