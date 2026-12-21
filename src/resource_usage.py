"""Optional process peak-memory reading across benchmark platforms."""
import platform


def peak_rss_mib():
    """Return a comparable MiB value where stdlib peak RSS is available.

    Unix reports a high-water mark. Windows has no stdlib equivalent, so
    the benchmark records null rather than failing at import time.
    """
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024**2 if platform.system() == 'Darwin' else 1024
    return value / divisor
