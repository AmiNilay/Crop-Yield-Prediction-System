"""Project package. Records which files it was loaded from.

Streamlit Cloud updates files under a running process, which keeps already
imported modules and cached models. The dashboard compares LOADED_VERSION with
source_version() to detect that and reload.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def source_version() -> int:
    """Fingerprint of the code, model and data files on disk."""
    files = [
        path
        for folder, pattern in (("src", "**/*.py"), ("models", "*"), ("data", "*.json"), ("data/raw", "*.csv"))
        for path in (_ROOT / folder).glob(pattern)
        if path.is_file()
    ]
    return hash(tuple(sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)))


LOADED_VERSION = source_version()
