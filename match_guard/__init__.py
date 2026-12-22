"""Transfer a magnetic similarity model and test coverage-aware tracking."""
from pathlib import Path
from uah_trial.verify import digest

HERE = Path(__file__).resolve().parent


def __getattr__(name):
    # Keep offline verification free of training and numerical dependencies.
    if name in ('sv', 'LOCAL'):
        from field16.prepare import sv
        return sv if name == 'sv' else sv.LOCAL/'match_guard'
    raise AttributeError(name)


def stamps(names):
    return {k: digest(HERE/k) for k in names.split()}
