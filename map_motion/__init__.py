"""Restore position hypotheses over a metric floor plan, without test-route geotags."""
from pathlib import Path
from uah_trial.verify import digest

HERE = Path(__file__).resolve().parent
MODES = ('full', 'sparse', 'none', '0', '40', '80')


def stamps(keys):
    return {k: digest(HERE/k) for k in keys.split()}
