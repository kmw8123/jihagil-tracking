"""Local magnetic direction and distance alignment."""
from pathlib import Path
from uah_trial.verify import digest

HERE = Path(__file__).resolve().parent


def stamps(keys):
    return {k: digest(HERE/k) for k in keys.split()}
