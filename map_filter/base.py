"""Forty training windows, synthetic initial bearings, local map exercise only."""
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys
from graph_walker.fetch import ROOT
from imu_bridge.replay import windows
from pace_transfer.export import NAME


def run(folder):
    inputs = [[{k: v for k, v in tick.items() if k in ('seconds', 'accel', 'gyro', 'gravity')}
               for tick in batch] for batch in islice(windows(), 40)]
    command = ['node', str(Path(__file__).with_suffix('.mjs')), str(folder), str(ROOT / NAME)]
    subprocess.run(command, input=json.dumps(inputs, allow_nan=False).encode(), check=True, timeout=360)


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())
