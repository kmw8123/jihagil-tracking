import argparse
import json
from .audit import report

parser=argparse.ArgumentParser(description="IPIN 2025 official calibration inventory. No trajectory access.")
parser.add_argument("archive")
parser.add_argument("training_map")
parser.add_argument("--bitmap-dir",help="Optional private directory of original, authorized PNGs")
parser.add_argument("--ties",help="Optional independently verified pixel matches in local JSON")
args=parser.parse_args()
print(json.dumps(report(args.archive,args.training_map,bitmap_dir=args.bitmap_dir,ties=args.ties),
                 allow_nan=False,indent=2))
