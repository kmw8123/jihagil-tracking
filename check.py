"""Cold-check a team checkout with release packs and generated examples."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def call(*args):
    print("+ python", *args, flush=True)
    env = {**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT, check=True, env=env)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true", help="Also build the original projection kernel (C++17)")
    args = cli.parse_args()
    call("datasets.py", "verify")
    call("-m", "unittest", "discover", "-q")
    # experiments is a namespace package. Discovery does not descend into it.
    call("-m", "unittest", "-q",
         "experiments.domestic_match.test_odometry", "experiments.domestic_heading.test_heading",
         "experiments.domestic_escalator.test_belt", "experiments.domestic_anchors.test_anchor",
         "experiments.domestic_planar.test_planar", "experiments.domestic_match.test_filters",
         "experiments.domestic_match.test_tracker")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        call("demo_data.py", p/"walks")
        call("-m","recorder.trajectory",p/"walks/raw","--manifest",p/"walks/sessions.csv","--out",p/"windows")
        call("-m","field_pilot.experiment",p/"walks/manifest.csv",p/"fit","--demo")
        call("-m","field_pilot.predict",p/"walks/raw/demo-test.zip",p/"pred.csv","--model",p/"fit/lock.json")
        call("-m","real.demo",p/"features")
        call("-m","real.workflow","predict",p/"features/test/fake4/walk.npz",p/"example.npz")
        call("-m","real.workflow","train",p/"features",p/"rank")
        call("-m","real.workflow","score",p/"features","--model",p/"rank")
        call("train_map.py","--toy","--out",p/"map")
        call("demo_map.py","--site","ddp","--run","2")
        call("graph_walk.py","--site","ddp")
        if args.native:
            call("native/run_demo.py")
            call("-m","unittest","-q","map_engine.regression")
    print("PASS. Release tests and synthetic demos. Run evaluate.py for the full benchmark.")


if __name__ == "__main__":
    main()
