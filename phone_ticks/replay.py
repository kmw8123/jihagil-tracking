"""Use the recorder's archive validation, opening only the selected motion channels."""
import argparse
import heapq
import json
import os
from pathlib import Path
import subprocess
import zipfile

from recorder.recording import _metadata, _rows


def events(path, *, rotation=False, delay_ms=0):
    """Never load GPS, labels, activity modes, magnetic field or wireless scans."""
    if type(delay_ms) is not int or not 0 <= delay_ms < 250:
        raise ValueError("Delay must be an integer from 0 to 249 milliseconds")
    with zipfile.ZipFile(path) as archive:
        meta = _metadata(archive)
        channels = ["acc", "gyro", "baro"]
        if rotation and "rotation" in meta["channels"]:
            channels.append("rotation")
        end = meta["duration_ns"]
        if end > 2**53 - 1:
            raise ValueError("Unsupported elapsed clock")
        yield {"gravity": "rotation" if "rotation" in channels else "none",
               "delay_ns": delay_ms * 1_000_000}
        for sample in heapq.merge(*(_rows(archive, meta, key) for key in channels)):
            yield {"channel": sample.channel, "t_ns": sample.t_ns,
                   "recv_ns": sample.recv_ns, "values": sample.values}
        yield {"end_ns": end}


def replay(path, *, rotation=False, with_model=False, delay_ms=0):
    """Replay through the same JS API used for live callbacks. Return counts only."""
    cmd = ["node", str(Path(__file__).with_suffix(".mjs"))]
    if with_model:
        from stride_bridge.packing import NAME
        cmd.append(str(Path(os.environ["LOCALAPPDATA"]) / "Jihagil" / "graphwalker-20374956" / NAME))
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True, encoding="utf8") as proc:
        try:
            for event in events(path, rotation=rotation, delay_ms=delay_ms):
                proc.stdin.write(json.dumps(event, separators=(",", ":"), allow_nan=False) + "\n")
            proc.stdin.close()
            report = proc.stdout.read()
            if proc.wait():
                raise ValueError("Offline replay failed")
            return json.loads(report)
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise


def main():
    args = argparse.ArgumentParser()
    args.add_argument("archive")
    args.add_argument("--rotation", action="store_true", help="allow rotation.csv if present")
    args.add_argument("--delay-ms", type=int, default=0, help="publication delay from 0 to 249 ms")
    args.add_argument("--with-model", action="store_true", help="use verified local stride model")
    options = args.parse_args()
    try:
        result = replay(options.archive, rotation=options.rotation, with_model=options.with_model,
                        delay_ms=options.delay_ms)
    except Exception:
        # Never print a local file name, exception details, row, or sensor sample.
        raise SystemExit("Recording, runtime or model unavailable or invalid") from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
