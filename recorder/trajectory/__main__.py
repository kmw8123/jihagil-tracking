import argparse
import json
from . import process_batch


def main():
    p = argparse.ArgumentParser(description="Convert local walk.v2 records into training windows")
    p.add_argument("source")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest")
    p.add_argument("--controls")
    p.add_argument("--exclusions")
    p.add_argument("--station-id")
    p.add_argument("--split", choices=["train", "val", "test", "unassigned"])
    try:
        result = process_batch(**vars(p.parse_args()))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
