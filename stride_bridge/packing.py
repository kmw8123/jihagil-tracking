"""Read-only deployment format for the already frozen FF_p1 regressor."""
from hashlib import sha256
import math
import struct
import zlib

MAGIC = b"JHPACE01"
HEADER = struct.Struct("<8sHHHH")
NODE = struct.Struct("<hHd")
NAME = "stride-ffp1-v1.bin"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def encode(model):
    """Tree-local preorder. Children are the next record and the right offset."""
    check(model.n_features_in_ == 24 and model.n_outputs_ == 1, "wrong input/output layout")
    check(len(model.estimators_) == 96 and model.max_depth == 9, "unexpected forest")
    payload = bytearray(HEADER.pack(MAGIC, 24, 96, 9, 0))
    for estimator in model.estimators_:
        tree = estimator.tree_
        n = tree.node_count
        check(1 <= n <= 1023 and tree.max_depth <= 9, "invalid depth")
        payload.extend(struct.pack("<H", n))
        for i in range(n):
            left, right = int(tree.children_left[i]), int(tree.children_right[i])
            if left < 0:
                check(left == right == -1, "bad leaf")
                feature, right, value = -1, 0, float(tree.value[i, 0, 0])
            else:
                feature = int(tree.feature[i])
                check(left == i + 1 and left < right < n and 0 <= feature < 24, "not preorder")
                value = float(tree.threshold[i])
            check(math.isfinite(value), "invalid threshold or speed")
            payload.extend(NODE.pack(feature, right, value))
    payload.extend(struct.pack("<I", zlib.crc32(payload)))
    return bytes(payload)


def export(model, create=False):
    from graph_walker.fetch import ROOT
    path = ROOT / NAME
    data = encode(model)
    if create and not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
    check(path.read_bytes() == data, "local export differs from the verified forest")
    return path, {"bytes": len(data), "sha256": sha256(data).hexdigest(),
                  "trees": len(model.estimators_), "features": model.n_features_in_,
                  "nodes": sum(int(e.tree_.node_count) for e in model.estimators_)}
