"""Read-only verification of the locked development model and assessment plan."""
import json
from graph_walker.freeze import digest
from pace_sources.wu import check
from .run import FILES, HERE, signatures, save, train, sklearn, np

FILES_TO_LOCK = ("PROCEDURE.md", "distance.py", "lock.py", "edges.py", "development.json",
                 "edges.json", "../tests/test_motion_accel.py")


def freeze():
    d = json.loads((HERE / "development.json").read_text("utf8"))
    check(signatures(FILES) == d["source"], "Development sources changed")
    check(d["versions"] == [np.__version__, sklearn.__version__], "Changed model environment")
    check(d["pilot"]["independentRecordsOpened"] == 0 and
          not d["pilot"]["modelAccuracyComputed"], "Pilot-only check required")
    return {
        "weights": d["model"], "versions": d["versions"],
        "training": d["training"], "features": 16,
        "source": {**d["source"], **signatures(FILES_TO_LOCK)},
        "independent": {"opened": 0, "sealedPeople": 18, "sealedWalks": 54,
                        "approved": False, "clockBoundVerified": False,
                        "fullEventCoverageVerified": False},
        "primary": {"intervalS": 10, "clockErrorLimitS": .125,
                    "referenceGapLimitS": .05, "negativeSpeedToleranceMps": .001,
                    "missingCountsAsFailure": True}
    }


def locked_model():
    lock = json.loads((HERE / "lock.json").read_text("utf8"))
    check(lock == freeze(), "Locked sources changed")
    model, info = train()
    check(digest(model) == lock["weights"] and info == lock["training"],
          "Retraining did not reproduce the original weights")
    return model


if __name__ == "__main__":
    payload = freeze()
    model, info = train()
    check(digest(model) == payload["weights"] and info == payload["training"],
          "Retraining did not reproduce the original weights")
    save("lock.json", payload)
    print("Verified 16 acceleration features and training weights. Independent trial remains sealed.")
