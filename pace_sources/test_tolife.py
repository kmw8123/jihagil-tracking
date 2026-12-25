from hashlib import sha256
from io import BytesIO
import json
from unittest import TestCase
from zipfile import ZipFile

from .tolife import HEADERS, HERE, PACES, _pilot


def artificial(groups=20, invalid=False):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr("data/reference/pooled.csv", "unreadable")
        for i in range(groups, 0, -1):
            for pace in PACES:
                for filename, columns in HEADERS.items():
                    stem = f"wearables/{i}/Phone" if filename != "ref_speed.csv" else f"reference/{i}"
                    second = "0" if invalid else "0.02"
                    payload = [columns, "0" + ",0" * columns.count(","),
                               second + ",1" * columns.count(",")]
                    text = "\n".join(payload) if i <= 2 else "sealed"
                    z.writestr(f"data/{stem}/{pace}_pace/{filename}", text)
    return buf


class Tolife(TestCase):
    def test_only_pilot_people_are_decoded(self):
        with ZipFile(artificial()) as z:
            records = list(_pilot(z))
            self.assertEqual([x.pace for x in records], list(PACES) * 2)
            for record in records:
                self.assertEqual(record.acceleration.shape, (2, 4))
                self.assertEqual(record.orientation.shape, (2, 4))
                self.assertEqual(record.reference.shape, (2, 2))
                self.assertEqual(set(vars(record)), {"pace","acceleration","orientation","reference"})

    def test_selection_and_clock_guards(self):
        for blob in (artificial(groups=19), artificial(groups=21), artificial(invalid=True)):
            with ZipFile(blob) as z, self.assertRaises(ValueError):
                list(_pilot(z))

    def test_source_and_decision(self):
        doc = json.loads((HERE / "pilot.json").read_text("utf8"))
        self.assertEqual(doc["sealedWalks"], 54)
        self.assertEqual(doc["sealedPeople"], 18)
        self.assertEqual(doc["developmentWalks"], 6)
        self.assertFalse(doc["phoneGyroscope"])
        self.assertGreater(doc["accelEndMinusReferenceEndS"][-1], .25)
        for name, value in doc["source"].items():
            self.assertEqual(value, sha256((HERE / name).read_text("utf8").encode()).hexdigest())
