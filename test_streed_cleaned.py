"""Check that data/streed-cleaned loses nothing from data/streed and keeps its one-hot groups.

Run: .venv/bin/python -B -m unittest -v test_streed_cleaned
"""

import json
from pathlib import Path
import unittest

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


class StreedCleanedTests(unittest.TestCase):
    def test_every_dataset_rebuilds_exactly_from_its_cleaned_copy(self):
        attributes = json.loads((DATA / "streed-cleaned" / "attributes.json").read_text())
        originals = sorted((DATA / "streed").glob("*.csv"))
        self.assertEqual(sorted(attributes), [path.stem for path in originals])
        for path in originals:
            with self.subTest(dataset=path.stem):
                info = attributes[path.stem]
                original = np.loadtxt(path, dtype=int, ndmin=2)
                cleaned = np.loadtxt(DATA / "streed-cleaned" / path.name, dtype=int, ndmin=2)
                np.testing.assert_array_equal(cleaned[:, 0], original[:, 0])
                width = len(info["kept"]) + len(info["pairs"])
                self.assertEqual(width, original.shape[1] - 1)
                rebuilt = np.zeros((len(cleaned), width), dtype=int)
                rebuilt[:, info["kept"]] = cleaned[:, 1:]
                for kept, dropped in info["pairs"]:
                    self.assertEqual(dropped, kept + 1)
                    self.assertNotIn(dropped, info["kept"])
                    rebuilt[:, dropped] = 1 - rebuilt[:, kept]
                np.testing.assert_array_equal(rebuilt, original[:, 1:])
                for group in info["groups"]:
                    self.assertGreaterEqual(len(group), 2)
                    np.testing.assert_array_equal(cleaned[:, [1 + j for j in group]].sum(1), 1)


if __name__ == "__main__":
    unittest.main()
