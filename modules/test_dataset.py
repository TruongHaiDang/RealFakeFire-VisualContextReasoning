import unittest
from collections import Counter
from create_dataset import samples
from modules.data import audit_rows


class DatasetTests(unittest.TestCase):
    def test_balanced_focus_pairs(self):
        rows, _ = audit_rows(list(samples()))
        self.assertEqual(len(rows), len({r["caption"] for r in rows}))
        for topic in ("vn", "lighter", "projection", "effects"):
            for split in ("train", "val", "test"):
                counts = Counter(
                    r["label"]
                    for r in rows
                    if r["template"] == topic and r["split"] == split
                )
                self.assertGreater(counts["REAL"], 0)
                self.assertEqual(counts["REAL"], counts["FAKE"])
