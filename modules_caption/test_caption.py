import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib

from modules_caption import data, features
from modules_caption.classifiers import conflicts, fit, metrics, predict


class CaptionTests(unittest.TestCase):
    def test_manifest(self):
        with TemporaryDirectory() as temp, patch.object(data, "DATA", Path(temp)):
            rows = []
            for i in range(9):
                name = str(i)
                (Path(temp) / name).write_text(name)
                rows.append(
                    {
                        "path": name,
                        "sample_id": name,
                        "source_group": name,
                        "provenance": "unit",
                        "split": data.SPLITS[i // 3],
                        "label": data.LABELS[i % 3],
                    }
                )
            path = Path(temp) / "demo.jsonl"

            def run():
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                return data.audit(path)

            self.assertEqual(len(run()[0]), 9)
            for k, v in [
                ("path", "1"),
                ("source_group", "0"),
                ("label", 0),
                ("path", "pairs/test.jpg"),
                ("path", data.CLIP),
            ]:
                with (
                    self.subTest(k=k, v=v),
                    patch.dict(rows[-1], {k: v}),
                    self.assertRaises(ValueError),
                ):
                    run()

    def test_cache(self):
        with TemporaryDirectory() as temp, patch.object(features, "STORE", Path(temp)):

            def get(prompt, content, value):
                return features.cached("caption", prompt, content, lambda: value)[
                    "value"
                ]

            self.assertEqual(get("a", "x", 1), 1)
            self.assertEqual(get("a", "x", 2), 1)
            self.assertEqual(get("b", "x", 3), 3)
            self.assertEqual(get("a", "y", 4), 4)

    def test_labels_and_metrics(self):
        self.assertEqual(
            features.DIRECT,
            {"PHYSICAL": "REAL", "IMITATION": "FAKE", "NO_FIRE": "NO_FIRE"},
        )
        m = metrics(
            ["REAL", "FAKE", "FAKE", "FAKE"],
            ["REAL", "NO_FIRE", "INVALID", "REAL"],
            ["REAL", "FAKE"],
        )
        self.assertEqual(m["out_of_scope"], {"NO_FIRE": 1, "INVALID": 1})
        self.assertAlmostEqual(m["real_fpr"], 1 / 3)
        self.assertEqual(m["accuracy"], 0.25)
        self.assertIsNone(metrics(["REAL"], ["REAL"], ["REAL", "FAKE"])["real_fpr"])

    def test_roundtrip(self):
        rows = [
            {
                "label": label,
                "caption": label + " flame",
                "vector": [int(i == j) for j in range(3)],
            }
            for i, label in enumerate(data.LABELS)
        ]
        bundle, results, _ = fit(rows, rows, 42, 3)
        self.assertEqual(len(results), 13)
        samples = [
            dict(rows[0], path="one", label="REAL"),
            dict(rows[0], path="two", label="FAKE"),
        ]
        self.assertEqual(conflicts(samples)["sample_rate"], 1)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model"
            joblib.dump(bundle, path)
            a, b = predict(joblib.load(path), samples)
            self.assertEqual(a, b)
            self.assertEqual(a, predict(bundle, samples[:1])[0])
