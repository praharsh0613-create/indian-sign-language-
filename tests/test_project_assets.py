import csv
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ProjectAssetsTest(unittest.TestCase):
    def test_ui_controls_exist(self):
        html = (ROOT / "web/index.html").read_text(encoding="utf-8")
        js = (ROOT / "web/app.js").read_text(encoding="utf-8")
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)), "Duplicate HTML IDs")
        controls = set(re.findall(r"\$\('([^']+)'\)", js))
        self.assertFalse(controls - set(ids), f"Missing controls: {controls - set(ids)}")

    def test_saved_results_are_consistent(self):
        reports = ROOT / "evaluation/reports"
        with (reports / "model_comparison.csv").open(encoding="utf-8", newline="") as f:
            models = list(csv.DictReader(f))
        selected = json.loads((reports / "best_model.json").read_text(encoding="utf-8"))
        self.assertTrue(models)
        self.assertTrue(all(0 <= float(m["accuracy"]) <= 1 for m in models))
        best = max(models, key=lambda m: (float(m["validation_macro_f1"]), float(m["validation_accuracy"])))
        self.assertEqual(best["model"], selected["selected_model"])
        self.assertAlmostEqual(float(best["accuracy"]), selected["test_metrics"]["accuracy"])

    @unittest.skipUnless((ROOT / "dataset/metadata/validation_report.json").is_file(), "Local dataset not installed")
    def test_saved_dataset_audit(self):
        report = json.loads((ROOT / "dataset/metadata/validation_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["valid"])
        self.assertEqual(report["classes"], 50)
        self.assertTrue(all(count == 50 for count in report["class_presence"].values()))


if __name__ == "__main__":
    unittest.main()