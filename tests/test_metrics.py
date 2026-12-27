"""Unit tests for the unified detection metrics and data/artifact integrity."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import config as C  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402


class TestIoU(unittest.TestCase):
    def test_identical(self):
        self.assertAlmostEqual(M.box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_disjoint(self):
        self.assertEqual(M.box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

    def test_half_overlap(self):
        # intersection 50, union 150 -> 1/3
        self.assertAlmostEqual(M.box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3, places=6)

    def test_touching_edge(self):
        self.assertEqual(M.box_iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.gt = {
            "a": [{"bbox": [0, 0, 10, 10]}, {"bbox": [20, 20, 30, 30]}],
            "b": [{"bbox": [0, 0, 10, 10]}],
        }
        self.ds = {"a": "D1", "b": "D2"}

    def test_perfect(self):
        preds = {
            "a": [{"bbox": [0, 0, 10, 10], "score": 0.9}, {"bbox": [20, 20, 30, 30], "score": 0.8}],
            "b": [{"bbox": [0, 0, 10, 10], "score": 0.7}],
        }
        r = M.evaluate(preds, self.gt, self.ds, iou_thr=0.5, conf_thr=0.25)
        self.assertEqual(r["precision"], 1.0)
        self.assertEqual(r["recall"], 1.0)
        self.assertEqual(r["f1"], 1.0)
        self.assertEqual(r["mAP50"], 1.0)
        self.assertEqual(r["tp"], 3)
        self.assertEqual(r["fp"], 0)
        self.assertEqual(r["fn"], 0)

    def test_miss_and_false_positive(self):
        preds = {"a": [{"bbox": [0, 0, 10, 10], "score": 0.9},
                       {"bbox": [100, 100, 110, 110], "score": 0.5}], "b": []}
        r = M.evaluate(preds, self.gt, self.ds, iou_thr=0.5, conf_thr=0.25)
        self.assertAlmostEqual(r["precision"], 0.5, places=4)   # 1 TP / 2 dets
        self.assertAlmostEqual(r["recall"], 1 / 3, places=4)    # 1 TP / 3 GT
        self.assertAlmostEqual(r["f1"], 2 * 0.5 * (1 / 3) / (0.5 + 1 / 3), places=3)
        # TP ranked first -> AP = 1.0 for the single GT recall point at 1/3? envelope over recall 0..1/3 = 1.0 then 0
        # all-point AP integrates precision envelope over recall range [0, 1/3] -> 1/3
        self.assertAlmostEqual(r["mAP50"], 1 / 3, places=4)
        self.assertEqual(r["per_dataset"]["D1"]["recall"], 0.5)
        self.assertEqual(r["per_dataset"]["D2"]["recall"], 0.0)

    def test_conf_threshold_filters(self):
        preds = {"a": [{"bbox": [0, 0, 10, 10], "score": 0.2}], "b": []}
        r = M.evaluate(preds, self.gt, self.ds, conf_thr=0.25)
        self.assertEqual(r["tp"], 0)   # below operating threshold
        self.assertEqual(r["fn"], 3)
        self.assertEqual(r["precision"], 0.0)

    def test_empty_preds(self):
        r = M.evaluate({}, self.gt, None, conf_thr=0.25)
        self.assertEqual((r["precision"], r["recall"], r["f1"], r["mAP50"]), (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(r["fn"], 3)

    def test_duplicate_detection_is_fp(self):
        preds = {"a": [{"bbox": [0, 0, 10, 10], "score": 0.9},
                       {"bbox": [1, 1, 11, 11], "score": 0.8},
                       {"bbox": [20, 20, 30, 30], "score": 0.7}], "b": []}
        r = M.evaluate(preds, self.gt, None, iou_thr=0.5, conf_thr=0.25)
        self.assertEqual(r["tp"], 2)
        self.assertEqual(r["fp"], 1)

    def test_map_range_perfect(self):
        preds = {
            "a": [{"bbox": [0, 0, 10, 10], "score": 0.9}, {"bbox": [20, 20, 30, 30], "score": 0.8}],
            "b": [{"bbox": [0, 0, 10, 10], "score": 0.7}],
        }
        m, aps = M.compute_map_range(preds, self.gt)
        self.assertEqual(m, 1.0)
        self.assertEqual(len(aps), 10)

    def test_ap_curve_basic(self):
        # 2 GT, flags: TP@0.9, FP@0.8, TP@0.7 -> precision envelope [1.0, 0.5, 0.667] -> env [1.0, 0.667, 0.667]
        flags = [(0.9, True), (0.8, False), (0.7, True)]
        ap = M._ap_from_flags(flags, n_gt=2)
        # recall reaches 0.5 at p=1.0, recall reaches 1.0 at p=0.667 -> AP = 1.0*0.5 + 0.667*0.5 = 0.8333
        self.assertAlmostEqual(ap, 0.8333, places=3)


class TestArtifacts(unittest.TestCase):
    """Integrity checks on generated artifacts (skipped if data not prepared)."""

    def setUp(self):
        if not (C.STATS_DIR / "summary.json").exists():
            self.skipTest("processed data not available; run prepare_datasets first")

    def test_dataset_totals_and_splits(self):
        import json
        s = json.loads((C.STATS_DIR / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(s["totals"]["datasets"], 3)
        self.assertEqual(s["totals"]["images"], 629)
        self.assertEqual(s["totals"]["pedestrians"], 13467)
        self.assertEqual(s["splits"]["train"]["total"], 440)
        self.assertEqual(s["splits"]["val"]["total"], 95)
        self.assertEqual(s["splits"]["test"]["total"], 94)
        self.assertEqual(s["widerperson_full_split"]["images"], 1000)
        self.assertEqual(s["widerperson_full_split"]["types"]["pedestrian"], 17833)

    def test_annotation_csv_columns(self):
        import pandas as pd
        df = pd.read_csv(C.ANNOT_DIR / "pedestrian_annotations.csv")
        self.assertEqual(len(df), 13467)
        for col in ["image_id", "dataset", "x1", "y1", "x2", "y2", "box_h", "category",
                    "occluded", "scale_type", "image_density"]:
            self.assertIn(col, df.columns)
        self.assertTrue((df["x2"] > df["x1"]).all())
        self.assertTrue((df["y2"] > df["y1"]).all())
        self.assertEqual(df["dataset"].nunique(), 3)

    def test_comparison_metrics_consistency(self):
        import json
        p = C.METRICS_DIR / "comparison.json"
        if not p.exists():
            self.skipTest("comparison.json not generated yet")
        c = json.loads(p.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(c["models"]), 3)
        for m in c["models"]:
            for k in ["precision", "recall", "f1", "mAP50", "mAP50_95"]:
                self.assertGreaterEqual(m[k], 0.0)
                self.assertLessEqual(m[k], 1.0)
            self.assertGreaterEqual(m["f1"], 0.0)
            self.assertEqual(m["eval_protocol"]["test_images"], 94)


if __name__ == "__main__":
    unittest.main(verbosity=2)
