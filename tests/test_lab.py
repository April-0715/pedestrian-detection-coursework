"""Contract and numeric parity checks for the teaching lab."""

import io
import itertools
import json
import unittest
from collections import Counter
from unittest.mock import Mock

import cv2
import numpy as np
from flask import Flask

from src.system.lab import DATA, METRICS, MODELS, classify, create_lab

HAS_FIXTURES = (DATA / "splits/test.txt").is_file() and all((METRICS / f"preds_{m}.json").is_file() for m in MODELS)


class TestLab(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        self.loader = Mock()
        app.register_blueprint(create_lab(self.loader))
        self.client = app.test_client()

    def test_duplicate_offset_background_and_missed(self):
        truth = [[0, 0, 10, 10], [50, 50, 100, 100]]
        preds = [
            {"bbox": truth[0], "score": 0.6},
            {"bbox": truth[0], "score": 0.9},
            {"bbox": [55, 55, 60, 60], "score": 0.5},
            {"bbox": [110, 110, 120, 120], "score": 0.25},
            {"bbox": truth[1], "score": 0.24},
        ]
        hits = classify(truth, preds, 0.25, 0.5)
        self.assertEqual([h["kind"] for h in hits], ["tp", "fp", "fp", "fp", "fn"])
        self.assertEqual([h["reason"] for h in hits[1:4]], ["重复检测", "定位偏差", "未与标注重叠"])
        self.assertEqual(hits[0]["score"], 0.9)
        self.assertEqual(hits[-1]["target"], 1)

    def test_exact_boundary(self):
        pred = [{"score": 0.5, "bbox": [0, 0, 5, 10]}]
        truth = [[0, 0, 10, 10]]
        self.assertEqual(classify(truth, pred, 0.5, 0.5)[0]["kind"], "tp")
        self.assertEqual(classify(truth, pred, 0.5, 0.55)[1]["kind"], "fn")

    @unittest.skipUnless(HAS_FIXTURES, "Dataset and per-image predictions required")
    def test_full_split_matches_archived_counts(self):
        samples = self.client.get("/api/lab/samples").get_json()
        self.assertEqual(len(samples), 94)
        self.assertEqual(sum(s["count"] for s in samples), 1863)
        counts = {k: Counter() for k in MODELS}
        for sample in samples:
            key = sample["id"]
            with self.client.get("/api/lab/image/" + key) as image:
                self.assertEqual(image.status_code, 200)
            data = self.client.get("/api/lab/compare/" + key).get_json()
            for k, boxes in data["models"].items():
                counts[k].update(b["kind"] for b in boxes)
                matched = [b["target"] for b in boxes if b["kind"] in ("tp", "fn")]
                self.assertEqual(sorted(matched), list(range(sample["count"])))
        for key in MODELS:
            saved = json.loads((METRICS / f"{key}.json").read_text(encoding="utf8"))
            for name in ("tp", "fp", "fn"):
                self.assertEqual(counts[key][name], saved["counts"][name], (key, name))
        self.loader.assert_not_called()

    @unittest.skipUnless(HAS_FIXTURES, "Dataset and per-image predictions required")
    def test_sweep_matches_sample_counts_and_dataset_breakdown(self):
        data = self.client.get("/api/lab/sweep?iou=50").json
        for model in MODELS:
            curve = data["all"][model]
            self.assertEqual(len(curve), 19)
            self.assertEqual(curve[4][0] + curve[4][2], 1863)
            for j, row in enumerate(curve):
                self.assertEqual(
                    row, np.sum([v[model][j] for k, v in data.items() if k != "all"], axis=0).tolist()
                )
            self.assertTrue(all(x[0] >= y[0] and x[1] >= y[1] for x, y in itertools.pairwise(curve)))
        self.assertEqual(data["all"]["yolov8n"][4], [1069, 488, 794])
        self.assertEqual(self.client.get("/api/lab/sweep?iou=bad").status_code, 400)

    @unittest.skipUnless(HAS_FIXTURES, "Dataset and per-image predictions required")
    def test_error_index(self):
        rows = self.client.get("/api/lab/errors?model=yolov8n&conf=0.25&iou=0.5").json
        self.assertEqual(len(rows), 94)
        self.assertEqual(sum(r["fp"] for r in rows), 488)
        self.assertEqual(sum(r["fn"] for r in rows), 794)
        self.assertEqual(self.client.get("/api/lab/errors?model=other").status_code, 400)

    def test_optional_experiment(self):
        if not self.client.get("/api/lab/runs").json["available"]:
            self.skipTest("optional GPU runs missing")
        data = self.client.get("/api/lab/sweep?run=lab&iou=50").json
        for m, tag in [("yolov8n", "lab_yolo640"), ("ssdlite", "lab_ssd15")]:
            counts = json.loads((METRICS / (tag + ".json")).read_text(encoding="utf8"))["counts"]
            self.assertEqual(data["all"][m][4], [counts[k] for k in ["tp", "fp", "fn"]])

    @unittest.skipUnless(HAS_FIXTURES, "Dataset and per-image predictions required")
    def test_invalid_inputs(self):
        key = self.client.get("/api/lab/samples").get_json()[0]["id"]
        for query in ["iou=0", "iou=nan", "conf=inf", "conf=bad"]:
            self.assertEqual(self.client.get(f"/api/lab/compare/{key}?{query}").status_code, 400)
        self.assertEqual(self.client.get("/api/lab/image/README.md").status_code, 404)
        self.assertEqual(self.client.get("/api/lab/compare/unknown").status_code, 404)
        self.assertEqual(
            self.client.post(
                "/api/lab/upload", data={"file": (io.BytesIO(b"bad"), "x.jpg")}
            ).status_code,
            400,
        )
        self.loader.assert_not_called()

    def test_upload_has_no_fabricated_ground_truth(self):
        self.loader.return_value.detect.return_value = ([{"bbox": [1, 2, 3, 4], "score": 0.8}], 1.0)
        _, png = cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))
        r = self.client.post("/api/lab/upload", data={"file": (io.BytesIO(png), "x.png")})
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(r.json["truth"])
        self.assertEqual(set(r.json["models"]), set(MODELS))
        self.assertTrue(all(row[0]["kind"] == "pred" for row in r.json["models"].values()))
        self.assertEqual(self.loader.call_count, 3)
