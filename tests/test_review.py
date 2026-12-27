"""Check the archived dashboard against the same predictions shown in the lab."""
import json
import re
import unittest
from collections import Counter
from unittest.mock import patch

from src.system.app import app


class TestReview(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_classic_review(self):
        page = self.client.get("/classic").get_data(as_text=True)
        ids = re.findall(r'\bid="([^"]+)"', page)
        self.assertEqual(len(ids), len(set(ids)))
        script = self.client.get("/static/js/board.js")
        with script:
            self.assertEqual(script.status_code, 200)
            self.assertFalse(set(re.findall(r"\bel\('([^']+)'\)", script.get_data(as_text=True))) - set(ids))
        curves = json.loads(re.search(r'id="trainingData"[^>]*>(.*?)</script>', page, re.S)[1])
        for curve in curves.values():
            for key in ("map50", "map50_95", "train_box_loss"):
                self.assertEqual(len(curve["epochs"]), len(curve[key]))

    def test_missing_training_logs(self):
        with patch("src.system.app._read_json", return_value=None):
            page = self.client.get("/classic").get_data(as_text=True)
        self.assertIn('id="trainingData" type="application/json">{}</script>', page)

    def test_case_counts_match_report(self):
        info = self.client.get("/api/lab/runs").get_json()
        if not info.get("available") or not info.get("report"):
            self.skipTest("Experimental results not packaged")
        items = self.client.get("/api/lab/samples").get_json()
        for run in ("baseline", "lab"):
            counts = Counter()
            for item in items:
                result = self.client.get(
                    f"/api/lab/compare/{item['id']}?run={run}&conf=0.25&iou=0.5"
                ).get_json()
                counts.update(box["kind"] for box in result["models"]["yolov8n"])
            expected = info["report"]["models"]["yolov8n"][run]["errors"]
            self.assertEqual(dict(counts), {k: expected[k] for k in ("tp", "fp", "fn")})
