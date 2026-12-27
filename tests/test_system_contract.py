"""Fast contract tests for the Flask dashboard (no model inference required)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TestSystemContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from src.system.app import app
        except Exception as e:  # pragma: no cover
            raise unittest.SkipTest(f"dashboard app import failed: {e}")
        cls.client = app.test_client()

    def test_health(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        self.assertTrue(j.get("ok"))
        self.assertIn("version", j)

    @unittest.skipUnless((ROOT / "data/processed/stats/summary.json").is_file(), "Generated dataset asset required")
    def test_overview_schema(self):
        r = self.client.get("/api/overview")
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        for key in ["title", "version", "totals", "datasets", "pedestrian_types",
                    "scale_distribution", "density_distribution", "models", "figures", "samples"]:
            self.assertIn(key, j, f"missing key {key}")
        self.assertEqual(len(j["datasets"]), 3)
        self.assertGreaterEqual(len(j["models"]), 3)

    def test_index_html(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn("行人检测", html)
        self.assertIn("echarts", html.lower())

    def test_flow_endpoint(self):
        r = self.client.get("/api/flow")
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        self.assertIsInstance(j, dict)
        self.assertIn("available", j)
        if j.get("available"):
            self.assertGreater(j.get("unique_pedestrians", 0), 0)
            self.assertEqual(j.get("frames"), 299)

    def test_live_status_and_stop(self):
        r = self.client.get("/api/live/status")
        self.assertEqual(r.status_code, 200)
        j = r.get_json()
        for k in ["running", "model", "source", "fps", "count", "inference_ms", "frames"]:
            self.assertIn(k, j)
        r2 = self.client.post("/api/live/stop")
        self.assertEqual(r2.status_code, 200)

    @unittest.skipUnless((ROOT / "data/samples/demo_pedestrians.mp4").is_file(), "Generated dataset asset required")
    def test_conf_changes_on_next_frame(self):
        from unittest.mock import patch
        from src.system import app as dashboard

        with patch.object(dashboard, "get_detector") as loader:
            detect = loader.return_value.detect
            detect.return_value = ([], 1.0)
            with self.client.get("/api/live/stream?source=video", buffered=False) as stream:
                self.assertEqual(stream.status_code, 200)
                frames = iter(stream.response)
                next(frames)
                status = self.client.get("/api/live/status").get_json()
                payload = {"generation": status["generation"], "conf": 0.75}
                self.assertEqual(self.client.post("/api/live/conf", json=payload).status_code, 200)
                self.assertEqual(self.client.get("/api/live/status").get_json()["conf"], 0.25)
                next(frames)
                updated = self.client.get("/api/live/status").get_json()
                stale = status["generation"] - 1
                self.assertEqual(self.client.post(f"/api/live/stop?generation={stale}").status_code, 409)
                self.assertTrue(self.client.get("/api/live/status").get_json()["running"])
                self.assertEqual(updated["frames"], 2)
                self.assertEqual(updated["conf"], 0.75)
                self.assertEqual([c.kwargs["conf"] for c in detect.call_args_list], [0.25, 0.75])
            self.assertEqual(self.client.post("/api/live/conf", json=payload).status_code, 409)

    def test_conf_rejects_invalid_and_stale_requests(self):
        from unittest.mock import patch
        from src.system import app as dashboard

        with patch.object(dashboard, "_STREAM", {"gen": 7, "conf": 0.35}), \
                patch.object(dashboard, "_LIVE_STATE", {"running": True}):
            for value in [None, True, "nan", "inf", 0, 0.96]:
                r = self.client.post("/api/live/conf", json={"generation": 7, "conf": value})
                self.assertEqual(r.status_code, 400)
            r = self.client.post("/api/live/conf", json={"generation": 6, "conf": 0.8})
            self.assertEqual(r.status_code, 409)
            self.assertEqual(dashboard._STREAM["conf"], 0.35)

    def test_detect_missing_file_is_client_error(self):
        r = self.client.post("/api/detect", data={"model": "yolov8n"}, content_type="multipart/form-data")
        self.assertIn(r.status_code, (400, 422))
        j = r.get_json() or {}
        self.assertFalse(j.get("ok", True))

    def test_not_found(self):
        r = self.client.get("/api/does-not-exist")
        self.assertEqual(r.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
