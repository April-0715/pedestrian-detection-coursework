"""Tracking mechanics and temporary video lifecycle."""

import io
import unittest
from unittest.mock import patch

from src.system import app as dashboard
from src.system import clips
from src.system.tracking import LineCounter


def person(x):
    return {"bbox": [x - 12, 20, x + 12, 80], "score": 0.9}


class TestTracking(unittest.TestCase):
    def test_cross_both_ways(self):
        t = LineCounter()
        for x in [35, 41, 47, 50, 55, 61, 52, 49.9, 46, 39]:
            row = t.update([person(x)], 100)[0]
            self.assertEqual(row["track_id"], 1)
        self.assertEqual((t.left, t.right), (1, 1))

    def test_jitter_and_expiry(self):
        t = LineCounter(max_age=1)
        for x in [40, 45, 49.8, 50.9, 49.3]:
            t.update([person(x)], 100)
        t.update([], 100)
        t.update([], 100)
        row = t.update([person(55)], 100)[0]
        self.assertEqual(row["track_id"], 2)
        self.assertEqual((t.left, t.right), (0, 0))

    def test_one_to_one(self):
        t = LineCounter()
        t.update([person(30)], 100)
        ids = [p["track_id"] for p in t.update([person(35), person(31)], 100)]
        self.assertEqual(ids, [2, 1])

    @unittest.skipUnless((dashboard.ROOT / "data/samples/demo_pedestrians.mp4").is_file(), "Demo video required")
    def test_clip_is_single_use_and_deleted_on_close(self):
        client = dashboard.app.test_client()
        video = dashboard.SAMPLES_DIR / "demo_pedestrians.mp4"
        with video.open("rb") as f:
            result = client.post("/api/live/clip", data={"file": (f, "lesson.mp4")})
        self.assertEqual(result.status_code, 200)
        token = result.json["token"]
        path = clips._waiting[token]
        self.assertTrue(path.is_file())
        with patch.object(dashboard, "get_detector") as loader:
            loader.return_value.detect.return_value = ([person(100)], 5)
            url = f"/api/live/stream?source=clip&token={token}&line=0.55"
            with client.get(url, buffered=False) as stream:
                self.assertEqual(stream.status_code, 200)
                self.assertIn(b"image/jpeg", next(iter(stream.response)))
                state = client.get("/api/live/status").json
                self.assertEqual(state["crossings"], {"left": 0, "right": 0})
            self.assertFalse(path.exists())
            self.assertEqual(client.get(url).status_code, 400)
            client.post("/api/live/stop")

    def test_invalid_clip_and_line(self):
        client = dashboard.app.test_client()
        r = client.post("/api/live/clip", data={"file": (io.BytesIO(b"bad"), "x.mp4")})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(client.get("/api/live/stream?line=nan").status_code, 400)
