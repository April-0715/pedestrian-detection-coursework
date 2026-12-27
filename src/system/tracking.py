"""Small online IoU tracker for teaching. Tracks are local to one video pass."""

from dataclasses import dataclass

from src.evaluation.metrics import box_iou


@dataclass
class Track:
    box: list
    side: int
    last: int
    hits: int = 1


class LineCounter:
    """Greedy one-to-one IoU matching with a dead band around a vertical line.

    Count a crossing when an established track changes stable side. An ID may
    cross back. Lost IDs expire, so these totals are events, not unique people.
    """

    def __init__(self, ratio=0.5, min_iou=0.25, max_age=5):
        self.ratio = ratio
        self.min_iou = min_iou
        self.max_age = max_age
        self.tracks = {}
        self.frame = self.left = self.right = self.next_id = 0

    def update(self, detections, width):
        self.frame += 1
        self.tracks = {
            i: tr for i, tr in self.tracks.items() if self.frame - tr.last <= self.max_age + 1
        }
        pairs = []
        for i, tr in self.tracks.items():
            for j, det in enumerate(detections):
                overlap = box_iou(tr.box, det["bbox"])
                if overlap >= self.min_iou:
                    pairs.append((-overlap, i, j))
        assigned, used = {}, set()
        for _, i, j in sorted(pairs):
            if i not in used and j not in assigned:
                used.add(i)
                assigned[j] = i
        output = []
        for j, det in enumerate(detections):
            box = det["bbox"]
            delta = (box[0] + box[2]) / (2 * width) - self.ratio
            side = 1 if delta > 0.01 else -1 if delta < -0.01 else 0
            if j not in assigned:
                self.next_id += 1
                i = self.next_id
                self.tracks[i] = Track(box, side, self.frame)
            else:
                i = assigned[j]
                tr = self.tracks[i]
                tr.box, tr.last = box, self.frame
                tr.hits += 1
                if side:
                    if tr.hits >= 3 and tr.side == -side:
                        if side > 0:
                            self.right += 1
                        else:
                            self.left += 1
                    tr.side = side
            output.append(dict(det, track_id=i, label=f"#{i}"))
        return output
