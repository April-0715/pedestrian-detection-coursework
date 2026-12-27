"""Single-use, short-lived local clips. Never accept a client filesystem path."""

import atexit
from pathlib import Path
from secrets import token_urlsafe
from tempfile import NamedTemporaryFile
from threading import Lock, Timer

import cv2

_lock = Lock()
_waiting = {}
MAX_BYTES = 128 * 1024 * 1024


def _drop(token):
    with _lock:
        path = _waiting.pop(token, None)
    if path:
        path.unlink(missing_ok=True)


@atexit.register
def _cleanup():
    for token in list(_waiting):
        _drop(token)


def store_clip(file):
    suffix = Path(file.filename).suffix.lower()
    head = file.stream.read(12)
    file.stream.seek(0)
    valid = (
        (suffix in (".mp4", ".mov") and head[4:8] == b"ftyp")
        or (suffix == ".avi" and head[:4] == b"RIFF" and head[8:] == b"AVI ")
        or (suffix == ".webm" and head[:4] == bytes.fromhex("1a45dfa3"))
    )
    if not valid:
        raise ValueError("请选择 MP4、MOV、AVI 或 WebM 视频")
    with NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        file.save(path)
        if path.stat().st_size > MAX_BYTES:
            raise ValueError("视频不能超过 128 MB")
        cap = cv2.VideoCapture(str(path))
        try:
            if (
                not cap.isOpened()
                or cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > 4096 * 2160
            ):
                raise ValueError("视频无法打开或超过 4K 分辨率")
            if not cap.read()[0]:
                raise ValueError("无法解码视频，请更换编码格式")
        finally:
            cap.release()
        token = token_urlsafe(20)
        with _lock:
            if len(_waiting) >= 3:
                raise ValueError("待播放视频较多，请稍后重试")
            _waiting[token] = path
        timer = Timer(120, _drop, args=(token,))
        timer.daemon = True
        timer.start()
        return token
    except Exception:
        path.unlink(missing_ok=True)
        raise


class Clip:
    """VideoCapture adapter removing the temporary file when closed."""

    def __init__(self, token):
        with _lock:
            self.path = _waiting.pop(token, None)
        if self.path is None:
            raise ValueError("视频已过期，请重新选择")
        try:
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                self.cap.release()
                raise ValueError("无法打开视频")
        except Exception:
            self.path.unlink(missing_ok=True)
            raise

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()
        self.path.unlink(missing_ok=True)
