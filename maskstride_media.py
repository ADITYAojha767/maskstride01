"""Local, video-only capture and encoding using PyAV's FFmpeg bindings.

The adapter transports frames. All image operations live in the Blood package.
No device is opened when importing this module or listing cameras.
"""
from fractions import Fraction
from pathlib import Path
import math
import operator
import sys

import numpy as np

CAP_PROP_POS_MSEC, CAP_PROP_POS_FRAMES, CAP_PROP_POS_AVI_RATIO = 0, 1, 2
CAP_PROP_FRAME_WIDTH, CAP_PROP_FRAME_HEIGHT, CAP_PROP_FPS = 3, 4, 5
CAP_PROP_FOURCC, CAP_PROP_FRAME_COUNT = 6, 7


def _av():
    try:
        import av
        return av
    except ImportError as exc:
        raise ImportError("Install the video bindings with python -m pip install av") from exc


def _size(pair):
    w, h = map(operator.index, pair)
    if w < 1 or h < 1 or w * h > 2147483647:
        raise ValueError("Expected a positive (width, height) pair")
    return w, h


def _rate(fps):
    rate = float(fps)
    if not math.isfinite(rate) or rate <= 0 or rate > 10000:
        raise ValueError("Expected a positive finite frame rate up to 10,000")
    result = Fraction(rate).limit_denominator(65535)
    if result <= 0:
        raise ValueError("Frame rate too small")
    return result


def _backend():
    if sys.platform == "win32":
        return "dshow"
    if sys.platform == "darwin":
        return "avfoundation"
    if sys.platform.startswith("linux"):
        return "v4l2"
    raise OSError("No camera backend for this platform")


def listCameras():
    """List (index, description) for discoverable video inputs, without starting capture."""
    api = _av()
    backend = _backend()
    if backend == "v4l2":
        return sorted((int(p.name[5:]), str(p)) for p in Path("/dev").glob("video[0-9]*")
                      if p.name[5:].isdigit())
    if not hasattr(api, "enumerate_input_devices"):
        raise OSError("This PyAV build cannot enumerate devices. Use a named camera on Windows.")
    devices = [dev for dev in api.enumerate_input_devices(backend) if "video" in dev.media_types]
    return [(i, dev.description) for i, dev in enumerate(devices)]


def _camera(index, size, fps):
    backend = _backend()
    opts = {}
    if size is not None:
        w, h = _size(size)
        opts["video_size"] = f"{w}x{h}"
    if fps is not None:
        opts["framerate"] = str(_rate(fps))
    if isinstance(index, str):
        if backend != "dshow" or not index or ":audio=" in index.lower():
            raise ValueError("Named cameras require a DirectShow video device")
        return backend, "video=" + index, opts
    index = operator.index(index)
    if index < 0:
        raise ValueError("Camera index must be nonnegative")
    if backend == "dshow":
        devices = dict(listCameras())
        if index not in devices:
            raise OSError(f"Video camera {index} is not available")
        return backend, "video=" + devices[index], opts
    if backend == "avfoundation":
        return backend, f"{index}:none", opts
    return backend, f"/dev/video{index}", opts


class VideoCapture:
    """Open a local file or a camera index. Frames are contiguous uint8 BGR arrays."""

    def __init__(self, source=None, *, size=None, fps=None):
        self._container = self._stream = self._frames = self._frame = None
        self._path = None
        self._position = 0
        self._time = 0.0
        self.last_error = None
        if source is not None:
            self.open(source, size=size, fps=fps)

    def _connect(self, source, fmt=None, opts=None):
        av = _av()
        self._container = av.open(source, mode="r", format=fmt, options=opts)
        if not self._container.streams.video:
            raise OSError("Input has no video stream")
        self._stream = self._container.streams.video[0]
        self._frames = iter(self._container.decode(self._stream))
        self._time = 0.0
        self._position = 0
        self.last_error = None

    def open(self, source, *, size=None, fps=None):
        self.release()
        self._path = None
        av = _av()
        try:
            if isinstance(source, (int, np.integer)):
                fmt, name, opts = _camera(source, size, fps)
                self._connect(name, fmt, opts)
            else:
                if size is not None or fps is not None:
                    raise ValueError("Use size and fps only for camera devices")
                self._path = Path(source).resolve(strict=True)
                if not self._path.is_file():
                    raise OSError("Expected a local video file")
                self._connect(self._path, opts={"protocol_whitelist": "file"})
            return True
        except (OSError, av.FFmpegError) as exc:
            self.last_error = str(exc)
            self.release()
            return False

    @classmethod
    def camera(cls, device=0, *, size=None, fps=None):
        """Open a camera by index or DirectShow friendly name, raising on failure."""
        cap = cls()
        backend, name, opts = _camera(device, size, fps)
        try:
            cap._connect(name, backend, opts)
        except Exception:
            cap.release()
            raise
        return cap

    @classmethod
    def test_pattern(cls, size=(320, 240), fps=25, frames=30):
        """Finite virtual source through FFmpeg lavfi. No physical device is used."""
        width, height = _size(size)
        rate = _rate(fps)
        limit = operator.index(frames)
        if limit < 1:
            raise ValueError("frames must be positive")
        cap = cls()
        try:
            cap._connect(f"testsrc=size={width}x{height}:rate={rate}", "lavfi")
            from itertools import islice
            cap._frames = islice(cap._frames, limit)
        except Exception:
            cap.release()
            raise
        return cap

    def isOpened(self):
        return self._container is not None and self._stream is not None

    def get(self, prop):
        if not self.isOpened():
            return 0.0
        stream = self._stream
        if prop == CAP_PROP_FRAME_WIDTH:
            return float(stream.codec_context.width)
        if prop == CAP_PROP_FRAME_HEIGHT:
            return float(stream.codec_context.height)
        if prop == CAP_PROP_FPS:
            return float(stream.average_rate or stream.guessed_rate or 0)
        if prop == CAP_PROP_POS_FRAMES:
            return float(self._position)
        if prop == CAP_PROP_POS_MSEC:
            return self._time * 1000
        if prop == CAP_PROP_FRAME_COUNT:
            if stream.frames:
                return float(stream.frames)
            if stream.duration is not None and stream.time_base:
                return float(round(stream.duration * stream.time_base * self.get(CAP_PROP_FPS)))
            if self._container.duration:
                return float(round(self._container.duration * self.get(CAP_PROP_FPS) / 1e6))
        return 0.0

    def set(self, prop, value):
        """Exact file-frame positioning by replay. Device controls are never changed."""
        if not self.isOpened() or self._path is None or prop != CAP_PROP_POS_FRAMES:
            return False
        if not math.isfinite(value) or value < 0 or value != int(value):
            return False
        if value < self._position and not self.open(self._path):
            return False
        while self._position < value:
            if not self.grab():
                return False
        self._frame = None
        return True

    def grab(self):
        self._frame = None
        if not self.isOpened():
            return False
        av = _av()
        try:
            self._frame = next(self._frames)
        except StopIteration:
            return False
        except (OSError, av.FFmpegError) as exc:
            self.last_error = str(exc)
            return False
        if self._frame.time is not None:
            self._time = float(self._frame.time)
        elif self.get(CAP_PROP_FPS):
            self._time = self._position / self.get(CAP_PROP_FPS)
        self._position += 1
        return True

    def retrieve(self):
        if self._frame is None:
            return False, None
        return True, np.ascontiguousarray(self._frame.to_ndarray(format="bgr24"))

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def __iter__(self):
        while True:
            ok, frame = self.read()
            if not ok:
                if self.last_error:
                    raise OSError(self.last_error)
                return
            yield frame

    def release(self):
        handle, self._container = self._container, None
        self._frames = self._stream = self._frame = None
        if handle is not None:
            handle.close()

    def __enter__(self):
        if not self.isOpened():
            raise OSError(self.last_error or "No video source")
        return self

    def __exit__(self, *args):
        self.release()


def VideoWriter_fourcc(*letters):
    if len(letters) != 4 or any(len(c) != 1 or ord(c) > 127 for c in letters):
        raise ValueError("Expected four ASCII characters")
    return int.from_bytes("".join(letters).encode("ascii"), "little")


class VideoWriter:
    """Fixed-rate, video-only output. Use a context manager to flush delayed packets."""
    fourcc = staticmethod(VideoWriter_fourcc)

    def __init__(self, filename, fourcc, fps, frameSize, isColor=True, *, overwrite=False):
        av = _av()
        path = Path(filename).absolute()
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        self.width, self.height = _size(frameSize)
        self.color = bool(isColor)
        rate = _rate(fps)
        if isinstance(fourcc, (int, np.integer)):
            fourcc = int(fourcc).to_bytes(4, "little").decode("ascii")
        codecs = {"FFV1": ("ffv1", "bgr0" if self.color else "gray"),
                  "MJPG": ("mjpeg", "yuvj420p"), "MP4V": ("mpeg4", "yuv420p"),
                  "AVC1": ("libx264", "yuv420p"), "H264": ("libx264", "yuv420p")}
        if fourcc.upper() not in codecs:
            raise ValueError("Use FFV1, MJPG, mp4v, avc1 or H264")
        codec, fmt = codecs[fourcc.upper()]
        if "420" in fmt and (self.width % 2 or self.height % 2):
            raise ValueError("This codec requires even dimensions. Use FFV1 for odd dimensions.")
        self._container = av.open(path, mode="w")
        try:
            self._stream = self._container.add_stream(codec, rate=rate)
            self._stream.codec_context.width = self.width
            self._stream.codec_context.height = self.height
            self._stream.codec_context.pix_fmt = fmt
            self._written = 0
        except Exception:
            self._container.close()
            self._container = None
            raise

    def isOpened(self):
        return self._container is not None

    def write(self, image):
        if not self.isOpened():
            raise ValueError("Writer is closed")
        a = np.asarray(image)
        target = (self.height, self.width, 3) if self.color else (self.height, self.width)
        if a.shape != target or a.dtype != np.uint8:
            raise ValueError(f"Expected uint8 frame with shape {target}")
        frame = _av().VideoFrame.from_ndarray(np.ascontiguousarray(a), format="bgr24" if self.color else "gray")
        frame.pts = self._written
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        self._written += 1

    def release(self):
        handle, self._container = self._container, None
        if handle is not None:
            try:
                if self._written:
                    for packet in self._stream.encode(None):
                        handle.mux(packet)
            finally:
                handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
