"""Camera-independent file and live-source regression tests."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import maskstride as ms
import process_video
try:
    import av
except ImportError:
    av = None


@unittest.skipUnless(av is not None, "Install av to run video tests")
class Media(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_fixed_threshold_and_playback(self):
        with ms.VideoCapture.test_pattern((96, 64), 12, 4) as source:
            frames = list(source)
        for cutoff in (None, 0, 127, 255):
            path = self.folder / f"mask-{cutoff}.mkv"
            with ms.VideoCapture.test_pattern((96, 64), 12, 4) as cap:
                info = process_video.process(cap, path, mode="mask", codec="FFV1",
                                             threshold=cutoff, fps=24)
                self.assertEqual(cap.get(ms.CAP_PROP_FPS), 12)
            self.assertEqual((info["fps"], info["frames"]), (24, 4))
            with ms.VideoCapture(path) as reader:
                self.assertEqual(reader.get(ms.CAP_PROP_FPS), 24)
                decoded = list(reader)
            self.assertEqual(len(decoded), 4)
            for raw, saved in zip(frames, decoded):
                gray = ms.cvtColor(raw, ms.COLOR_BGR2GRAY)
                mode = ms.THRESH_OTSU if cutoff is None else ms.THRESH_BINARY
                _, binary = ms.threshold(gray, cutoff or 0, 255, mode)
                expected = ms.morphologyEx(binary, ms.MORPH_OPEN)
                np.testing.assert_array_equal(saved[:, :, 0], expected)

    def test_reject_bad_options_before_outputs(self):
        path = self.folder / "bad.mkv"
        with ms.VideoCapture.test_pattern((64, 64), 12, 1) as cap:
            for opts in ({"threshold": -1}, {"threshold": 256}, {"threshold": True},
                         {"threshold": 1.2}, {"mode": "gray", "threshold": 0},
                         {"tracks": path}, {"fps": float("nan")}):
                with self.assertRaises(ValueError):
                    process_video.process(cap, path, **opts)
        self.assertFalse(path.exists())

    def test_track_motion_across_a_missing_frame(self):
        source = self.folder / "source.mkv"
        path = self.folder / "out.mkv"
        tracks = self.folder / "events.jsonl"
        with ms.VideoWriter(source, "FFV1", 12, (64, 32)) as writer:
            for x in [3, 6, None, 12]:
                frame = np.zeros((32, 64, 3), np.uint8)
                if x is not None:
                    frame[5:15, x:x+10] = 255
                writer.write(frame)
        with ms.VideoCapture(source) as cap:
            process_video.process(cap, path, codec="FFV1", threshold=127, tracks=tracks)
        log = [json.loads(row) for row in tracks.read_text().splitlines()]
        self.assertEqual([e["event"] for e in log], ["birth", "match", "match", "exit"])
        self.assertEqual([e["id"] for e in log], [1, 1, 1, 1])
        self.assertEqual(log[2]["frame"], 3)
        self.assertEqual(log[2]["box"], [12, 5, 10, 10])
        self.assertEqual(log[2]["centroid"], [16.5, 9.5])
        self.assertEqual(log[-1]["lastSeen"], 3)

    def test_tracker_rejects_invalid_frames_and_expires(self):
        tracker = ms.ComponentTracker(max_missed=0)
        image = np.eye(4, dtype=np.uint8)
        self.assertEqual(tracker.push(image)[0]["id"], 1)
        with self.assertRaises(ValueError):
            tracker.push(image[:2])
        self.assertEqual(tracker.push(image*0)[0]["frame"], 1)
        self.assertEqual(tracker.push(image)[0]["id"], 2)
        self.assertEqual(len(tracker.finish()), 1)
        self.assertEqual(tracker.finish(), [])
        with self.assertRaises(RuntimeError):
            tracker.push(image)

    def test_lossless_and_seek(self):
        rng = np.random.default_rng(320)
        frames = rng.integers(0, 256, (8, 35, 65, 3), np.uint8)
        path = self.folder / "clip.mkv"
        with ms.VideoWriter(path, ms.VideoWriter_fourcc(*"FFV1"), 12.5, (65, 35)) as writer:
            for a in frames:
                writer.write(a[:, ::-1])
        self.assertFalse(writer.isOpened())
        writer.release()
        with self.assertRaises(ValueError):
            writer.write(frames[0])
        with ms.VideoCapture(path) as cap:
            self.assertAlmostEqual(cap.get(ms.CAP_PROP_FPS), 12.5)
            self.assertEqual(cap.get(ms.CAP_PROP_FRAME_WIDTH), 65)
            self.assertEqual(cap.get(ms.CAP_PROP_FRAME_HEIGHT), 35)
            self.assertTrue(cap.grab())
            np.testing.assert_array_equal(cap.retrieve()[1], frames[0, :, ::-1])
            self.assertTrue(cap.set(ms.CAP_PROP_POS_FRAMES, 5))
            np.testing.assert_array_equal(cap.read()[1], frames[5, :, ::-1])
            self.assertTrue(cap.set(ms.CAP_PROP_POS_FRAMES, 0))
            np.testing.assert_array_equal(np.stack(list(cap)), frames[:, :, ::-1])
            self.assertEqual(cap.read(), (False, None))
            self.assertEqual(cap.get(ms.CAP_PROP_POS_FRAMES), len(frames))
        self.assertFalse(cap.isOpened())
        self.assertEqual(cap.read(), (False, None))

    def test_processing(self):
        for mode in ("gray", "mask", "outline"):
            path = self.folder / (mode + ".mkv")
            with ms.VideoCapture.test_pattern((120, 80), 20, 8) as cap:
                summary = process_video.process(cap, path, mode=mode, codec="FFV1", limit=4)
            self.assertEqual(summary["frames"], 4)
            with ms.VideoCapture(path) as reader:
                output = list(reader)
            self.assertEqual(len(output), 4)
            self.assertEqual(output[0].shape, (80, 120, 3))
            if mode == "mask":
                self.assertEqual(set(np.unique(output[0])), {0,255})
            if mode == "outline":
                self.assertGreater(summary["contours"], 0)
                self.assertTrue(np.any(np.all(output[0] == [0,80,255], axis=2)))

    def test_mp4_and_mjpeg(self):
        for codec, suffix in (("mp4v", ".mp4"), ("MJPG", ".avi")):
            path = self.folder / (codec + suffix)
            with ms.VideoCapture.test_pattern((96, 64), 12, 6) as cap:
                with ms.VideoWriter(path, codec, 12, (96, 64)) as writer:
                    for frame in cap:
                        writer.write(frame)
            with ms.VideoCapture(path) as capture:
                self.assertEqual(len(list(capture)), 6)
                self.assertEqual(capture.get(ms.CAP_PROP_FPS), 12)
            with self.assertRaises(FileExistsError):
                ms.VideoWriter(path, codec, 12, (96, 64))

    def test_capture_device_contract_without_camera(self):
        # Check all three device mappings. Replace only the device open call.
        from types import SimpleNamespace
        media = __import__(ms.VideoCapture.__module__, fromlist=["_camera"])
        fake = [SimpleNamespace(description="Mic", media_types=["audio"]),
                SimpleNamespace(description="Camera A", media_types=["video"])]
        for platform, fmt, name in (("win32", "dshow", "video=Camera A"),
                                    ("linux", "v4l2", "/dev/video0"),
                                    ("darwin", "avfoundation", "0:none")):
            with patch.object(media.sys, "platform", platform), \
                 patch.object(av, "enumerate_input_devices", return_value=fake, create=True), \
                 patch.object(ms.VideoCapture, "_connect", autospec=True) as connect:
                cap = ms.VideoCapture.camera(0, size=(320, 240), fps=30)
                connect.assert_called_once_with(cap, name, fmt,
                                                {"video_size":"320x240", "framerate":"30"})
                self.assertFalse(cap.set(ms.CAP_PROP_POS_FRAMES, 0))

    def test_outline_area_validation(self):
        with ms.VideoCapture.test_pattern((96, 64), 12, 3) as cap:
            for invalid in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(area=invalid):
                    dest = self.folder / "invalid.mkv"
                    with self.assertRaises(ValueError):
                        process_video.process(cap, dest, min_area=invalid, limit=1, codec="FFV1")
                    self.assertFalse(dest.exists())
            for cutoff in (0, 0.5):
                dest = self.folder / f"area-{cutoff}.mkv"
                result = process_video.process(cap, dest, min_area=cutoff, limit=1, codec="FFV1")
                self.assertEqual(result["frames"], 1)
                self.assertTrue(dest.is_file())

    def test_invalid(self):
        missing = ms.VideoCapture(self.folder / "missing.mp4")
        self.assertFalse(missing.isOpened())
        self.assertTrue(missing.last_error)
        self.assertEqual(missing.read(), (False, None))
        with self.assertRaises(ValueError):
            ms.VideoWriter(self.folder / "odd.mp4", "mp4v", 25, (3, 7))
        with self.assertRaises(ValueError):
            ms.VideoCapture.test_pattern(frames=0)
        with ms.VideoWriter(self.folder / "bad.mkv", "FFV1", 10, (32, 24)) as writer:
            with self.assertRaises(ValueError):
                writer.write(np.zeros((24, 32), np.uint8))


if __name__ == "__main__":
    unittest.main()
