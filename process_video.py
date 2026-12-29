"""Stream a file, camera or generated test pattern through Blood, one frame at a time."""
import argparse
from contextlib import ExitStack
import json
import math
import os
import tempfile
from pathlib import Path

import maskstride as ms


def _orientation(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _between(a, b, p):
    return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))


def _intersects(a, b, c, d):
    ab1, ab2 = _orientation(a, b, c), _orientation(a, b, d)
    cd1, cd2 = _orientation(c, d, a), _orientation(c, d, b)
    return ((ab1 * ab2 < 0 and cd1 * cd2 < 0)
            or (ab1 == 0 and _between(a, b, c)) or (ab2 == 0 and _between(a, b, d))
            or (cd1 == 0 and _between(c, d, a)) or (cd2 == 0 and _between(c, d, b)))


class DwellCounter:
    """Track observed frames only. Boundary centroids count as inside."""

    def __init__(self, polygon, fps):
        if type(fps) not in (int, float) or not 0 < fps < math.inf:
            raise ValueError("Dwell requires an explicit positive frame rate")
        if (not isinstance(polygon, (list, tuple)) or not 3 <= len(polygon) <= 256
                or any(not isinstance(p, (list, tuple)) or len(p) != 2
                       or any(type(v) is not int or abs(v) > 2147483647 for v in p)
                       for p in polygon)):
            raise ValueError("Use 3 to 256 integer coordinate pairs")
        points = [tuple(p) for p in polygon]
        if len(set(points)) != len(points):
            raise ValueError("Use distinct vertices without repeating the first")
        self.edges = list(zip(points, points[1:] + points[:1]))
        for i, (a, b) in enumerate(self.edges):
            previous = points[i-1]
            if _orientation(previous, a, b) == 0 and not _between(previous, b, a):
                raise ValueError("Polygon edges double back")
            for j in range(i+2, len(points)):
                if i == 0 and j == len(points)-1:
                    continue
                if _intersects(a, b, *self.edges[j]):
                    raise ValueError("Polygon must be simple")
        self.fps = fps
        self.active = {}
        self.observed = 0

    def contains(self, point):
        inside = False
        for a, b in self.edges:
            cross = _orientation(a, b, point)
            if cross == 0 and _between(a, b, point):
                return True
            if (a[1] > point[1]) != (b[1] > point[1]) and (cross > 0) == (b[1] > a[1]):
                inside = not inside
        return inside

    def observe(self, event):
        key = event["id"]
        prior, frames = self.active.get(key, (-1, 0))
        if event["event"] == "exit":
            self.active.pop(key, None)
        else:
            frame = event["frame"]
            if frame <= prior:
                raise ValueError("Track frames must increase")
            if self.contains(event["centroid"]):
                frames += 1
                self.observed += 1
            self.active[key] = (frame, frames)
        return {"frames": frames, "seconds": frames / self.fps}


class CrossingCounter:
    """Count changes of side relative to an oriented infinite line in image space."""

    def __init__(self, line, *, segment=False, dead_band=0):
        if (not isinstance(line, (list, tuple)) or len(line) != 4
                or any(type(v) is not int or abs(v) > 2147483647 for v in line)
                or tuple(line[:2]) == tuple(line[2:])):
            raise ValueError("Use two distinct int32 pixel coordinates")
        if (not isinstance(segment, bool) or type(dead_band) not in (int, float)
                or not 0 <= dead_band <= 2147483647):
            raise ValueError("Use a boolean segment flag and nonnegative finite pixel band")
        self.line = tuple(line)
        self.segment = segment
        self.dead_band = dead_band
        self.length = math.hypot(line[2]-line[0], line[3]-line[1])
        self.last = {}
        self.counts = {"positive": 0, "negative": 0}

    def observe(self, event):
        key = event["id"]
        if event["event"] == "exit":
            self.last.pop(key, None)
            return None
        x, y = event["centroid"]
        x0, y0, x1, y1 = self.line
        cross = (x1-x0)*(y-y0) - (y1-y0)*(x-x0)
        if abs(cross) <= self.dead_band * self.length:
            return None
        positive = cross > 0
        previous = self.last.get(key)
        self.last[key] = (positive, event["frame"], x, y)
        if previous is None or positive == previous[0]:
            return None
        if self.segment:
            # Opposite line sides guarantee a nonparallel trajectory. Test
            # whether the two endpoints of the finite gate straddle it.
            px, py = previous[2:]
            a = (x-px)*(y0-py) - (y-py)*(x0-px)
            b = (x-px)*(y1-py) - (y-py)*(x1-px)
            if (a > 0 and b > 0) or (a < 0 and b < 0):
                return None
        direction = "positive" if positive else "negative"
        self.counts[direction] += 1
        return {"direction": direction, "previous_frame": previous[1]}


def process(cap, output, *, mode="outline", min_area=16, limit=None, codec="mp4v", fps=None,
            threshold=None, tracks=None, min_iou=0.25, max_missed=1, min_pixels=1, expected_frames=None,
            verify_output=False, coverage=None, max_bad_run=0, roi=None, line=None, segment=False, dead_band=0,
            dwell_polygon=None):
    """Stream to private staging paths and publish only fully flushed outputs."""
    if dwell_polygon is not None and tracks is None:
        raise ValueError("Dwell requires a tracking output")
    dwell = DwellCounter(dwell_polygon, fps) if dwell_polygon is not None else None
    if line is not None and tracks is None:
        raise ValueError("Line crossings require a tracking output")
    if line is None and (segment or dead_band):
        raise ValueError("Segment and dead band require a line")
    crossings = CrossingCounter(line, segment=segment, dead_band=dead_band) if line is not None else None
    if roi is not None:
        if (not isinstance(roi, (tuple, list)) or len(roi) != 4
                or any(type(x) is not int or x < 0 for x in roi)
                or not roi[2] or not roi[3]):
            raise ValueError("Expected a nonnegative ROI origin and positive width and height")
        roi = tuple(roi)
    if coverage is not None:
        if (mode == "gray" or not isinstance(coverage, (tuple, list)) or len(coverage) != 2
                or not all(type(v) in (int, float) and 0 <= v <= 1 for v in coverage)
                or coverage[0] > coverage[1]):
            raise ValueError("Use ordered foreground fractions in [0, 1] for mask or outline mode")
    if type(max_bad_run) is not int or max_bad_run < 0 or (max_bad_run and coverage is None):
        raise ValueError("Use a nonnegative bad-frame allowance with coverage")
    if not isinstance(verify_output, bool):
        raise TypeError("verify_output must be a boolean")
    if expected_frames is not None:
        if type(expected_frames) is not int or expected_frames < 1:
            raise ValueError("expected_frames must be a positive integer")
        if limit is not None and limit < expected_frames:
            raise ValueError("Frame limit is smaller than the expected count")
    path = Path(output).absolute()
    sidecar = Path(tracks).absolute() if tracks is not None else None
    if os.path.lexists(path):
        raise FileExistsError(path)
    if sidecar is not None and (path.resolve() == sidecar.resolve() or os.path.lexists(sidecar)):
        raise ValueError("Choose a new, distinct tracking output")
    with ExitStack() as stage:
        def temporary(dest):
            folder = stage.enter_context(tempfile.TemporaryDirectory(prefix=".maskstride-", dir=dest.parent))
            return Path(folder) / dest.name

        video = temporary(path)
        events = temporary(sidecar) if sidecar is not None else None
        summary, shape = _encode(cap, video, mode=mode, min_area=min_area, limit=limit, codec=codec, fps=fps,
                          threshold=threshold, tracks=events, min_iou=min_iou,
                          max_missed=max_missed, min_pixels=min_pixels,
                          coverage=coverage, max_bad_run=max_bad_run, roi=roi, crossings=crossings, dwell=dwell)
        if expected_frames is not None and summary["frames"] != expected_frames:
            raise ValueError(f"Expected {expected_frames} frames, decoded {summary['frames']}")
        if verify_output:
            _verify_output(video, summary["frames"], shape, summary["fps"])
            summary["verified"] = True
        # Hard links create names exclusively. Publish the video last so its
        # appearance is the completion signal for consumers of the two files.
        if events is not None:
            os.link(events, sidecar)
        try:
            os.link(video, path)
        except BaseException:
            if events is not None:
                try:
                    if os.path.samestat(events.stat(), sidecar.lstat()):
                        sidecar.unlink()
                except FileNotFoundError:
                    pass
            raise
        summary["output"] = str(Path(output))
        return summary


def _encode(cap, output, *, mode, min_area, limit, codec, fps, threshold, tracks,
            min_iou, max_missed, min_pixels, coverage, max_bad_run, roi, crossings, dwell):
    """Write silent constant-frame-rate output. Memory use is bounded by frame size.

    threshold is a fixed cutoff in [0, 255] for every frame. None picks one per frame with Otsu.
    """
    if mode not in ("outline", "mask", "gray"):
        raise ValueError("Expected outline, mask or gray")
    if not math.isfinite(min_area) or min_area < 0 or (limit is not None and limit < 1):
        raise ValueError("Invalid area or frame limit")
    if threshold is not None and not 0 <= threshold <= 255:
        raise ValueError("Provide a threshold in [0, 255]")
    if mode == "gray" and tracks is not None:
        raise ValueError("Tracks require mask or outline mode")
    tracker = None
    if tracks is not None:
        if Path(tracks).resolve() == Path(output).resolve() or Path(tracks).exists():
            raise ValueError("Choose a new, distinct tracking output")
        tracker = ms.ComponentTracker(min_iou=min_iou, max_missed=max_missed, min_pixels=min_pixels)
    if not cap.isOpened():
        raise OSError(cap.last_error or "No video source")
    rate = fps if fps is not None else cap.get(ms.CAP_PROP_FPS)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Unknown frame rate. Provide --fps.")
    count, traced = 0, 0
    current = longest = outside = 0
    smallest, largest = 1.0, 0.0
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    with ExitStack() as closing:
        for frame in cap:
            if roi is not None:
                x, y, width, height = roi
                if x+width > frame.shape[1] or y+height > frame.shape[0]:
                    raise ValueError(f"ROI outside image at frame {count+1}")
                frame = frame[y:y+height, x:x+width].copy()
            if not count:
                h, w = frame.shape[:2]
                if tracker:
                    stream = closing.enter_context(Path(tracks).open("x", encoding="utf8"))
                writer = closing.enter_context(ms.VideoWriter(
                    path, codec, rate, (w, h), isColor=(mode == "outline")))
            gray = ms.cvtColor(frame, ms.COLOR_BGR2GRAY)
            result = gray
            if mode != "gray":
                if threshold is None:
                    _, mask = ms.threshold(gray, 0, 255, ms.THRESH_OTSU)
                else:
                    _, mask = ms.threshold(gray, threshold, 255, ms.THRESH_BINARY)
                result = ms.morphologyEx(mask, ms.MORPH_OPEN)
                if coverage is not None:
                    fraction = ms.countNonZero(result) / result.size
                    smallest, largest = min(smallest, fraction), max(largest, fraction)
                    if coverage[0] <= fraction <= coverage[1]:
                        current = 0
                    else:
                        current += 1
                        outside += 1
                        longest = max(longest, current)
                        if current > max_bad_run:
                            raise ValueError(f"Foreground coverage outside range at frame {count + 1}"
                                             f" for {current} consecutive frames")
                if tracker:
                    for event in tracker.push(result):
                        if crossings is not None:
                            crossing = crossings.observe(event)
                            if crossing:
                                event["crossing"] = crossing
                        if dwell is not None:
                            event["dwell"] = dwell.observe(event)
                        print(json.dumps(event, allow_nan=False), file=stream)
                if mode == "outline":
                    curves, _ = ms.findContours(result, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE)
                    selected = [curve for curve in curves if ms.contourArea(curve) >= min_area]
                    result = ms.drawContours(frame, selected, -1, (0, 80, 255))
                    traced += len(selected)
            writer.write(result)
            count += 1
            if count == limit:
                break
        if count and tracker:
            for event in tracker.finish():
                if dwell is not None:
                    event["dwell"] = dwell.observe(event)
                print(json.dumps(event, allow_nan=False), file=stream)
    if count == 0:
        raise ValueError("The source did not produce a frame")
    summary = {"frames": count, "contours": traced, "fps": rate, "output": str(path)}
    if coverage is not None:
        summary["coverage"] = dict(minimum=smallest, maximum=largest,
                                   outside=outside, longest_run=longest)
    if roi is not None:
        summary["roi"] = list(roi)
        summary["coordinates"] = "crop"
    if crossings is not None:
        summary["crossings"] = dict(crossings.counts)
        summary["line"] = list(crossings.line)
        if crossings.segment or crossings.dead_band:
            summary.update(segment=crossings.segment, dead_band=crossings.dead_band)
    if dwell is not None:
        summary["dwell"] = {"track_frames": dwell.observed, "track_seconds": dwell.observed / dwell.fps}
    return summary, (h, w)


def _verify_output(path, expected, shape, rate):
    """Decode the fully closed staged file before publishing either destination."""
    count = 0
    with ms.VideoCapture(path) as replay:
        if not replay.isOpened():
            raise OSError("Cannot reopen staged output")
        actual = replay.get(ms.CAP_PROP_FPS)
        if not math.isfinite(actual) or not math.isclose(actual, rate, rel_tol=0.001):
            raise ValueError(f"Encoded rate mismatch: expected {rate}, read {actual}")
        for frame in replay:
            if frame.shape[:2] != shape:
                raise ValueError(f"Encoded dimensions changed at frame {count}")
            count += 1
    if count != expected:
        raise ValueError(f"Encoded frame count mismatch: expected {expected}, read {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="Local video file")
    group.add_argument("--camera", type=int, help="Explicitly open this camera index")
    group.add_argument("--list-cameras", action="store_true")
    group.add_argument("--pattern", action="store_true", help="Generate a moving camera-free source")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Maximum number of frames, required for a camera")
    parser.add_argument("--fps", type=float, help="Override the output playback rate")
    parser.add_argument("--min-area", type=float, default=16, help="Minimum outline area in pixel units")
    parser.add_argument("--threshold", type=float,
                        help="Fixed cutoff from 0 to 255 for mask and outline (default: Otsu per frame)")
    parser.add_argument("--mode", choices=["mask", "gray", "outline"], default="outline")
    parser.add_argument("--codec", choices=["mp4v", "FFV1", "MJPG", "avc1"], default="mp4v")
    parser.add_argument("--tracks", type=Path, help="Write track events as JSON Lines")
    parser.add_argument("--min-iou", type=float, default=.25)
    parser.add_argument("--max-missed", type=int, default=1)
    parser.add_argument("--min-pixels", type=int, default=1)
    parser.add_argument("--expected-frames", type=int, help="Require this many processed frames before publishing")
    parser.add_argument("--verify-output", action="store_true",
                        help="Decode and validate the staged video before publishing")
    parser.add_argument("--coverage", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Allowed foreground fraction after opening, inclusive")
    parser.add_argument("--max-bad-run", type=int, default=0, help="Consecutive out-of-range frames allowed")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Crop each frame before processing. Track coordinates start at the crop origin.")
    parser.add_argument("--line", nargs=4, type=int, metavar=("X0","Y0","X1","Y1"),
                        help="Count track crossings of an oriented infinite line. Requires --tracks.")
    parser.add_argument("--segment", action="store_true", help="Count crossings only between the line endpoints")
    parser.add_argument("--dead-band", type=float, default=0, help="Ignore centroids this many pixels from the line")
    parser.add_argument("--dwell-polygon", type=int, nargs="+", metavar="COORD",
                        help="Alternating pixel x y vertices. Requires --fps and --tracks.")
    args = parser.parse_args()
    polygon = None
    if args.dwell_polygon is not None:
        if args.tracks is None or args.fps is None or len(args.dwell_polygon) % 2:
            parser.error("--dwell-polygon requires complete x y pairs, --tracks and --fps")
        polygon = list(zip(args.dwell_polygon[::2], args.dwell_polygon[1::2]))
        try:
            DwellCounter(polygon, args.fps)
        except ValueError as error:
            parser.error(str(error))
    if args.line is not None and args.tracks is None:
        parser.error("--line requires --tracks")
    if args.expected_frames is not None and (args.expected_frames < 1 or
            (args.limit is not None and args.limit < args.expected_frames)):
        parser.error("Expected count must be positive and within --limit")
    if args.mode == "gray" and args.tracks is not None:
        parser.error("Tracking requires mask or outline mode")
    if args.list_cameras:
        print(json.dumps(ms.listCameras()))
        return
    if args.camera is not None and not args.limit:
        parser.error("Set --limit for a bounded camera session")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.threshold is not None and not 0 <= args.threshold <= 255:
        parser.error("--threshold must be from 0 to 255")
    if args.output is None or args.output.exists():
        parser.error("Provide a new --output path")
    if args.pattern:
        source = ms.VideoCapture.test_pattern(size=(640, 360), fps=30, frames=args.limit or 120)
    else:
        source = ms.VideoCapture(args.camera if args.camera is not None else args.input)
    with source as cap:
        print(json.dumps(process(cap, args.output, mode=args.mode, min_area=args.min_area,
                                 limit=args.limit, codec=args.codec, fps=args.fps,
                                 threshold=args.threshold, tracks=args.tracks, min_iou=args.min_iou,
                                 max_missed=args.max_missed, min_pixels=args.min_pixels,
                                 expected_frames=args.expected_frames, verify_output=args.verify_output,
                                 coverage=args.coverage, max_bad_run=args.max_bad_run, roi=args.roi, line=args.line,
                                 segment=args.segment, dead_band=args.dead_band, dwell_polygon=polygon)))


if __name__ == "__main__":
    main()
