"""Stream a file, camera or generated test pattern through Blood, one frame at a time."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import maskstride as ms


def process(cap, output, *, mode="outline", min_area=16, limit=None, codec="mp4v", fps=None,
            threshold=None):
    """Write silent constant-frame-rate output. Memory use is bounded by frame size.

    threshold is a fixed cutoff in [0, 255] for every frame. None picks one per frame with Otsu.
    """
    if mode not in ("outline", "mask", "gray"):
        raise ValueError("Expected outline, mask or gray")
    if not math.isfinite(min_area) or min_area < 0 or (limit is not None and limit < 1):
        raise ValueError("Invalid area or frame limit")
    if threshold is not None and not 0 <= threshold <= 255:
        raise ValueError("Provide a threshold in [0, 255]")
    if not cap.isOpened():
        raise OSError(cap.last_error or "No video source")
    rate = fps if fps is not None else cap.get(ms.CAP_PROP_FPS)
    if rate <= 0:
        raise ValueError("Unknown frame rate. Provide --fps.")
    count, traced = 0, 0
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    with ExitStack() as closing:
        for frame in cap:
            if not count:
                h, w = frame.shape[:2]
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
                if mode == "outline":
                    curves, _ = ms.findContours(result, ms.RETR_EXTERNAL, ms.CHAIN_APPROX_SIMPLE)
                    selected = [curve for curve in curves if ms.contourArea(curve) >= min_area]
                    result = ms.drawContours(frame, selected, -1, (0, 80, 255))
                    traced += len(selected)
            writer.write(result)
            count += 1
            if count == limit:
                break
    if count == 0:
        raise ValueError("The source did not produce a frame")
    return {"frames": count, "contours": traced, "fps": rate, "output": str(path)}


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
    args = parser.parse_args()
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
                                 threshold=args.threshold)))


if __name__ == "__main__":
    main()
