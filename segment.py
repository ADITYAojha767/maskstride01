"""Create an automatic foreground mask and export its object measurements."""
import argparse
import json
from pathlib import Path
import maskstride as ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="New PNG mask path")
    parser.add_argument("--invert", action="store_true", help="Pick dark objects instead of light ones")
    parser.add_argument("--min-area", type=int, default=1, help="Minimum area in the JSON report")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new .png output path")
    if args.min_area < 1:
        parser.error("--min-area must be positive")
    image = ms.imread(args.image)
    if image is None:
        parser.error("Could not read the input image")
    gray = ms.cvtColor(image, ms.COLOR_BGR2GRAY)
    mode = ms.THRESH_BINARY_INV if args.invert else ms.THRESH_BINARY
    cutoff, mask = ms.threshold(gray, 0, 255, mode | ms.THRESH_OTSU)
    clean = ms.morphologyEx(mask, ms.MORPH_OPEN)
    n, _, stats, centers = ms.connectedComponentsWithStats(clean)
    if not ms.imwrite(args.output, clean):
        parser.error("Could not write the mask")
    print(json.dumps({"threshold": cutoff, "mask": str(args.output),
                      "regions": [{"label": i, "box": stats[i, :4].tolist(),
                                   "area": int(stats[i, 4]), "center": centers[i].tolist()}
                                  for i in range(1, n) if stats[i, 4] >= args.min_area]}, indent=2))


if __name__ == "__main__":
    main()
