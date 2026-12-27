"""Refresh the demo data and Markdown tables from saved raw measurements."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "results.json").read_bytes())
cards = []
for row in data["results"]:
    cards.append({"case": row["case"], "mode": row["mode"], "pairs": row["pairs"],
                  "stats": {k: [round(v["median_us"], 3), round(v["p95_us"], 3)]
                            for k, v in row["stats"].items()}})
vision = json.loads((root / "vision-results.json").read_bytes())
for name, values in vision["cases"].items():
    cards.append({"case": name, "mode": "image", "images": len(vision["images"]),
                  "stats": {k: [round(v["median_ms"] * 1000, 3), round(v["p95_ms"] * 1000, 3)]
                            for k, v in values.items()}})
(root / "site/scores.json").write_text(json.dumps(cards) + "\n", encoding="utf8")
tables = []
for metric, name in [("median_us", "Median"), ("p95_us", "95th percentile")]:
    methods = list(data["results"][0]["stats"])
    lines = [f"## {name} in microseconds", "",
             "| Workload | Inputs | " + " | ".join(methods) + " |",
             "| --- | --- | " + " ---: |" * len(methods)]
    for row in data["results"]:
        values = [row["stats"][k][metric] for k in methods]
        cells = [f"**{v:.2f}**" if v == min(values) else f"{v:.2f}" for v in values]
        lines.append(f"| {row['case']} | {row['mode']} | " + " | ".join(cells) + " |")
    tables.extend(lines + [""])
path = root / "BENCHMARKS.md"
old = path.read_text(encoding="utf8")
path.write_text(old[:old.index("## Median in microseconds")] + "\n".join(tables) + "\n" +
                old[old.index("## Protocol"):], encoding="utf8")
