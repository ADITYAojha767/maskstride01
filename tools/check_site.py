"""Verify benchmark values and all local static assets without a network."""
from html.parser import HTMLParser
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
site = root / "site"


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href") and value.startswith("./"):
                assert (site / value).is_file(), value


Links().feed((site / "index.html").read_text(encoding="utf8"))
raw = json.loads((root / "results.json").read_bytes())
summary = json.loads((site / "scores.json").read_bytes())
assert len(raw["results"]) == len(summary) == 15
for row, card in zip(raw["results"], summary, strict=True):
    for key in ("case", "mode", "pairs"):
        assert row[key] == card[key]
    assert row["stats"].keys() == card["stats"].keys()
    for key, stat in row["stats"].items():
        values = sorted(stat["ns"])
        assert len(values) == raw["rounds"] == 30
        median = (values[14] + values[15]) / 2000
        p95 = (values[27] * .45 + values[28] * .55) / 1000
        assert abs(median - card["stats"][key][0]) <= .001
        assert abs(p95 - card["stats"][key][1]) <= .001
print("Assets and all 90 benchmark summaries verified")
