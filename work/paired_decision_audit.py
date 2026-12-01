"""Count paired corrections and regressions at the existing calibration thresholds."""
import csv
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "outputs"
with (OUT / "final_audit/failure_records.csv").open(encoding="utf-8-sig") as stream:
    records = list(csv.DictReader(stream))
key_fields = ("category", "filename", "kind", "shot", "seed")
paired = {}
for row in records:
    method = row["method"]
    if method in {"official", "fusion"}:
        key = tuple(row[field] for field in key_fields)
        pair = paired.setdefault(key, {})
        assert method not in pair
        pair[method] = row
assert len(paired) == 11520
audit = {}
for key, pair in paired.items():
    official, fusion = pair["official"], pair["fusion"]
    assert official["size_group"] == fusion["size_group"]
    shot, group = key[3], official["size_group"]
    counts = audit.setdefault((shot, group), dict(n=0, both_correct=0, both_wrong=0, corrected=0, regressed=0))
    counts["n"] += 1
    state = int(official["error"]), int(fusion["error"])
    counts[{(0, 0): "both_correct", (1, 1): "both_wrong", (1, 0): "corrected", (0, 1): "regressed"}[state]] += 1
rows = [{"shot":int(shot), "group":group, **counts} for (shot, group), counts in sorted(audit.items())]
assert len(rows) == 16
for row in rows:
    assert row["n"] == sum(row[k] for k in ["both_correct","both_wrong","corrected","regressed"])
dest = OUT / "iteration_evidence"
dest.mkdir(exist_ok=True)
(dest / "paired_decisions.json").write_text(json.dumps({
    "unit":"image and seed pairs, pooled across categories within each shot count",
    "warning":"The seeds repeat the same images, and these counts do not represent independent defects.",
    "setting":"Stored normal-only calibration thresholds; no retuning",
    "rows":rows}, indent=2), encoding="utf-8")
print("Validated 11,520 paired decisions")
