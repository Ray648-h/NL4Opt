"""Post-freeze diagnostics against generation annotations."""
import json
import sys
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

root, reference = map(Path, sys.argv[1:])
ner = root / "ner_cloud"
gold = dict(next(iter(json.loads(line).items())) for line in reference.open())
e0 = json.loads((root/"e0/score.json").read_text())["cases"]
e1 = json.loads((ner/"e1/score.json").read_text())["cases"]
rows = {r["problem_id"]: r for r in map(json.loads, (ner/"dev.jsonl").open())}
pred = {r["problem_id"]: r for r in map(json.loads, (ner/"e1/predictions.jsonl").open())}
assert len(gold) == 99 and gold.keys() == rows.keys() == pred.keys() == e0.keys() == e1.keys()
counts = Counter()
cases = {}
for pid, g in gold.items():
    def spans(items):
        return Counter((s["label"], s["start"], s["end"]) for s in items)
    a, b = spans(g["spans"]), spans(rows[pid]["entities"])
    errors = Counter("miss_"+x[0] for x in (a-b).elements())
    errors.update("extra_"+x[0] for x in (b-a).elements())
    counts.update(errors)
    r = pred[pid]
    delta = sum(e1[pid][k]-e0[pid][k] for k in ("fp","fn"))
    counts["worse" if delta>0 else "better" if delta<0 else "same"] += 1
    counts["parse_errors"] += int("parse_error" in r)
    counts["no_variables"] += int(not r["predicted_variable_count"])
    counts["seconds"] += r["seconds"]
    counts["variable_count_diff"] += int(r["predicted_variable_count"] != len(g["vars"]))
    for p in r["predictions"]:
        counts[p["trigger_label"]] += 1
        try:
            ET.fromstring(p["raw_xml"])
            counts["strict_xml"] += 1
        except ET.ParseError:
            pass
    cases[pid] = dict(errors=errors, extra_score_errors=delta, gold=e0[pid], predicted=e1[pid])
print(counts)
(root/"comparison.json").write_text(json.dumps(dict(counts=counts,cases=cases),indent=2))
