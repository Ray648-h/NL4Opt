"""Score frozen generation files independently of the inference process."""
import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import parsers
import scoring
from e2e.alignment import read_generation_jsonl


def evaluate(path, gold):
    grouped = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        grouped[row["problem_id"]].extend(row.get("predictions", [row]))
    assert set(grouped) <= set(dict(gold))
    stats = Counter()
    cases = {}
    forms = []
    for pid, content in gold:
        rows = sorted(grouped[pid], key=lambda r: (r["trigger_label"] != "OBJ_DIR", r["trigger_start"]))
        xml = "".join(r["raw_xml"] for r in rows)
        pred = parsers.convert_to_canonical(parsers.ModelOutputXMLParser(print_errors=False).parse(xml, content["order_mapping"]))
        ref = parsers.convert_to_canonical(parsers.JSONFormulationParser(print_errors=False).parse({pid:content}))
        pair = pred.objective, pred.constraints, ref.objective, ref.constraints
        forms.append(pair)
        fp, fn, d = scoring.per_example_scores(*pair)
        obj = int(np.array_equal(pred.objective, ref.objective))
        hits = sum(any(np.array_equal(c, x) for x in pred.constraints) for c in ref.constraints)
        stats.update(objectives=obj, constraints=hits, total_constraints=d-1, exact=int(fp+fn==0),
                     no_output=int(not xml.strip()), prompts=len(rows), missing_by_count=fn)
        cases[pid] = dict(fp=int(fp), fn=int(fn), objective=obj, matched=hits, prompts=len(rows))
    return dict(stats, accuracy=float(scoring.overall_score(*zip(*forms))), problems=len(forms),
                objective_accuracy=stats["objectives"]/len(forms), exact_rate=stats["exact"]/len(forms),
                constraint_recall=stats["constraints"]/stats["total_constraints"], cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("predictions", type=Path)
    p.add_argument("gold")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    gold = read_generation_jsonl(args.gold)
    assert len(gold) == len(dict(gold)) == 99
    result = evaluate(args.predictions, gold)
    args.output.write_text(json.dumps(result, indent=2))
    result.pop("cases")
    print(result)
