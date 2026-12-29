from run import R, I, G, X, sha, read, write, table, json
from collections import Counter


def work(id, d):
    import scipy

    if id == "R0":
        assets = []
        for pat in (
            "assets/checkpoints/task2/*.mdl",
            "assets/checkpoints/uiuc/*",
            "assets/checkpoints/uiuc/tokenizer/*",
            "experiments/phase10/cloud/best.pt",
            "experiments/phase10/cloud/ner_cloud/tokenizer/*",
            "experiments/phase10/cloud/**/*.json*",
            "third_party/nl4opt-competition/*_data/*",
            "third_party/nl4opt-competition/ner_data/*/*.txt",
            "phase10/NL4Opt/industrial/results/*",
            "experiments/phase11/splits/*",
            "experiments/phase11/source_manifest.json",
        ):
            for f in sorted(R.glob(pat)):
                if f.is_file():
                    assets.append(
                        dict(
                            path=str(f.relative_to(R)),
                            size=f.stat().st_size,
                            sha256=sha(f),
                        )
                    )
        write(d / "assets.json", assets)
        table(G / "assets.csv", assets)
        return dict(files=len(assets), scipy=scipy.__version__)
    if id == "R1":
        import validate_samples as v

        records = [
            json.loads(x)
            for x in (I / "results/samples.jsonl").read_text().splitlines()
        ]
        assert records == [v.spec_to_jsonl(x) for x in v.build_samples()]
        for record in records:
            key, content = next(iter(record.items()))
            gold = v.parse_jsonl_content(content)
            assert v._canonical_equal(
                v.parse_xml(
                    (I / "results" / f"{key}.xml").read_text(), gold["variables"]
                ),
                gold,
            )
        assert v.run() == 0
        return dict(passed=len(records))
    if id == "Replay":
        import re

        out = {}
        for version in ["zero_shot", "v2_fewshot"]:
            for p in sorted((I / "results" / version).glob("results_pred*.json")):
                a = read(p)
                tags = [
                    re.findall(r"<VAR_TYPE>|\[(?:BINARY|INTEGER|CONTINUOUS)\]", t)
                    for t in a["pred_texts"]
                ]
                out[version + "/" + a["strategy"]] = dict(
                    total=len(tags),
                    missing=tags.count([]),
                    tokens=dict(Counter(t for group in tags for t in group)),
                    metrics=a["metrics"],
                )
        assert len(out) == 6
        return out
    if id == "R4":
        from solver import solve_validate as v
        from validate_samples import REFERENCE

        result = {}
        for key, item in v.load_dev(I / "results/samples.jsonl").items():
            pf = v.JSONFormulationParser(print_errors=False).parse({key: item})
            assert pf.var_types == item["var_types"]
            canon = v.convert_to_canonical(pf)
            a = v.solve(canon, pf.objective.direction, pf.var_types, pf.entities)
            b = v.solve(canon, pf.objective.direction, {}, pf.entities)
            print(key, a, b)
            assert a[0] == b[0] == "optimal" and abs(a[1] - REFERENCE[key][0]) < 1e-6
            result[key] = dict(milp=a, continuous_without_domains=b)
        assert len(result) == 2
        import subprocess, sys, os

        root = X / "teamlong"
        command = [
            sys.executable,
            str(root / "solver/solve_validate.py"),
            "--test-file",
            str(R / "third_party/nl4opt-competition/generation_data/dev.jsonl"),
            "--pred-file",
            str(root / "solver/pred_greedy.json"),
            "--report-md",
            str(d / "dev.md"),
            "--report-csv",
            str(d / "raw.csv"),
        ]
        print(command, flush=True)
        subprocess.run(
            command,
            env=dict(
                os.environ, PYTHONPATH=os.pathsep.join(map(str, [root, X / "deps"]))
            ),
            check=True,
        )
        lines = (d / "raw.csv").read_text().splitlines()
        assert len(lines) == 100
        import csv

        with (d / "dev.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            for line in lines:
                doc, rest = line.split(",", 1)
                writer.writerow([doc, *rest.rsplit(",", 12)])
        return result
    from dataset import build

    return build(id, d)
