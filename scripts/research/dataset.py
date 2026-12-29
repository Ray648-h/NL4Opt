from run import R, I, X, read, write, table, sha, json, csv, latest, state
from phase11 import FAMILY, DATA, REV, adapt, pilot_input, splits, METHOD, Linear
from industrial_adapter import problem_ir_to_jsonl
from collections import Counter
from dataclasses import asdict
import jsonschema, math
from tokenizers import Tokenizer


def build(id, d):
    tok = Tokenizer.from_file(
        str(R / "experiments/phase10/cloud/ner_cloud/tokenizer/tokenizer.json")
    )

    def length(text):
        return len(tok.encode(text).ids)

    frozen = read(X / "splits/frozen.json")
    assert frozen == splits()
    ids = sum([frozen[k] for k in ("train", "dev", "test")], [])
    if id == "D0":
        raw = {r["problem_id"]: r for r in read(X / "inventory.json")}
        rows = []
        for entry in csv.DictReader(
            (I / "results/industrial_sample_candidates.csv").open()
        ):
            if entry["shortlisted"] != "1":
                continue
            p = entry["name"]
            r = raw[p]
            base = DATA / p
            known = p in ids
            domains = dict(
                zip(
                    "30n20b8 air03 chromaticindex128-5 drayage-100-23 ej ex9 f2gap201600 fast0507 flugpl gen-ip016 graphdraw-gemcutter gsvm2rl5 mik-250-20-75-1 pg supportcase33".split(),
                    "船舶人力 航空排班 雷达频率 集装箱调度 电网同步 晶圆布局 基金投资 铁路排班 机队规划 硬件采购 图布局 鲁棒分类 计算资源 发电投资 机械臂调度".split(),
                )
            )
            rows.append(
                dict(
                    instance_id=p,
                    source_path=str(base.relative_to(R)),
                    domain=domains.get(p, "unknown"),
                    objective_sense=r["objective_direction"],
                    n_variables=r["number_of_variables"],
                    n_constraints=r["number_of_constraints"],
                    n_integer=r["integer_variables"],
                    n_binary=r["binary_variables"],
                    n_continuous=r["continuous_variables"],
                    has_index=r["indexed_variables"],
                    has_summation=r["summation"],
                    has_equality=r["equality_constraints"],
                    has_logical_relation=r["logical_constraints"],
                    parameter_files=[
                        f.name for f in sorted((base / "data").glob("*.csv"))
                    ],
                    xlmr_description_tokens=length(r["natural_language_description"]),
                    parser="IndustrialLinear" if p in FAMILY else "unsupported",
                    manual_reduction=not known,
                    difficulty="medium" if known else "high",
                    recommendation=METHOD.get(
                        FAMILY.get(p),
                        "review indexed families, bounds and equality before restricting indices",
                    ),
                    leakage="historical training"
                    if p in frozen["dev"]
                    else "group by source family",
                    status="MISSING_SOURCE"
                    if not r["reference_model_available"]
                    else "NEEDS_REDUCTION"
                    if known
                    else "NEEDS_REVIEW"
                    if p == "ej"
                    else "NEEDS_ADAPTATION",
                    **r,
                )
            )
        assert len(rows) == len(set(r["instance_id"] for r in rows)) == 15
        for folder in [I / "results", d]:
            write(folder / "phase11_candidates_audit.json", rows)
            table(folder / "phase11_candidates_audit.csv", rows)
        return dict(Counter(r["status"] for r in rows))
    if id == "D3":
        assert state("D2") == "SUCCEEDED"
        assert len(set(ids)) == len(ids) == 12
        families = [{FAMILY[p] for p in frozen[k]} for k in ["train", "dev", "test"]]
        assert sum(map(len, families)) == len(set.union(*families))
        stats = read(latest("D2").parent / "stats.json")
        groups = {**frozen["shots"], **{k: frozen[k] for k in ("train", "dev", "test")}}
        out = []
        for k, group in groups.items():
            if k.isdigit():
                assert group == frozen["train"][: int(k)]
            out.append(
                dict(
                    group=k,
                    problems=len(group),
                    **{
                        field: sum(stats[p][field] for p in group)
                        for field in next(iter(stats.values()))
                    },
                )
            )
        table(d / "split_stats.csv", out)
        write(d / "frozen.json", frozen)
        return dict(
            families=sum(map(len, families)),
            sizes=list(map(len, [frozen[k] for k in ["train", "dev", "test"]])),
        )
    source = read(X / "source_manifest.json")
    assert source["commit"] == REV
    stats = {}
    for p in ids:
        x = adapt(p, True)
        user = pilot_input(p, False)
        assert user == read(X / "inputs/MILP" / f"{p}.json") and asdict(x) == read(
            X / "labels/MILP" / f"{p}.json"
        )
        sol = x.solve()
        assert (
            sol["status"] == "OPTIMAL"
            and sol["feasible"]
            and math.isclose(
                sol["value"],
                read(X / "references/MILP" / f"{p}.json")["value"],
                abs_tol=1e-6,
            )
        )
        if id == "D1":
            stats[p] = sol["value"]
            continue
        dest = d / p
        dest.mkdir()
        hashes = {k: v for k, v in source["sha256"].items() if k.startswith(p + "/")}
        assert hashes and all(sha(DATA / k) == v for k, v in hashes.items())
        write(
            dest / "source_manifest.json",
            dict(
                source=p,
                revision=REV,
                url=source["url"],
                sha256=hashes,
                license=source["license"],
                model=p + "/model.md",
                family=FAMILY[p],
            ),
        )
        notes = read(X / "reduced_instances/MILP" / f"{p}.json")
        (dest / "reduction_notes.md").write_text(
            "# "
            + p
            + "\n"
            + notes["reduction_method"]
            + "\n"
            + notes["removed_structures"]
            + "\n"
            + json.dumps(notes)
        )
        write(dest / "problem_input.json", user)
        jsonschema.validate(asdict(x), read(R / "configs/research/ir.schema.json"))
        write(dest / "gold_ir.json", asdict(x))
        record = problem_ir_to_jsonl(x, user)
        xml = record[p]["target"]
        assert Linear.parse(xml) == x == Linear.expand(x.symbolic())
        (dest / "gold_declarations.xml").write_text(xml)
        (dest / "training_record.jsonl").write_text(json.dumps(record) + "\n")
        write(dest / "reference_solution.json", sol)
        counts = Counter(v[0] for v in x.variables.values())
        stats[p] = dict(
            variables=len(x.variables),
            constraints=len(x.rows),
            declarations=len(x.rows) + 1,
            input_xlmr=length(user["document"]),
            output_xlmr=length(xml),
            **{k: counts[k] for k in ("INTEGER", "BINARY", "CONTINUOUS")},
        )
        evidence = dict(
            order=list(x.variables),
            requirements=list(x.rows),
            sentences=user["document"].split(". "),
            business_tables=x.provenance["files"],
        )
        write(
            dest / "validation_report.json",
            dict(
                schema=True,
                roundtrip=True,
                source_hash=True,
                feasible=True,
                tokenizer="XLM-R diagnostic only",
                exceeds512=stats[p]["input_xlmr"] > 512,
                teamlong="unverified",
                evidence=evidence,
                stats=stats[p],
            ),
        )
    write(d / "stats.json", stats)
    return dict(problems=len(stats), optimal=len(stats))
