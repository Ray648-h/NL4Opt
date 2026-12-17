"""Build local research assets from the pinned, clean official checkout."""

import csv
import json
import hashlib
import datetime
import math
import random
import re
import subprocess
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from adapt11 import DATA, REV, FAMILY, GROUPS, adapt, require, table, Path
from industrial_inventory import inventory_row
from filter_instances import classify, parse_instance
from linear11 import Linear, DOMAINS

OUT = Path(__file__).resolve().parents[3] / "experiments/phase11"
METHOD = {
    "air": "first three flights, first two exclusive pairings per flight plus up to two shared",
    "fast": "first three tasks, two exclusive options per task plus up to two shared",
    "gen-ip": "first positive threshold pair admitting four positive yield and load columns",
    "flugpl": "first three periods, no terminal conditions",
    "sorrell": "16 codewords in numeric progression, stride 1 for 10 bits or 13 for 11 bits",
    "f2gap": "first two needs, union of first three positive contributors per need, half selected net supply as achievable pilot demand",
}


def dump(name, obj):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    return path


def csvout(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scan():
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(DATA), *args], text=True
        ).strip()

    require(git("rev-parse", "HEAD") == REV and not git("status", "--porcelain"))
    files = {
        str(p.relative_to(DATA)): digest(p)
        for p in sorted(DATA.rglob("*"))
        if p.is_file()
    }
    rows = []
    old = {
        r["name"]: r
        for r in csv.DictReader(
            (Path(__file__).parent / "results/industrial_dataset_inventory.csv").open()
        )
    }
    for path in sorted(DATA.iterdir()):
        if not path.is_dir():
            continue
        pid = path.name
        ir = parse_instance(path)
        r = inventory_row(path)
        direct, reasons = classify(ir)
        raw = json.loads((path / "instance.json").read_text())
        value = raw.get("optimal_value")
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError):
            finite = False
        domains = [
            k for k in ("integer", "binary", "continuous", "unknown") if r["var_" + k]
        ]
        row = dict(
            problem_id=pid,
            problem_family=FAMILY.get(pid, re.split(r"\d", pid)[0] or pid),
            natural_language_description=ir.nl_description,
            number_of_variables=None,
            number_of_constraints=None,
            number_of_variable_families=r["n_var_families"],
            number_of_constraint_families=r["n_constraints"],
            variable_domains=domains,
            integer_variables=None,
            binary_variables=None,
            continuous_variables=None,
            objective_direction=r["objective_direction"],
            objective_type=r["objective_type"],
            constraint_types=[
                k
                for k in ("equality", "inequality", "indexed")
                if r["n_constraint_" + k]
            ],
            indexed_variables=r["has_indexed_sets"],
            summation=r["has_summation"],
            equality_constraints=r["has_equality"],
            logical_constraints=r["has_logical_relation"],
            external_data=bool(r["n_data_files"]),
            input_token_count=len(ir.nl_description.split()),
            reference_model_available=ir.has_model_md,
            reference_solution_available=None,
            finite_optimal_value=finite,
            manual_review_required=True,
            direct=direct,
            reasons=reasons,
            adapter="UNSUPPORTED",
            solve_script=r["has_solve_py"],
            missing=r["missing_components"],
            csv_count=r["n_data_csv"],
            inventory_drift=[
                k for k, v in r.items() if str(v) != old.get(pid, {}).get(k)
            ],
        )
        if pid in FAMILY and FAMILY[pid] != "sorrell":
            a = adapt(pid)
            counts = Counter(x[0] for x in a.variables.values())
            row.update(
                adapter="expanded",
                number_of_variables=len(a.variables),
                number_of_constraints=len(a.rows),
                variable_domains=sorted(counts),
                objective_direction=a.sense,
                objective_type="linear",
                constraint_types=sorted(set(x[0] for x in a.rows.values())),
                **{k.lower() + "_variables": counts[k] for k in DOMAINS},
            )
        rows.append(row)
    dump(
        "source_manifest.json",
        dict(
            url="https://github.com/optsuite/MIPLIB-NL",
            commit=REV,
            downloaded="2026-12-17",
            license="CC BY-SA 4.0",
            count=len(rows),
            sha256=files,
        ),
    )
    dump("inventory.json", rows)
    csvout("inventory.csv", rows)
    csvout("candidate_instances.csv", [r for r in rows if r["problem_id"] in FAMILY])
    summary = dict(
        total=len(rows),
        direct=sum(r["direct"] for r in rows),
        finite=sum(r["finite_optimal_value"] for r in rows),
        missing_model=sum(not r["reference_model_available"] for r in rows),
        drift=sum(bool(r["inventory_drift"]) for r in rows),
        files=len(files),
        reasons=Counter(k for r in rows for k in r["reasons"]),
    )
    dump("compatibility_report.json", summary)
    print(summary)


def splits():
    rng = random.Random(42)
    train = GROUPS["f2gap"] + GROUPS["flugpl"]
    rng.shuffle(train)
    return dict(
        seed=42,
        train=train,
        dev=["fast0507", "gen-ip016"],
        test=GROUPS["air"] + GROUPS["sorrell"],
        shots={str(k): train[:k] for k in (0, 1, 3, 5)},
    )


def original_input(pid):
    raw = json.loads((DATA / pid / "instance.json").read_text())
    return dict(
        problem_id=pid,
        document=raw["abstract_problem"],
        parameters=raw["parameters"],
        tables=[
            str(p.relative_to(DATA))
            for p in sorted((DATA / pid / "data").glob("*.csv"))
        ],
    )


def pilot_input(pid, lp):
    # Select business data before constructing labels. No formula strings or solver results.
    f = FAMILY[pid]
    choice = (
        "Fractions between zero and one are allowed."
        if lp
        else "Each option can be selected at most once, in full."
    )
    if f == "sorrell":
        params = json.loads((DATA / pid / "instance.json").read_text())["parameters"]
        n = params["n_bits"]
        ids = [format(i * (1 if n == 10 else 13), "0%db" % n) for i in range(16)]
        text = (
            "Choose as many distinct signal words as possible from "
            + ", ".join(ids)
            + ". Pairs sharing a common subsequence of length at least "
            + str(params["lcs_threshold"])
            + " cannot both be chosen. "
            + choice
        )
        if lp:
            text += (
                " For each conflicting pair the combined fraction cannot exceed one."
            )
    elif f == "flugpl":
        text = (
            "Plan three periods at minimum cost. Start with 60 standard aircraft. Each next period retains 90% of the prior standard fleet plus prior rentals and needs 57 to 75 standard aircraft. Rent at most 18 per period. Each standard plane provides 150 hours and each rental consumes 100 training hours. Add nonnegative overtime up to 20 hours per standard plane. Required hours are at least 8000, 9000 and 8000 respectively. Standard planes, rentals and overtime cost 2700, 1500 and 30 per unit per period. "
            + (
                "Fractional counts allowed."
                if lp
                else "Fleet and rental counts must be integers."
            )
        )
    else:
        if f == "gen-ip":
            text = (
                "Maximize processing yield by buying nonnegative "
                + ("fractional" if lp else "whole")
                + " node quantities. Loads must be at most the listed limits."
            )
        else:
            domain = {
                "air": "flight crew pairings",
                "fast": "rail crew packages",
                "f2gap": "staffing"
                if pid in ("f2gap40400", "f2gap801600")
                else "investment products"
                if pid == "f2gap201600"
                else "materials",
            }[f]
            text = (
                "Minimize total cost for "
                + domain
                + ". "
                + choice
                + " Each listed requirement must be met "
                + ("exactly." if f == "air" else "or exceeded.")
            )
        costs, needs = adapt(pid, True, business=True)
        ids = list(costs)
        text += (
            " Option IDs in order: "
            + ", ".join(ids)
            + ". Unit "
            + ("yields" if f == "gen-ip" else "costs")
            + ": "
            + ", ".join(str(costs[i]) for i in ids)
            + "."
        )
        for j, (b, a) in needs.items():
            text += (
                f" Requirement {j}, limit {b}, contributions in option order: "
                + ", ".join(str(a.get(i, 0)) for i in ids)
                + "."
            )
    return dict(
        problem_id=pid,
        document=text,
        variant="LP relaxation" if lp else "MILP",
        rewrite="curated pilot template",
    )


def build():
    split = splits()
    stats = {}
    for pid in FAMILY:
        f = FAMILY[pid]
        dump("inputs/original/" + pid + ".json", original_input(pid))
        if f != "sorrell":
            obj = adapt(pid)
            dump("symbolic_ir/" + pid + ".json", obj.symbolic())
            expanded = Linear.expand(obj.symbolic())
            dump("expanded_ir/" + pid + ".json", asdict(expanded))
            target = json.loads((DATA / pid / "instance.json").read_text())[
                "optimal_value"
            ]
            ref = expanded.solve(15 if pid == "gen-ip016" else 3, target)
            dump("references/original/" + pid + ".json", ref)
            print(pid, ref["status"], ref.get("gap"), flush=True)
        if f == "ej":
            continue
        for mode in ("MILP", "LP"):
            key = mode + "/" + pid
            a = adapt(pid, True)
            if mode == "LP":
                for v in a.variables.values():
                    v[0] = "CONTINUOUS"
                a.provenance["relaxation"] = True
            ref = a.solve()
            require(ref["status"] == "OPTIMAL" and ref["feasible"])
            require(Linear.parse(a.xml()) == a == Linear.expand(a.symbolic()))
            user = pilot_input(pid, mode == "LP")
            dump("inputs/" + key + ".json", user)
            dump("labels/" + key + ".json", asdict(a))
            (OUT / "labels" / (key + ".xml")).write_text(a.xml())
            dump("references/" + key + ".json", ref)
            dump(
                "reduced_instances/" + key + ".json",
                dict(
                    source_problem_id=pid,
                    source_problem_family=f,
                    reduction_method=METHOD[f],
                    selected_variables=list(a.variables),
                    selected_constraints=list(a.rows),
                    modified_parameters={j: r[1] for j, r in a.rows.items()}
                    if f == "f2gap"
                    else {},
                    removed_structures="all unselected rows and options",
                    semantic_differences="restricted pilot; " + user["variant"],
                    reference_solution="references/" + key + ".json",
                    validation_status=ref["status"],
                ),
            )
            dump(
                "review/" + key + ".json",
                dict(**user, entities=[], review_status="pending"),
            )
            stats[key] = dict(
                declarations=1 + len(a.rows),
                variables=len(a.variables),
                input_tokens=len(user["document"].split()),
                supervision_tokens=len(re.findall(r"\w+|[^\w\s]", a.xml())),
                domains=Counter(v[0] for v in a.variables.values()),
                operators=Counter(v[0] for v in a.rows.values()),
            )
    freeze = OUT / "splits/frozen.json"
    if freeze.exists():
        require(json.loads(freeze.read_text()) == split)
    dump("splits/frozen.json", split)
    dump("splits/stats.json", stats)


if __name__ == "__main__":
    scan()
    build()
