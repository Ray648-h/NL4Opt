"""Audited, revision-specific table adapters. Never imports dataset code."""

import csv
import json
from itertools import combinations
from pathlib import Path
from linear11 import Linear

DATA = Path(__file__).resolve().parents[3] / "third_party/MIPLIB-NL/dataset"
REV = "9f14ad1782eaa547f7dad982d1edb186321ffd88"
GROUPS = {
    "air": ["air03", "air04", "air05"],
    "sorrell": ["sorrell3", "sorrell4"],
    "f2gap": ["f2gap201600", "f2gap401600", "f2gap40400", "f2gap801600"],
    "fast": ["fast0507"],
    "gen-ip": ["gen-ip016"],
    "flugpl": ["flugpl"],
    "ej": ["ej"],
}
FAMILY = {p: f for f, ids in GROUPS.items() for p in ids}


def require(condition):
    if not condition:
        raise ValueError("source schema or index mismatch")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header, *rows = csv.reader(f)
    require(
        len(set(header)) == len(header) and all(len(r) == len(header) for r in rows)
    )
    return header, rows


def vector(rows, n, start=1):
    v = {str(int(i)): float(x) for i, x in rows}
    require(
        len(v) == len(rows) == n and set(v) == set(map(str, range(start, start + n)))
    )
    return v


def adapt(pid, small=False, business=False):
    if pid not in FAMILY:
        raise NotImplementedError("UNSUPPORTED")
    path = DATA / pid
    if not business:
        require((path / "model.md").is_file() and (path / "solve.py").is_file())
    f = FAMILY[pid]
    params = json.loads((path / "instance.json").read_text())["parameters"]
    files = {}

    def read(name):
        h, r = table(path / "data" / (name + ".csv"))
        files[name] = h
        return h, r

    V, R = {}, {}
    meta = dict(revision=REV, files=files, scalars=params, family=f, reduced=small)
    sense = "MINIMIZE"
    if f == "gen-ip":
        sense = "MAXIMIZE"
        n, m = params["n"], params["m"]
        require((n, m) == (28, 24))
        c = vector(read("items")[1], n)
        b = vector(read("constraints")[1], m)
        a = {j: {} for j in b}
        for i, j, v in read("coefficients")[1]:
            require(i in c and j in b and i not in a[j])
            a[j][i] = float(v)
        require(all(row.keys() == c.keys() for row in a.values()))
        require(
            list(files.values())
            == [
                ["id", "return"],
                ["id", "threshold"],
                ["item_id", "constraint_id", "value"],
            ]
        )
        if small:
            for j, k in combinations([j for j in b if b[j] > 0], 2):
                ids = [i for i in c if min(a[j][i], a[k][i], c[i]) > 0][:4]
                if len(ids) == 4:
                    break
            require(len(ids) == 4)
            c = {i: c[i] for i in ids}
            b = {j: b[j], k: b[k]}
        if business:
            return c, {j: (v, {i: a[j][i] for i in c}) for j, v in b.items()}
        V = {i: ["INTEGER", 0, None, v] for i, v in c.items()}
        R = {j: ["<=", v, {i: a[j][i] for i in c}] for j, v in b.items()}
    elif f in ("air", "fast"):
        air = f == "air"
        if air:
            c = vector(read("pairing_costs")[1], params["m"])
            n = params["n"]
        else:
            costs = read("package_difficulty")[1]
            c = vector(
                [(i, {"easy": 1, "hard": 2}[x]) for i, x in costs], params["n_packages"]
            )
            n = params["n_tasks"]
        a = {str(j): {} for j in range(1, n + 1)}
        for i, j in read("pairing_flights" if air else "package_task")[1]:
            require(i in c and j in a and i not in a[j])
            a[j][i] = 1
        require(all(a.values()))
        if small:
            a = dict(list(a.items())[:3])
            ids = set()
            for j, row in a.items():
                single = [i for i in row if sum(i in r for r in a.values()) == 1]
                ids.update((single or list(row))[:2])
            ids.update([i for i in c if sum(i in r for r in a.values()) > 1][:2])
            c = {i: v for i, v in c.items() if i in ids}
        if business:
            return c, {j: (1, row) for j, row in a.items()}
        V = {i: ["BINARY", 0, 1, v] for i, v in c.items()}
        R = {
            j: ["=" if air else ">=", 1, {i: 1 for i in row if i in c}]
            for j, row in a.items()
        }
    elif f == "f2gap":
        costs = read("C1")[1]
        h, matrix = read("C2")
        limits = read("C3")[1]
        c = vector(costs, len(costs), 0)
        b = vector(limits, len(limits), 0)
        require([x.split("_")[-1] for x in h[1:]] == list(b))
        a = {i: dict(zip(b, map(float, r))) for i, *r in matrix}
        require(len(matrix) == len(c) and a.keys() == c.keys())
        if small:
            b = dict(list(b.items())[:2])
            ids = {i for j in b for i in [i for i in c if a[i][j] > 0][:3]}
            c = {i: v for i, v in c.items() if i in ids}
            meta["original_thresholds"] = b
            b = {j: sum(a[i][j] for i in c) / 2 for j in b}
            require(all(x > 0 for x in b.values()))
        if business:
            return c, {j: (v, {i: a[i][j] for i in c if a[i][j]}) for j, v in b.items()}
        V = {i: ["BINARY", 0, 1, v] for i, v in c.items()}
        R = {j: [">=", v, {i: a[i][j] for i in c if a[i][j]}] for j, v in b.items()}
    elif f == "flugpl":
        h, t = read("parameters")
        p = dict(zip(h, map(float, t[0])))
        periods = read("periods")[1]
        require(len(periods) == int(params["num_periods"]) == 6)
        for t, (i, b, hours, _) in enumerate(periods[:3] if small else periods, 1):
            require(int(i) == t)
            s, r, o = "s" + i, "r" + i, "o" + i
            V[s] = (
                ["CONTINUOUS", 0, None, p["standard_aircraft_cost"]]
                if t == 1
                else [
                    "INTEGER",
                    p["min_standard_aircraft_period_2_6"],
                    p["max_standard_aircraft_period_2_6"],
                    p["standard_aircraft_cost"],
                ]
            )
            V[r] = ["INTEGER", 0, p["max_rental_aircraft"], p["rental_aircraft_cost"]]
            V[o] = ["CONTINUOUS", 0, None, p["overtime_cost"]]
            prev = str(t - 1)
            R["balance" + i] = (
                ["=", float(b), {s: 1}]
                if t == 1
                else [
                    "=",
                    0,
                    {s: -1, "s" + prev: p["aircraft_retention_rate"], "r" + prev: 1},
                ]
            )
            R["hours" + i] = [
                ">=",
                float(hours),
                {s: p["standard_aircraft_hours"], r: -p["rental_aircraft_hours"], o: 1},
            ]
            R["cap" + i] = ["<=", 0, {o: 1, s: -20}]
    elif f == "sorrell" and small:
        sense = "MAXIMIZE"
        n = params["n_bits"]
        k = params["lcs_threshold"]
        V = {
            format(i * (1 if n == 10 else 13), "0%db" % n): ["BINARY", 0, 1, 1]
            for i in range(16)
        }
        # Two words conflict iff they share a subsequence of length k.
        subs = {i: set(combinations(i, k)) for i in V}
        R = {
            i + "-" + j: ["<=", 1, {i: 1, j: 1}]
            for i, j in combinations(V, 2)
            if subs[i] & subs[j]
        }
    elif f == "ej" and not small:
        V = {i: ["INTEGER", int(i == "a"), None, int(i == "a")] for i in "abc"}
        R = {
            "balance": [
                "=",
                0,
                {i: params["val_" + i] * (1 if i == "a" else -1) for i in V},
            ]
        }
    else:
        raise NotImplementedError("UNSUPPORTED")
    return Linear(pid, sense, V, R, meta).validate()
