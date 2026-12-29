import csv, datetime, fcntl, hashlib, json, os, platform, shlex, subprocess, sys, time
from pathlib import Path

R = Path(__file__).resolve().parents[2]
P = R / "phase10/NL4Opt"
I = P / "industrial"
X = R / "experiments/phase11"
G = R / "research_guide"
W = X / "runs"
os.chdir(R)
sys.path[:0] = list(map(str, [I, X / "deps", X / "teamlong"]))


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    t = p.with_suffix("." + str(os.getpid()) + ".tmp")
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    t.replace(p)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def table(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def now():
    return datetime.datetime.now().astimezone().isoformat()


def latest(id):
    return max((W / id).glob("*/status.json"), default=None)


def state(id):
    path = latest(id)
    if not path:
        return "PENDING"
    s = read(path)
    if id == "NER":
        if s.get("exit_code") != 0:
            return s.get("status", "FAILED")
        try:
            data = list(
                map(
                    json.loads,
                    (path.parent / "predictions.jsonl").read_text().splitlines(),
                )
            )
            return (
                "SUCCEEDED"
                if len(data) == 24
                and {r["problem_id"]: len(r["entities"]) for r in data}
                == read(path.parent / "metrics.json")
                else "INCOMPLETE"
            )
        except (ValueError, KeyError, OSError):
            return "INCOMPLETE"
    if s["status"] == "RUNNING" and s["host"] == platform.node():
        try:
            os.kill(s["pid"], 0)
        except ProcessLookupError:
            return "INTERRUPTED"
    if s["status"] == "SUCCEEDED":
        if s.get("exit_code") != 0 or not s.get("files"):
            return "INCOMPLETE"
        for name, h in s["files"].items():
            f = path.parent / name
            if not f.is_file() or sha(f) != h:
                return "INCOMPLETE"
    return s["status"]


def refresh():
    rows = read(G / "experiment_registry.json")
    if not any(x["id"] == "Replay" for x in rows):
        rows.append(
            dict(
                id="Replay",
                status="PENDING",
                command="python3 scripts/research/run.py Replay",
                output="experiments/phase11/runs/Replay",
            )
        )
    if not any(x["id"] == "NER" for x in rows):
        rows.append(
            dict(
                id="NER",
                status="PENDING",
                command="bash scripts/research/run_ner.sh",
                output="experiments/phase11/runs/NER",
            )
        )
    report = [
        now(),
        str(R),
        subprocess.getoutput("git -C phase10/NL4Opt rev-parse HEAD"),
    ]
    for row in rows:
        id = row["id"]
        p = latest(id)
        if p:
            row["status"] = state(id)
            s = read(p)
            report.append(
                f"{id} {state(id)} {p.parent.relative_to(R)} PID={s.get('pid', '-')} "
                + s.get("error", "")
            )
            for name in ("stdout.log", "stderr.log"):
                f = p.parent / name
                if f.exists():
                    print(f, f.read_text(errors="replace")[-240:])
    report.append("Next: python3 scripts/research/summarize_results.py")
    msg = "\n".join(report)
    write(G / "experiment_registry.json", rows)
    table(G / "experiment_registry.csv", rows)
    write(G / "progress.json", dict(updated=now(), experiments=rows))
    for name in (
        "CURRENT_STATUS.md",
        "NEXT_ACTIONS.md",
        "GEMINI_HANDOFF.md",
        "12_AI_HANDOFF.md",
        "../START_HERE.md",
    ):
        f = G / name
        body = f.read_text().split("<!-- live -->")[0]
        f.write_text(
            body
            + "<!-- live -->\n\n最新本机状态（优先于初始记录）\n~~~\n"
            + (
                msg
                if "START_HERE" not in name
                else now() + " 详见 research_guide/CURRENT_STATUS.md"
            )
            + "\n~~~\n"
        )
    print(msg)


jobs = ["R0", "R1", "Replay", "R4", "D0", "D1", "D2", "D3"]


def launch(id, dry):
    if id not in jobs + [x["id"] for x in read(G / "experiment_registry.json")]:
        raise SystemExit("unknown id")
    if state(id) == "SUCCEEDED" and "--new" not in sys.argv:
        print(id, "SKIPPED verified")
        return 0
    reasons = []
    inputs = [I / "results/samples.jsonl"]
    if id == "R4":
        inputs.extend(
            [
                X / "teamlong/solver/solve_validate.py",
                X / "teamlong/solver/pred_greedy.json",
                R / "third_party/nl4opt-competition/generation_data/dev.jsonl",
            ]
        )
    if id.startswith("D"):
        inputs.extend(
            [
                X / "inventory.json",
                X / "splits/frozen.json",
                I / "results/industrial_sample_candidates.csv",
                R / "third_party/MIPLIB-NL/dataset",
            ]
        )
    if id not in jobs:
        reasons.append(
            "未接入生成驱动，需匹配权重与 tokenizer、实体条件和独立评价验证。详见 02。"
        )
    if id in ("R2", "R3", "G0", "G1", "G3", "G5", "A5", "A6"):
        inputs.extend(
            R / "assets/checkpoints/teamlong" / name
            for name in ("span.mdl", "attack.mdl", "tokenizer", "provenance.json")
        )
    if id in ("A3", "A4","UIUCsmoke","UIUCzero"):
        reasons=["使用独立 GPU 队列 bash scripts/research/uiuc_stage.sh，回传用 bash scripts/research/uiuc_sync.sh"]
        inputs.extend(
            R / "assets/checkpoints/uiuc" / name
            for name in ("best-checkpoint.mdl", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "provenance.json", "strict_load.json")
        )
    reasons.extend(str(p) + " missing" for p in inputs if not p.exists())
    if dry:
        print(id, "BLOCKED" if reasons else "READY", *reasons)
        return int(bool(reasons))
    d = W / id / str(time.time_ns())
    d.mkdir(parents=True)
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "worker",
        id,
        str(d),
    ]
    s = dict(
        id=id, pid=os.getpid(), host=platform.node(), started=now(), status="RUNNING"
    )
    write(d / "status.json", s)
    write(
        d / "config.json",
        dict(id=id, seed=42, command=command, inputs=list(map(str, inputs))),
    )
    write(
        d / "manifest.json",
        {
            str(f): sha(f)
            for f in inputs
            + list(Path(__file__).parent.glob("*.py"))
            + list(I.glob("*.py"))
            if f.is_file()
        },
    )
    (d / "command.sh").write_text(
        "cd " + shlex.quote(str(R)) + "\npython3 scripts/research/run.py " + id + "\n"
    )
    (d / "environment.txt").write_text(
        sys.version
        + "\n"
        + platform.platform()
        + "\n"
        + subprocess.getoutput("git -C phase10/NL4Opt rev-parse HEAD")
        + "\n"
        + subprocess.getoutput(
            shlex.quote(sys.executable) + " -m pip list --format=freeze 2>/dev/null"
        )
    )
    print(id, d, flush=True)
    with (d / "stdout.log").open("w") as o, (d / "stderr.log").open("w") as e:
        if reasons:
            print(*reasons, file=e)
            code = 2
        else:
            code = subprocess.call(command, stdout=o, stderr=e)
    m = d / "metrics.json"
    ok = code == 0 and m.is_file() and bool(read(m))
    s.update(
        finished=now(),
        exit_code=code,
        status="BLOCKED" if reasons else "SUCCEEDED" if ok else "FAILED",
        files={
            str(f.relative_to(d)): sha(f)
            for f in d.rglob("*")
            if f.is_file() and f.name != "status.json"
        },
    )
    if not ok:
        s["error"] = (d / "stderr.log").read_text()[-300:]
    write(d / "status.json", s)
    refresh()
    return 0 if ok else code or 1


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "worker":
        from work import work

        dest = Path(sys.argv[3])
        if (dest / "metrics.json").exists() or not __debug__:
            raise SystemExit("sealed or assertions disabled")
        metrics = work(sys.argv[2], dest)
        write(dest / "metrics.json", metrics)
        print(metrics)
    elif arg == "status":
        refresh()
    else:
        W.mkdir(parents=True, exist_ok=True)
        with (W / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rc = 0
            for task in jobs if arg == "queue" else [arg]:
                if (W / "STOP").exists():
                    raise SystemExit("STOP requested")
                rc = max(rc, launch(task, "--dry-run" in sys.argv))
            sys.exit(rc)
