"""Reuse isolated Phase 11 inference and both scorers."""

import hashlib, json, os, shutil, subprocess, time
from pathlib import Path

home = Path.home()
U = home / "phase11/uiuc11"
D = home / "phase12/results"
work = D.parent / "uiuc_work"


def digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
        return h.hexdigest()


def run(methods):
    (work / "inputs").mkdir(parents=True, exist_ok=True)
    for n in [
        "best-checkpoint.mdl",
        "uiuc-nlp",
        "official",
        "bart-config.json",
        "tokenizer_alignment.json",
        "dev.jsonl",
    ]:
        if not (work / n).exists():
            (work / n).symlink_to(U / n)
        assert (work / n).resolve() == (U / n).resolve()
    ck = work / "best-checkpoint.mdl"
    sha = digest(ck)
    assert sha == "37ee9411f52eb1747742f47348de372baa24cb08d4e13c0c3311f75d7f0c4b3c"
    seen = {}
    for m in methods:
        stage = "industrial" if m.startswith("I") else "A4"
        src = D / (m + "_uiuc.jsonl")
        key = digest(src)
        out = D / "e2e" / m
        done = out / "done.json"
        if done.exists() and json.loads(done.read_text())["input"] == key:
            seen[key] = out
            continue
        if out.exists():
            out.rename(D.parent / (m + str(time.time_ns())))
        print("running", m, key)
        if key in seen:
            shutil.copytree(seen[key], out)
            done.write_text(
                json.dumps(dict(input=key, checkpoint=sha, identical_to=seen[key].name))
            )
            continue
        out.mkdir(parents=True)
        shutil.copyfile(src, work / "inputs" / (stage + ".jsonl"))
        with (out / "execution.log").open("w") as f:
            for mode in (
                ["infer", "uiuc"]
                if stage == "industrial"
                else ["infer", "official", "uiuc"]
            ):
                cmd = [
                    str(home / "nl4opt/nl4opt-gen/bin/python"),
                    "-u",
                    str(
                        U / ("uiuc_" + ("infer" if mode == "infer" else "eval") + ".py")
                    ),
                    stage,
                    str(out),
                ]
                if mode != "infer":
                    cmd.append(mode)
                print(cmd, file=f, flush=True)
                subprocess.run(
                    cmd,
                    check=True,
                    cwd=work,
                    env=dict(
                        os.environ, PYTHONPATH=str(U / "deps"), HF_HUB_OFFLINE="1"
                    ),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
        assert digest(ck) == sha
        done.write_text(json.dumps(dict(input=key, checkpoint=sha)))
        seen[key] = out
        print((out / "metrics.json").read_text())


if __name__ == "__main__":
    run(["N0", "N2", "N3", "N4", "I0", "I1", "I1_fixed"])
