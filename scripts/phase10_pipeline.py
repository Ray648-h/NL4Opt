"""Run from LLM4OR with nl4opt-gen. Gold scoring is a separate invocation."""
import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path.cwd()))
from e2e.bio import bio_tags_to_spans
from e2e.task2_inputs import build_task2_records
from vigor_opt.io import read_jsonl, write_jsonl


def records(row):
    spans, _ = bio_tags_to_spans(row["document"], row["tokens"], row["bio_tags"])
    return build_task2_records(dict(problem_id=row["problem_id"], document=row["document"], entities=spans))


def generate(args):
    from vigor_opt.phase9.checkpoint_loader import load_official_checkpoint
    from vigor_opt.phase9.inference import run_greedy_declaration
    import parsers
    import torch
    import hashlib
    ck = Path("assets/checkpoints/task2/phase9d_deadline_best.mdl")
    digest = hashlib.sha256()
    with ck.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    if digest.hexdigest() != "9b64d74cff68b677ed3eaa15e11082a613d538158945a6736905aab1aed03c03":
        raise ValueError("checkpoint hash mismatch")
    state = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)
    assert state["git_commit"] == "a5514ecd2df085cf2d6830fe0be2d6c15f591e6c"
    bundle = load_official_checkpoint(ck, ROOT, device="cuda:0", trust_checkpoint_pickle=True)
    assert state["tokenizer_vocab_size"] == len(bundle.tokenizer)
    assert list(state["special_tokens"]) == bundle.diagnostics["special_tokens"]
    rows = list(read_jsonl(args.input))
    assert len(rows) == len({r["problem_id"] for r in rows}) == 99
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"config.json").write_text(json.dumps(bundle.diagnostics))
    with (args.output/"predictions.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            started = time.perf_counter()
            prompts, report = records(row)
            predictions = []
            for prompt in prompts:
                pred, diag = run_greedy_declaration(prompt, bundle)
                assert diag["runtime"]["actual_num_beams"] == 1
                pred.update(prompt=prompt["prompt"], diagnostics=diag)
                predictions.append(pred)
            report.update(predictions=predictions, seconds=time.perf_counter()-started)
            try:
                mapping = prompts[0]["order_mapping"] if prompts else {}
                if not mapping:
                    raise ValueError("no predicted variables")
                form = parsers.ModelOutputXMLParser(print_errors=False).parse(
                    "".join(p["raw_xml"] for p in predictions), mapping)
                report["parsed"] = str(form)
                canonical = parsers.convert_to_canonical(form)
                report["canonical"] = [canonical.objective.tolist(), canonical.constraints.tolist()]
            except Exception as exc:
                report["parse_error"] = str(exc)
            print(json.dumps(report), file=f, flush=True)
            if i == 0:
                assert predictions and "canonical" in report, report.get("parse_error")
                if args.smoke:
                    break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    generate(p.parse_args())
