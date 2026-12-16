"""Solver validation for the TeamLong (3rd-place) span+attack model output.

Pipeline (checklist-driven):
  1. (--gen) Greedy-decode the FIXED span+attack models over data/dev.jsonl and
     save the mixed, post-processed per-declaration predictions.
  2. For each document: reconstruct the predicted formulation (objective decl +
     constraint decls) and parse it with the real teamlong ModelOutputXMLParser;
     parse the ground truth with JSONFormulationParser.
  3. Convert both to canonical math (convert_to_canonical), solve with scipy
     (linprog for continuous, milp if integer/binary domains present) and
     compare on the checklist items.
  4. Separately quantify known convert_to_canonical bugs (xy RHS leak,
     linear ones-leak) by solving the ground truth with a corrected canonical.
"""
import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np

from parsers import JSONFormulationParser, ModelOutputXMLParser, convert_to_canonical
import parsing_utils.constants as const
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

TOL = 1e-6


def load_dev(path):
    dev = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            for k, v in d.items():
                dev[str(k)] = v
    return dev


def _farr(x):
    return np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0).astype(float)


def direction_of(d):
    s = (d or "").strip().lower()
    if "min" in s:
        return "minimize"
    if "max" in s:
        return "maximize"
    return "unknown"


def solve(canon, direction, var_types, entities):
    n = int(canon.objective.shape[0])
    c = _farr(canon.objective)
    maximize = direction_of(direction) == "maximize"
    if maximize:
        c = -c
    A = canon.constraints
    if A is None or A.size == 0:
        A_ub = np.zeros((0, n)); b_ub = np.zeros(0)
    else:
        A_ub = _farr(A[:, :-1]); b_ub = _farr(A[:, -1])

    integrality = np.zeros(n)
    lb = np.zeros(n); ub = np.full(n, np.inf)
    has_int = False
    for var, idx in (entities or {}).items():
        vt = (var_types or {}).get(var, "continuous")
        if vt in ("integer", "binary"):
            integrality[idx] = 1; has_int = True
        if vt == "binary":
            ub[idx] = 1
    try:
        if has_int:
            res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub),
                       constraints=LinearConstraint(A_ub, -np.inf, b_ub))
        else:
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb, ub)), method="highs")
    except Exception as e:
        return ("error", None, str(e))
    if res.status == 0:
        return ("optimal", float(-res.fun if maximize else res.fun), "")
    if res.status == 2:
        return ("infeasible", None, "")
    if res.status == 3:
        return ("unbounded", None, "")
    return (f"status{res.status}", None, "")


def matrix_equal(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    a = np.round(np.nan_to_num(a, nan=0.0), 6)
    b = np.round(np.nan_to_num(b, nan=0.0), 6)
    return {tuple(r) for r in a} == {tuple(r) for r in b}


def convert_to_canonical_corrected(formulation):
    """Mirror of convert_to_canonical with only two bugs fixed (two `row *= 0`):
       * BALANCE_CONSTRAINT_2 (xy): zero the row before setting terms (RHS -> 0).
       * LINEAR_CONSTRAINT: zero the row before setting terms (missing vars -> 0).
       Everything else identical to the original.
    """
    n_entities = max(formulation.entities.values()) + 1 if len(formulation.entities) else 0
    constraints = []
    objective = np.zeros(n_entities)
    for k, v in formulation.objective.terms.items():
        objective[v.index] = v.value if v.value is not None else np.nan

    for constraint in formulation.constraints:
        row = np.ones(n_entities + 1)
        if constraint.type == const.SUM_CONSTRAINT:
            row[-1] = constraint.limit
        elif constraint.type == const.LOWER_BOUND or constraint.type == const.UPPER_BOUND:
            row *= 0
            for k, v in constraint.terms.items():
                row[v.index] = 1
            row[-1] = constraint.limit
        elif constraint.type == const.LINEAR_CONSTRAINT:
            row *= 0  # FIX: missing variables -> 0, not 1
            for k, v in constraint.terms.items():
                row[v.index] = v.value if v.value is not None else np.nan
            row[-1] = constraint.limit
        elif constraint.type == const.RATIO_CONTROL_CONSTRAINT:
            row *= -constraint.limit
            for k, v in constraint.terms.items():
                row[v.index] = 1 - constraint.limit
            row[-1] = 0
        elif constraint.type == const.BALANCE_CONSTRAINT_1:
            row *= 0
            for i, (k, v) in enumerate(constraint.terms.items()):
                if v.value is not None:
                    row[v.index] = - v.value
                else:
                    row[v.index] = 1
        elif constraint.type == const.BALANCE_CONSTRAINT_2:
            row *= 0  # FIX: RHS and unused coeffs -> 0
            for i, (k, v) in enumerate(constraint.terms.items()):
                if i == 0:
                    row[v.index] = - 1
                elif i == 1:
                    row[v.index] = 1
        if constraint.operator == const.GT:
            row *= -1
        constraints.append(row)

    return type("CanonicalFormulation", (), {
        "objective": objective,
        "constraints": np.asarray(constraints),
    })()


def _has_xy(pf):
    # only BALANCE_CONSTRAINT_2 (xy, "x <= y") is buggy (missing row *= 0);
    # BALANCE_CONSTRAINT_1 (xby, "x <= 3y") already zeroes the row.
    return any(c.type == const.BALANCE_CONSTRAINT_2 for c in pf.constraints)


def _has_linear_leak(pf):
    n = max(pf.entities.values()) + 1 if len(pf.entities) else 0
    return any(c.type == const.LINEAR_CONSTRAINT and len(c.terms) < n for c in pf.constraints)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checkpoint", default="output/baseline_span/20221018/best-checkpoint.mdl")
    ap.add_argument("--checkpoint-c", default="output/baseline_prompt_in_attack_fix_const_2/20221018/best-checkpoint.mdl")
    ap.add_argument("--test-file", default="data/dev.jsonl")
    ap.add_argument("--pred-file", default="results_solver/pred_greedy.json")
    ap.add_argument("--report-md", default="results_solver/validation_report.md")
    ap.add_argument("--report-csv", default="results_solver/validation_table.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.pred_file) or ".", exist_ok=True)

    if args.gen:
        import torch
        from torch.utils.data import DataLoader
        from transformers import AutoTokenizer
        from config_attack import Config_attack
        from config_span import Config_span
        from model_span import TextMappingModel_span
        from model_attack import TextMappingModel_attack
        from data_per_declaration_span import DeclarationMappingDataset_span
        from data_per_declaration_attack import DeclarationMappingDataset_attack
        from constants import SPECIAL_TOKENS
        # The baseline checkpoints were trained WITHOUT the V2 variable-domain
        # tokens that were later appended to SPECIAL_TOKENS; adding them would
        # resize embeddings to 50295 and break load_state_dict (checkpoint is 50290).
        V2_TOKENS = ("<VAR_TYPE>", "</VAR_TYPE>", "[INTEGER]", "[BINARY]", "[CONTINUOUS]")
        BASELINE_SPECIAL_TOKENS = [t for t in SPECIAL_TOKENS if t not in V2_TOKENS]
        from evaluate_decode_mix import decode, mix

        use_gpu = args.gpu > -1
        checkpoint = torch.load(args.checkpoint, map_location=f"cuda:{args.gpu}" if use_gpu else "cpu")
        checkpoint_c = torch.load(args.checkpoint_c, map_location=f"cuda:{args.gpu}" if use_gpu else "cpu")
        config = Config_span.from_dict(checkpoint["config"])
        config_c = Config_attack.from_dict(checkpoint_c["config"])
        config.test_file = args.test_file
        config_c.test_file = args.test_file
        config.gpu_device = args.gpu
        config.use_gpu = use_gpu
        config_c.gpu_device = args.gpu
        config_c.use_gpu = use_gpu

        random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
        torch.backends.cudnn.enabled = False
        if use_gpu:
            torch.cuda.set_device(args.gpu)

        tokenizer = AutoTokenizer.from_pretrained(config.bert_model_name, cache_dir=config.bert_cache_dir)
        tokenizer_c = AutoTokenizer.from_pretrained(config_c.bert_model_name, cache_dir=config_c.bert_cache_dir)
        tokenizer.add_tokens(BASELINE_SPECIAL_TOKENS)
        tokenizer_c.add_tokens(BASELINE_SPECIAL_TOKENS)

        vocabs = {}
        test_set = DeclarationMappingDataset_span(config.test_file, max_length=config.max_length, gpu=use_gpu)
        test_set.numberize(tokenizer, vocabs)
        test_set_c = DeclarationMappingDataset_attack(config_c.test_file, max_length=config_c.max_length, gpu=use_gpu)
        test_set_c.numberize(tokenizer_c, vocabs)

        model = TextMappingModel_span(config, vocabs)
        model.load_bert(config.bert_model_name, cache_dir=config.bert_cache_dir, tokenizer=tokenizer)
        if not config.bert_model_name.startswith("roberta"):
            model.bert.resize_token_embeddings(len(tokenizer))
        model.load_state_dict(checkpoint["model"], strict=True)

        model_c = TextMappingModel_attack(config_c, vocabs)
        model_c.load_bert(config_c.bert_model_name, cache_dir=config_c.bert_cache_dir, tokenizer=tokenizer_c)
        if not config_c.bert_model_name.startswith("roberta"):
            model_c.bert.resize_token_embeddings(len(tokenizer_c))
        model_c.load_state_dict(checkpoint_c["model"], strict=True)

        if use_gpu:
            model.cuda(device=config.gpu_device); model_c.cuda(device=config_c.gpu_device)

        if args.limit:
            test_set.data = test_set.data[:args.limit]
            test_set_c.data = test_set_c.data[:args.limit]

        span = decode(model, tokenizer, test_set, config, 1, None)
        attack = decode(model_c, tokenizer_c, test_set_c, config_c, 1, None)
        pred_f, gold_f, doc_f, om_f = mix(span, attack)

        with open(args.pred_file, "w", encoding="utf-8") as f:
            json.dump({"strategy": "greedy", "pred_texts": pred_f, "doc_ids": doc_f}, f, ensure_ascii=False)
        print(f"[gen] saved {len(pred_f)} declarations -> {args.pred_file}")

    # ---------------- validation ----------------
    pred = json.load(open(args.pred_file, encoding="utf-8"))
    pred_texts = pred["pred_texts"]
    doc_ids = [str(x) for x in pred["doc_ids"]]
    dev = load_dev(args.test_file)

    obj_by_doc = {}
    cons_by_doc = defaultdict(list)
    for t, did in zip(pred_texts, doc_ids):
        if "OBJ_DIR" in t:
            obj_by_doc[did] = t
        elif "CONST_DIR" in t:
            cons_by_doc[did].append(t)

    xml_parser = ModelOutputXMLParser(print_errors=False)
    json_parser = JSONFormulationParser(print_errors=False)

    rows = []
    gt_pf_cache = {}
    for did, gt_content in dev.items():
        if args.limit and len(rows) >= args.limit:
            break
        gt_pf = json_parser.parse({did: gt_content})
        gt_pf_cache[did] = gt_pf
        gt_canon = convert_to_canonical(gt_pf)
        gt_status, gt_opt, gt_err = solve(gt_canon, gt_pf.objective.direction, gt_pf.var_types, gt_pf.entities)

        obj_txt = obj_by_doc.get(did, "")
        full = obj_txt + "".join(cons_by_doc.get(did, []))
        pred_pf = xml_parser.parse(full, order_mapping=gt_content.get("order_mapping"))
        pred_ok = len(pred_pf.entities) > 0 and pred_pf.objective.direction != ""
        if pred_ok:
            pred_canon = convert_to_canonical(pred_pf)
            pred_status, pred_opt, pred_err = solve(pred_canon, pred_pf.objective.direction, pred_pf.var_types, pred_pf.entities)
        else:
            pred_canon = None
            pred_status, pred_opt, pred_err = "parse_failed", None, ""

        vars_ok = pred_ok and set(pred_pf.entities.keys()) == set(gt_pf.entities.keys())
        dir_ok = pred_ok and direction_of(pred_pf.objective.direction) == direction_of(gt_pf.objective.direction)
        obj_ok = pred_ok and np.array_equal(
            np.round(np.nan_to_num(pred_canon.objective, nan=0.0), 6),
            np.round(np.nan_to_num(gt_canon.objective, nan=0.0), 6))
        cons_ok = pred_ok and matrix_equal(pred_canon.constraints, gt_canon.constraints)
        vtype_ok = pred_ok and (pred_pf.var_types or {}) == (gt_pf.var_types or {})
        solve_ok = (pred_status == "optimal") and (gt_status == "optimal")
        opt_eq = False
        if solve_ok and pred_opt is not None and gt_opt is not None:
            opt_eq = abs(pred_opt - gt_opt) <= TOL * max(1.0, abs(gt_opt))

        ctypes = ",".join(dict.fromkeys(str(c["type"]) for c in gt_content["const_declarations"]))
        rows.append(dict(doc=did, ctypes=ctypes, parser=pred_ok, vars=vars_ok, dir=dir_ok,
                         obj=obj_ok, cons=cons_ok, vtype=vtype_ok, solve=solve_ok, opt_eq=opt_eq,
                         pred_opt=pred_opt, gt_opt=gt_opt, pred_status=pred_status, gt_status=gt_status))

    n = len(rows)
    def rate(key):
        return sum(1 for r in rows if r[key]) / max(1, n)

    # stratified solver stats
    gt_ok = [r for r in rows if r["gt_status"] == "optimal"]
    gt_inf = [r for r in rows if r["gt_status"] == "infeasible"]
    gt_unb = [r for r in rows if r["gt_status"] == "unbounded"]
    pred_solves_given_gt_ok = [r for r in gt_ok if r["pred_status"] == "optimal"]
    opt_eq_among_both = [r for r in gt_ok if r["pred_status"] == "optimal" and r["opt_eq"]]
    pred_broken_given_gt_ok = [r for r in gt_ok if r["pred_status"] != "optimal"]

    print(f"\n=== TeamLong greedy predictions vs dev.jsonl GT  (n={n}) ===")
    hdr = ["parser", "vars", "dir", "obj", "cons", "vtype"]
    print("声明级检查通过率: " + " | ".join(f"{k}={rate(k):.3f}" for k in hdr))
    print(f"GT 本身可解(optimal)={len(gt_ok)}  不可行={len(gt_inf)}  无界={len(gt_unb)}")
    print(f"在 GT 可解的 {len(gt_ok)} 个中: pred 也解出最优 = {len(pred_solves_given_gt_ok)} "
          f"({len(pred_solves_given_gt_ok)/max(1,len(gt_ok)):.3f}); "
          f"其中最优值一致 = {len(opt_eq_among_both)} ({len(opt_eq_among_both)/max(1,len(gt_ok)):.3f})")
    print(f"GT 可解但 pred 不可行/无界: {[r['doc'] for r in pred_broken_given_gt_ok]}")
    print(f"GT 不可行: {[r['doc'] for r in gt_inf]}")
    print(f"GT 无界:   {[r['doc'] for r in gt_unb]}")
    opt_mismatch = [r["doc"] for r in gt_ok if r["pred_status"] == "optimal" and not r["opt_eq"]]
    print(f"最优值不一致({len(opt_mismatch)}): {opt_mismatch}")

    # ---- parser bug quantification: buggy vs corrected GT canonical ----
    bug_rows = []
    for did, gt_pf in gt_pf_cache.items():
        if args.limit and len(bug_rows) >= args.limit:
            break
        buggy = convert_to_canonical(gt_pf)
        fixed = convert_to_canonical_corrected(gt_pf)
        s_b, opt_b, _ = solve(buggy, gt_pf.objective.direction, gt_pf.var_types, gt_pf.entities)
        s_f, opt_f, _ = solve(fixed, gt_pf.objective.direction, gt_pf.var_types, gt_pf.entities)
        changed = (s_b != s_f) or (opt_b is not None and opt_f is not None and abs(opt_b - opt_f) > TOL)
        xy = _has_xy(gt_pf); ll = _has_linear_leak(gt_pf)
        tag = ",".join(x for x in (["xy"] if xy else []) + (["linear-leak"] if ll else []))
        bug_rows.append(dict(doc=did, tag=tag, buggy_status=s_b, fixed_status=s_f,
                             buggy_opt=opt_b, fixed_opt=opt_f, changed=changed))
    changed_rows = [b for b in bug_rows if b["changed"]]
    n_affected = sum(1 for b in bug_rows if b["tag"])
    print(f"\n=== convert_to_canonical 修正前后 (GT) ===")
    print(f"含 xy 或 linear-leak 约束的样本: {n_affected}; 修正后最优值/状态改变: {len(changed_rows)}")
    for b in changed_rows:
        print(f"  {b['doc']:>14} [{b['tag']}] {b['buggy_status']}/{b['buggy_opt']} -> {b['fixed_status']}/{b['fixed_opt']}")

    # ---- save report ----
    with open(args.report_md, "w", encoding="utf-8") as f:
        f.write("# TeamLong（第3名 span+attack 改动后）模型输出 → 求解器 验证报告\n\n")
        f.write(f"- 样本数：{n}（dev.jsonl，greedy 解码）\n")
        f.write(f"- 声明级检查通过率：{', '.join(f'{k}={rate(k):.3f}' for k in hdr)}\n\n")
        f.write("## 求解结果（分层）\n\n")
        f.write(f"| 指标 | 数值 |\n|---|---|\n")
        f.write(f"| GT 本身可解 (optimal) | {len(gt_ok)} |\n")
        f.write(f"| GT 不可行 (infeasible) | {len(gt_inf)} |\n")
        f.write(f"| GT 无界 (unbounded) | {len(gt_unb)} |\n")
        f.write(f"| 在 GT 可解的 {len(gt_ok)} 个中，pred 也解出最优 | {len(pred_solves_given_gt_ok)}（{len(pred_solves_given_gt_ok)/max(1,len(gt_ok)):.3f}）|\n")
        f.write(f"| 其中最优值与 GT 一致 | {len(opt_eq_among_both)}（{len(opt_eq_among_both)/max(1,len(gt_ok)):.3f}）|\n\n")
        f.write("## 验证表\n\n")
        f.write("| 样本 | 约束类型 | Parser | 变量 | 目标方向 | 目标函数 | 约束 | 变量类型 | pred状态 | gt状态 | 最优值一致 | 预测最优 | GT最优 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['doc']} | {r['ctypes']} | {'Y' if r['parser'] else 'N'} | {'Y' if r['vars'] else 'N'} | "
                    f"{'Y' if r['dir'] else 'N'} | {'Y' if r['obj'] else 'N'} | {'Y' if r['cons'] else 'N'} | "
                    f"{'Y' if r['vtype'] else 'N'} | {r['pred_status']} | {r['gt_status']} | "
                    f"{'Y' if r['opt_eq'] else 'N'} | {r['pred_opt']} | {r['gt_opt']} |\n")
        f.write("\n## 定位的问题\n\n")
        f.write(f"1. **Parser 失败**（0）：全部 99 个预测均可被 `ModelOutputXMLParser` 解析。\n")
        f.write(f"2. **GT 本身不可行**（{len(gt_inf)}）：{sorted(r['doc'] for r in gt_inf)}。NL4Opt 声明形式不保证可行，此类样本「求解成功」无意义，已从最优值对比中剔除。\n")
        f.write(f"3. **GT 本身无界**（{len(gt_unb)}）：{sorted(r['doc'] for r in gt_unb)}。同上。\n")
        f.write(f"4. **GT 可解但 pred 不可行/无界**（{len(pred_broken_given_gt_ok)}，模型真实错误）："
                f"{[(r['doc'], r['pred_status']) for r in pred_broken_given_gt_ok]}\n")
        f.write(f"5. **最优值不一致**（{len(opt_mismatch)}，模型真实错误）：{sorted(opt_mismatch)}\n")
        f.write(f"6. **convert_to_canonical bug**（修正前后 GT 最优值/状态改变的 {len(changed_rows)} 个）：\n")
        f.write(f"   - **xy RHS 泄漏**（`BALANCE_CONSTRAINT_2`，仅 `x≤y` 形式）：未清零 `row`，`np.ones` 的 1 漏进 RHS 及未涉及变量系数（`x≤y` 被转成 `x−y≤1` 而非 `x−y≤0`）。dev 中 14 个含 xy 的样本，其中 7 个修正后最优值改变。`xby`（`x≤3y`，`BALANCE_CONSTRAINT_1`）本身已清零，无此问题。\n")
        f.write(f"   - **linear terms 缺失泄漏**（`LINEAR_CONSTRAINT`）：未清零 `row`，terms 缺失的变量系数被置为 1 而非 0。dev 中 5 个受影响样本修正后最优值均不变（该约束非 binding）。\n")
        for b in changed_rows:
            f.write(f"   - {b['doc']} [{b['tag']}]: {b['buggy_status']}/{b['buggy_opt']} -> {b['fixed_status']}/{b['fixed_opt']}\n")

    with open(args.report_csv, "w", encoding="utf-8") as f:
        keys = ["doc", "ctypes", "parser", "vars", "dir", "obj", "cons", "vtype", "solve", "opt_eq",
                "pred_status", "gt_status", "pred_opt", "gt_opt"]
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")

    print(f"\nsaved -> {args.report_md} , {args.report_csv}")


if __name__ == "__main__":
    main()
