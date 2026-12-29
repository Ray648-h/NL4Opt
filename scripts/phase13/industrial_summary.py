from pathlib import Path
import csv, json, hashlib, re

R = Path(__file__).resolve().parents[2]
D = R / "experiments/phase13"


def read(p):
    return json.loads(p.read_text())


def rows(p):
    x = [json.loads(z) for z in p.read_text().splitlines()]
    assert len(x) == 24
    return {a["problem_id"]: a for a in x}


s = read(R / "experiments/phase11/splits/frozen.json")
split = {
    mode + "_" + p: k
    for k in ("train", "dev", "test")
    for p in s[k]
    for mode in ["LP", "MILP"]
}
assert len(split) == 24
base = rows(R / "experiments/phase12/I0_uiuc.jsonl")
out = []
cases = []
names = ["I0", "I1", "I2", "I3", "I4"]
for m in names:
    src = D / "inputs" / (m + ".jsonl")
    if not src.exists():
        continue
    inp = rows(src)
    assert inp.keys() == split.keys()
    run = D / "end_to_end" / m
    ui = run / "uiuc_cases.json"
    parsed = read(ui) if ui.exists() else None
    if parsed:
        assert parsed.keys() == inp.keys()
        if (run / "predictions.jsonl").exists():
            generated = rows(run / "predictions.jsonl")
            assert all(
                generated[p]["document"] == x["document"]
                and generated[p]["spans"] == x["spans"]
                for p, x in inp.items()
            )
    for p, x in inp.items():
        assert x["document"] == base[p]["document"]
        for a in x["spans"]:
            assert x["document"][a["start"] : a["end"]] == a["text"]
            if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", a["text"]) and a["label"] not in (
                "PARAM",
                "LIMIT",
            ):
                cases.append(
                    dict(
                        method=m,
                        pid=p,
                        split=split[p],
                        label=a["label"],
                        text=a["text"],
                        start=a["start"],
                        end=a["end"],
                    )
                )
    for k in ["train", "dev", "test", "all"]:
        ids = [p for p in inp if k == "all" or split[p] == k]
        labels = [{t["label"] for t in inp[p]["spans"]} for p in ids]
        subsets = [r for r in cases if r["method"] == m and r["pid"] in ids]
        out.append(
            dict(
                method=m,
                split=k,
                n=len(ids),
                **{
                    l: sum(l in a for a in labels)
                    for l in ["VAR", "OBJ_DIR", "OBJ_NAME", "CONST_DIR"]
                },
                empty=labels.count(set()),
                numeric=len(subsets),
                numeric_docs=len({r["pid"] for r in subsets}),
                xml=sum(parsed[p]["syntax"] for p in ids) if parsed else None,
                parser_returned=len(ids) if parsed else None,
                nonempty_objective=sum(parsed[p]["parsed"] for p in ids)
                if parsed
                else None,
                any_constraint=sum(bool(parsed[p]["parsed_constraints"]) for p in ids)
                if parsed
                else None,
                sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            )
        )
for f, x in [("industrial.csv", out), ("numeric_cases.csv", cases)]:
    with (D / "industrial" / f).open("w", newline="") as fp:
        if x:
            w = csv.DictWriter(fp, fieldnames=list(x[0]))
            w.writeheader()
            w.writerows(x)
report = """# Phase 13 工业零样本评估

冻结的 12 个问题按来源分成训练 5、开发 2、测试 5。每个问题含 MILP 和 LP 两种表达，冻结测试 10 条输入代表 5 个独立问题。测试不选参。I0 为 XLM-R，I1 为 DeBERTa，I2 为集成，I3 为短语检索，I4 为结构重排。仅列实际存在的预测，缺少下游结果标为待测。

|方法|分区|输入|VAR|OBJ_DIR|OBJ_NAME|CONST_DIR|无实体|疑似数字噪声条数|严格 XML|解析器返回|非空目标|有约束|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for x in out:
    if x["split"] not in ("test", "all"):
        continue
    report += (
        "|"
        + "|".join(
            str(v) if v is not None else "待测"
            for k, v in x.items()
            if k not in ("numeric_docs", "sha256")
        )
        + "|\n"
    )
report += """
测试为主对照，全量仅作诊断。实体列按至少有一个该类预测的输入计，非参数或上限类中的纯数字串单列为疑似噪声跨度，不能据此判断错标。原生解析器即使只返回空对象也计入返回数，另列返回非空目标、至少一个约束的输入数。明细在 experiments/phase13/industrial/industrial.csv 和 numeric_cases.csv。标注待核，不报告工业 F1。

## 工业审核

独立模板 experiments/phase13/industrial/review_template.csv 覆盖 10 条训练和 4 条开发输入。人工处理前另存工作副本。草稿 161+77 个跨度均与原文半开区间一致，属于六种标签，无标签间重叠。另有 8 条待裁定说明与已有跨度交叉，不应合并进训练数据。每题另设一行审查遗漏，包括没有显式名称的变量。审核时填保留、修订、删除或补标，填写标签、新起止偏移和复核人。复核通过前保留 LLM_ASSISTED_UNVERIFIED。

- f2gap40400 两版的 PARAM 均包含负号 −21，核对符号与系数角色。
- Option ID 和约束行号不能自动视为数值参数，变量指代需结合上下文裁定。
- 核查 total cost 是一个目标短语还是仅 cost，核对 at most 等完整方向短语。
- 分别记录整数、二元、连续的域信息，保留原文语义。六类 BIO 没有专用变量域标签。
"""
(R / "docs/PHASE13_INDUSTRIAL.md").write_text(report)
print(report[:530])
if out:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = [x for x in out if x["split"] == "test"]
    fields = ["VAR", "OBJ_DIR", "OBJ_NAME", "CONST_DIR", "empty", "numeric_docs"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    width = 0.8 / len(test)
    for j, x in enumerate(test):
        ax.bar(
            [i + (j - (len(test) - 1) / 2) * width for i in range(len(fields))],
            [x[f] for f in fields],
            width,
            label=x["method"],
        )
    ax.set_xticks(range(len(fields)), fields[:4] + ["No entities", "Numeric flags"])
    ax.set_ylim(0, 10.8)
    ax.set_ylabel("Inputs out of 10")
    ax.set_title(
        "Frozen industrial test | detection counts, no gold labels", loc="left"
    )
    ax.legend(ncol=len(test))
    fig.tight_layout()
    fig.savefig(D / "industrial/detection.png", dpi=150)
