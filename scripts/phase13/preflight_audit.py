from pathlib import Path
from collections import Counter, defaultdict
import json, csv, re, hashlib

R = Path(__file__).resolve().parents[2]
P = R / "experiments/phase13_preflight"
D = R / "experiments/phase13"
I = D / "industrial"
I.mkdir(parents=True, exist_ok=True)
T = D / "reports"
T.mkdir(exist_ok=True)


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False))


def table(p, rows):
    if not rows:
        return
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


src = R / "third_party/nl4opt-competition/ner_data/train/train.txt"
docs = []
stats = Counter()
freq = defaultdict(Counter)
length = Counter()
for block in src.read_text().strip().split("\n\n")[1:]:
    words = []
    tags = []
    entities = {}
    for line in block.splitlines():
        word, _, _, tag = line.split("\t")
        i = len(words)
        words.append(word.lower())
        tags.append(tag)
        if tag.startswith("B-"):
            a = i
        elif tag.startswith("I-"):
            assert i and tags[-2][2:] == tag[2:], (i, tag)
        if tag != "O":
            if tag.startswith("I-"):
                del entities[a, i]
            entities[a, i + 1] = tag[2:]
    for (a, b), l in entities.items():
        stats[l] += 1
        freq[" ".join(words[a:b])][l] += 1
        if l == "OBJ_NAME":
            length[b - a] += 1
    docs.append((words, tags, entities))
tot = Counter()
o = Counter()
part = Counter()
sizes = set(len(x.split()) for x in freq)
for words, tags, entities in docs:
    for k in sizes:
        for a in range(len(words) - k + 1):
            b = a + k
            p = " ".join(words[a:b])
            if p in freq:
                tot[p] += 1
                if (a, b) not in entities:
                    if set(tags[a:b]) == {"O"}:
                        o[p] += 1
                    else:
                        part[p] += 1
diff = []
csvdata = list(csv.DictReader((P / "train_phrase_statistics.csv").open()))
for x in csvdata:
    p = x["phrase"]
    if (tot[p], o[p], part[p], freq.get(p)) != (
        int(x["total_occurrences"]),
        int(x["o_occurrences"]),
        int(x["partial_overlap_occurrences"]),
        json.loads(x["label_distribution"]),
    ):
        diff.append(p)


def load(n):
    return json.loads((P / n).read_text())


bad = []
for n in ["const_dir", "obj_name"]:
    for x in load(n + "_patterns.json")["patterns"]:
        p = x["phrase"]
        if (
            x["entity_hits"] != freq.get(p, Counter())[n.upper()]
            or x["total_occurrences"] != tot[p]
        ):
            bad.append(p)
for p, n in load("var_context_statistics.json")["top_var_phrases"]:
    if n != freq[p]["VAR"]:
        bad.append(p)
for x in load("ambiguous_phrases.json")["phrases"]:
    if freq[x["phrase"]] != x["entity_hits"]:
        bad.append(x["phrase"])
result = dict(
    files={
        x.name: hashlib.sha256(x.read_bytes()).hexdigest()
        for x in P.glob("*")
        if x.is_file()
    },
    train_hash=hashlib.sha256(src.read_bytes()).hexdigest(),
    docs=len(docs),
    full_spans=stats,
    obj_length=length,
    mean=sum(k * v for k, v in length.items()) / sum(length.values()),
    phrases=len(freq),
    csv_rows=len(csvdata),
    csv_discrepancy=diff,
    pattern_discrepancy=bad,
)
print({k: v for k, v in result.items() if k != "files"}.__str__()[:700])
dump(T / "preflight_audit.json", result)
# Distinguish word-level export errors from subword SpanF1.
base = lines(R / "experiments/phase12/N0_uiuc.jsonl")
gold = {
    x["problem_id"]: x for x in lines(R / "experiments/phase11/uiuc11/inputs/A3.jsonl")
}
err = []
for x in base:
    y = gold[x["problem_id"]]
    assert x["document"] == y["document"]
    for u, v, kind in [(x, y, "FP"), (y, x, "FN")]:
        for s in u["spans"]:
            if s["label"] != "OBJ_NAME":
                continue
            a, b = s["start"], s["end"]
            hit = [z for z in v["spans"] if z["start"] < b and z["end"] > a]
            if any(
                z["label"] == "OBJ_NAME" and (a, b) == (z["start"], z["end"])
                for z in hit
            ):
                continue
            code = (
                "boundary"
                if any(z["label"] == "OBJ_NAME" for z in hit)
                else "type_overlap"
                if hit
                else "absent"
            )
            key = s["text"].lower()
            err.append(
                dict(
                    pid=x["problem_id"],
                    kind=kind,
                    code=code,
                    text=key,
                    multi=int(len(key.split()) > 1),
                    mentions=len(
                        re.findall(
                            r"\b" + re.escape(key) + r"\b", x["document"], flags=re.I
                        )
                    ),
                    hits=freq.get(key, {}).get("OBJ_NAME", 0),
                    total=tot[key],
                    context=x["document"][max(0, a - 45) : b + 45],
                )
            )
table(T / "obj_name_errors.csv", err)
print(
    Counter((x["kind"], x["code"]) for x in err),
    Counter(x["text"] for x in err).most_common(10),
    sum(x["multi"] for x in err),
    sum(x["mentions"] > 1 for x in err),
)
splits = json.loads((R / "experiments/phase11/splits/frozen.json").read_text())
split = {
    s + "_" + x: k
    for k in ("train", "dev", "test")
    for x in splits[k]
    for s in ["LP", "MILP"]
}
source = {
    x["problem_id"]: x["document"]
    for x in lines(R / "experiments/phase12/I0_uiuc.jsonl")
}
review = []
for k in ["train", "dev"]:
    records = lines(P / ("industrial_" + k + "_annotation_draft.jsonl"))
    assert {x["problem_id"] for x in records} == {p for p in split if split[p] == k}
    for x in records:
        p = x["problem_id"]
        d = x["document"]
        assert (
            source[p] == d
            and not x["human_verified"]
            and x["annotation_status"] == "LLM_ASSISTED_UNVERIFIED"
        )
        for s in x["spans"] + x["uncertain_or_unmappable"]:
            a, b = s["start"], s["end"]
            l = s.get("label", "")
            assert d[a:b] == s["text"] and (not l or l in stats)
            flags = []
            if a and d[a - 1] == "-" or d[a:b].startswith("-"):
                flags.append("sign")
            if l in ("OBJ_NAME", "CONST_DIR", "VAR"):
                flags.append("semantic_boundary")
            if any(t is not s and t["start"] < b and t["end"] > a for t in x["spans"]):
                flags.append("overlap")
            review.append(
                dict(
                    pid=p,
                    split=k,
                    start=a,
                    end=b,
                    text=d[a:b],
                    label=l,
                    issue=s.get("issue", ""),
                    flags="|".join(flags),
                    context=d[max(0, a - 50) : b + 50],
                    decision="",
                    new_label="",
                    new_start="",
                    new_end="",
                    reviewer="",
                    status=x["annotation_status"],
                )
            )
        review.append(
            dict.fromkeys(review[-1], "")
            | dict(
                pid=p,
                split=k,
                issue="check_missing_implicit_vars_option_ids_domain",
                context=d,
                status=x["annotation_status"],
            )
        )
table(I / "review_template.csv", review)
print(
    Counter((x["split"], bool(x["label"])) for x in review),
    Counter(x["flags"] for x in review),
)
