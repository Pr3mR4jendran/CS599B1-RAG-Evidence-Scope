"""Prepare matched evidence contexts for the development pilot (no GPU required)."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
import re
import statistics
import csv

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "cases.jsonl"
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
CORE = {"clean_ambiguity", "unresolved"}
METHODS = ("full", "relevance", "oracle")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_tsv(path, rows, fields):
    # A BOM makes non-ASCII passages legible when the TSV is opened in Excel.
    with Path(path).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_cases(cases):
    ids = set()
    for case in cases:
        if case["id"] in ids:
            raise ValueError(f"Duplicate case: {case['id']}")
        ids.add(case["id"])
        units = {unit["id"]: unit["text"] for unit in case["units"]}
        expected = {"disambiguate": 2, "conflict": 2, "answer": 1, "abstain": 0}
        if not case["question"].strip() or not units or len(units) != len(case["units"]):
            raise ValueError(f"Invalid question or evidence IDs: {case['id']}")
        if len(case["targets"]) != expected[case["expect"]]:
            raise ValueError(f"Wrong target count: {case['id']}")
        for target in case["targets"]:
            if not target["claim"].strip() or not target["anchors"] or not set(target["anchors"]) <= units.keys():
                raise ValueError(f"Invalid anchor bundle: {case['id']}")


def tfidf_rank(question, units):
    """Cosine TF-IDF with smoothed IDF fitted to this context's sentences."""
    def terms(s):
        return Counter(re.findall(r"[^\W_]+", s.casefold()))

    docs = [terms(u["text"]) for u in units]
    df = Counter(t for doc in docs for t in doc)

    def vector(counts):
        return {t: (1 + log(n)) * (1 + log((1 + len(docs)) / (1 + df[t])))
                for t, n in counts.items()}

    query = vector(terms(question))
    qnorm = sqrt(sum(x*x for x in query.values()))
    scores = []
    for i, doc in enumerate(docs):
        vec = vector(doc)
        denom = qnorm * sqrt(sum(x*x for x in vec.values()))
        score = sum(query.get(t, 0.0)*x for t, x in vec.items()) / denom if denom else 0.0
        scores.append((score, i))
    return [units[i]["id"] for _, i in sorted(scores, key=lambda item: (-item[0], item[1]))]


def render(units, ids):
    return "\n".join(f"[{u['id']}] {u['text']}" for u in units if u["id"] in ids)


def pack(units, ranking, budget, count, required=()):
    chosen = set(required)
    if count(render(units, chosen)) > budget:
        return None
    for uid in ranking:
        trial = chosen | {uid}
        if count(render(units, trial)) <= budget:
            chosen = trial
    return chosen


def plan_case(case, budget, count):
    units = case["units"]
    all_ids = {u["id"] for u in units}
    full_tokens = count(render(units, all_ids))
    binding = full_tokens > budget
    ranking = tfidf_rank(case["question"], units)
    targets = [set(t["anchors"]) for t in case["targets"]]
    required = set.union(*targets) if len(targets) == 2 else set()
    floor = count(render(units, required)) if required else None
    for method in METHODS:
        if method == "oracle" and not required:
            continue
        if method == "full" or not binding:
            chosen = all_ids
        else:
            chosen = pack(units, ranking, budget, count, required if method == "oracle" else ())
        evidence = render(units, chosen) if chosen is not None else None
        tokens = count(evidence) if evidence is not None else None
        if method != "full" and tokens is not None and tokens > budget:
            raise RuntimeError("Evidence budget exceeded")
        yield {
            "id": f"{case['id']}:{method}:{budget}", "case_id": case["id"],
            "family": case["family"], "stratum": case["stratum"], "method": method,
            "cap": None if method == "full" else budget, "comparison_cap": budget,
            "binding": binding, "full_tokens": full_tokens, "oracle_floor": floor,
            "status": "ready" if chosen is not None else "infeasible",
            "selected": [u["id"] for u in units if chosen is not None and u["id"] in chosen],
            "anchors_hit": [t <= chosen for t in targets] if chosen is not None else None,
            "evidence_tokens": tokens, "question": case["question"], "evidence": evidence,
        }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["stratum"], row["method"]].append(row)
    for (stratum, method), group in sorted(groups.items()):
        ready = [r for r in group if r["status"] == "ready"]
        pairs = [r for r in ready if len(r["anchors_hit"]) == 2]
        binding_pairs = [r for r in pairs if r["binding"]]
        yield {
            "stratum": stratum, "method": method, "comparison_cap": group[0]["comparison_cap"],
            "planned": len(group), "ready": len(ready), "binding": sum(r["binding"] for r in group),
            "pair_hits": sum(all(r["anchors_hit"]) for r in pairs), "pair_n": len(pairs),
            "binding_pair_hits": sum(all(r["anchors_hit"]) for r in binding_pairs),
            "binding_pair_n": len(binding_pairs), "infeasible": len(group)-len(ready),
            "mean_evidence_tokens": round(statistics.mean(r["evidence_tokens"] for r in ready), 1) if ready else "",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Pinned Qwen3-4B tokenizer.json")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--subset", choices=("all", "core"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("--budget must be positive")
    if sha256(args.tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA:
        parser.error("tokenizer.json does not match the pinned Qwen3-4B checkpoint")

    from tokenizers import Tokenizer, __version__ as tokenizers_version

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    def count(s):
        return len(tokenizer.encode(s, add_special_tokens=False).ids)

    cases = read_jsonl(args.cases)
    validate_cases(cases)
    selected = [c for c in cases if args.subset == "all" or c["stratum"] in CORE]
    rows = [row for case in selected for row in plan_case(case, args.budget, count)]
    summary = list(summarize(rows))
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "plan.jsonl", rows)
    write_tsv(args.out / "anchor_summary.tsv", summary, list(summary[0]))
    (args.out / "plan_meta.json").write_text(json.dumps({
        "budget": args.budget, "subset": args.subset, "contexts": len(selected),
        "families": len({c["family"] for c in selected}), "planned_rows": len(rows),
        "ready_rows": sum(r["status"] == "ready" for r in rows),
        "cases_sha256": sha256(args.cases.read_bytes()).hexdigest(),
        "tokenizer_sha256": TOKENIZER_SHA, "tokenizers": tokenizers_version,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"PREPARE_OK {len(selected)} contexts, {len(rows)} planned rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
