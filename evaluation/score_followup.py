"""Score explicitly filled review forms and matched family-level comparisons."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random

from evaluation.diagnostics import table
from evaluation.review import OUTCOMES, YN, load_labels, tally, write_tsv
from experiments.prepare import CASES, ROOT, read_jsonl


def make_source_form(path):
    rows = []
    for c in read_jsonl(CASES):
        if c["cohort"] == "final" and c["stratum"] == "clean_ambiguity":
            a, b = (item["claim"] for item in c["targets"])
            rows.append(dict(case_id=c["id"], question=c["question"], proposed_a=a, proposed_b=b,
                             original_evidence="\n".join(f"[{u['id']}] {u['text']}" for u in c["units"]),
                             decision="", notes=""))
    write_tsv(path, rows, list(rows[0]))


def audited_cases(path, known_cases):
    if path is None:
        raise ValueError("Complete the source-only final audit and supply --source-audit for any final natural scores")
    with path.open(encoding="utf-8-sig", newline="") as file:
        records = list(csv.DictReader(file, delimiter="\t"))
    decisions = {r["case_id"]: r["decision"].strip().lower() for r in records}
    if len(decisions) != len(records) or set(decisions) != known_cases:
        raise ValueError("The audit must contain each frozen final natural case exactly once")
    if any(d not in {"include", "exclude", "unclear"} for d in decisions.values()):
        raise ValueError("Audit each final source case as include, exclude, or unclear before scoring")
    if any(decisions[r["case_id"]] != "include" and not r["notes"].strip() for r in records):
        raise ValueError("Record the reason for every excluded or unclear case")
    return decisions


def compared(rows, left, right, budget, draws=5000):
    grouped = defaultdict(dict)
    for item, success in rows:
        if item["cap"] == (0 if item["method"] == "full" else budget):
            grouped[item["stratum"], item["family"], item["case_id"]][item["method"]] = success
    for stratum in sorted({key[0] for key in grouped}):
        groups = defaultdict(list)
        wins, losses, shared_success, shared_failure = 0, 0, 0, 0
        for (group, family, _), values in grouped.items():
            if group != stratum or not {left, right} <= values.keys():
                continue
            a, b = values[left], values[right]
            groups[family].append(a-b)
            wins += a > b
            losses += a < b
            shared_success += bool(a and b)
            shared_failure += not (a or b)
        if not groups:
            continue
        # Sample one cluster per family with replacement, retaining its cases.
        items = [(sum(values), len(values)) for _, values in sorted(groups.items())]
        total = sum(n for _, n in items)
        low = high = ""
        if len(items) > 1:
            rng = random.Random(20261203)
            samples = []
            for _ in range(draws):
                sample = rng.choices(items, k=len(items))
                samples.append(sum(delta for delta, _ in sample) / sum(n for _, n in sample))
            samples.sort()
            low, high = (round(samples[int(p*(draws-1))], 5) for p in (0.025, 0.975))
        yield dict(stratum=stratum, left=left, right=right, cap=budget, matched_families=len(items), matched_cases=total,
                   left_only=wins, right_only=losses, both_correct=shared_success, both_incorrect=shared_failure,
                   difference=round((wins-losses)/total,5), ci_low=low, ci_high=high)


def score(args):
    directory = args.panel / "review"
    key = read_jsonl(directory / "key.jsonl")
    final = {c["id"] for c in read_jsonl(CASES) if c["cohort"] == "final" and c["stratum"] == "clean_ambiguity"}
    audit = audited_cases(args.source_audit, final) if any(r["case_id"] in final for r in key) else {}
    c = load_labels(directory/"context.tsv", {r["context_id"] for r in key},
                    {k: YN for k in ("retained_a", "retained_b", "nuisance_retained")})
    a = load_labels(directory/"answers.tsv", {r["answer_id"] for r in key},
                    {"outcome": OUTCOMES, **{k: YN for k in ("spurious_dispute", "nuisance_endorsed", "citations_ok")}})
    allowed = [r for r in key if audit.get(r["case_id"], "include") == "include"]
    judged = [(r, int(label == ("abstain" if r["expect"] == "abstain" else "complete")))
              for r in allowed if (label := a.get(r["answer_id"], {}).get("outcome")) not in {None, "", "unclear"}]
    if not judged:
        raise ValueError("The supplied panel has no decisively scored answers")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [dict(row, annotation_provenance=args.provenance) for row in tally(allowed, c, a)]
    table(args.out/"reviewed_metrics.tsv", rows)
    pairs = [tuple(pair.split(":")) for pair in args.pair]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        raise ValueError("Use --pair LEFT:RIGHT")
    comparisons = [dict(row, annotation_provenance=args.provenance) for left, right in pairs
                   for row in compared(judged, left, right, args.budget)]
    table(args.out/"paired_accuracy.tsv", comparisons)
    print(f"SCORED {len(judged)}/{len(allowed)} decisive answers ({len(key)-len(allowed)} rows excluded by source audit)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-source-form", type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--source-audit", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--provenance", help="Describe who produced and reviewed these labels")
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--pair", action="append", default=[])
    args = parser.parse_args()
    if args.make_source_form:
        make_source_form(args.make_source_form)
    elif args.panel and args.out and args.provenance:
        score(args)
    else:
        parser.error("Use --make-source-form or supply --panel, --out and --provenance")
