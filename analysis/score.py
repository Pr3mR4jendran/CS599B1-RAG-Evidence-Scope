"""Recompute article tables from compact, per-example observations and reviewed labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from common import DATA, ROOT, MISTRAL, QWEN, RUNS, labels, table, tsv
from evaluation.review import tally
from evaluation.score_followup import compared

OUTCOMES = {"complete", "partial", "one_sided", "wrong", "abstain", "unclear"}
VALUES = {"yes", "no", "unclear", "na"}
PRIMARY = 256
METHODS = ("full", "relevance", "mmr", "detected_pairs", "state_first", "guarded_pairs", "llmlingua2")


def unique_rows(rows):
    deduplicated = {}
    for row in rows:
        key = tuple(row[f] for f in ("cohort", "model", "case_id", "method", "prompt", "cap"))
        old = deduplicated.setdefault(key, row)
        if any(old[field] != row[field] for field in ("context_id", "answer_id")):
            raise ValueError(f"Duplicate method condition has different input or output: {key}")
    return list(deduplicated.values())


def is_primary(row):
    return row["prompt"] == "scoped" and row["cap"] == (0 if row["method"] == "full" else PRIMARY)


def success(row):
    if row["outcome"] == "unclear":
        return None
    return row["outcome"] == ("abstain" if row["expect"] == "abstain" else "complete")


def load_review(path=DATA / "observations.tsv"):
    audit, contexts, answers = labels()
    raw = tsv(path)
    if set(r["run"] for r in raw) != set(RUNS):
        raise ValueError("Require all five runs")
    rows, flags = [], []
    for r in raw:
        uid, run = r["case_id"], r["run"]
        family, stratum = uid.rsplit("-", 1)
        cohort = "poster" if "poster" in run else "final"
        model = MISTRAL if run == "transfer-v1" else QWEN
        action = {"clean_ambiguity": "disambiguate", "unresolved": "conflict",
                  "corrected": "answer", "compatible": "answer", "insufficient": "abstain"}[stratum]
        dec = audit[uid]["decision"] if cohort == "final" and stratum == "clean_ambiguity" else "include"
        if r["capped"] == "1" or r["absent_passage_ids"]:
            flags.append(dict(run=run, case_id=uid, method=r["method"], cap=r["cap"], prompt=r["prompt"],
                              capped=r["capped"], absent_passage_ids=r["absent_passage_ids"],
                              source_decision=dec, answer_id=r["answer_id"]))
        if dec != "include":
            if r["context_id"] or r["answer_id"]:
                raise ValueError(f"Excluded source received labels: {uid}")
            continue
        c, a = contexts[r["context_id"]], answers[r["answer_id"]]
        if ((uid, c["context_id"], r["prompt"], model, r["capped"] == "1") !=
                (c["case_id"], a["context_id"], a["prompt"], a["model"], a["capped"] == "True")):
            raise ValueError(f"Mismatched review key: {uid}")
        if a["outcome"] not in OUTCOMES or not {a["citations_ok"], a["spurious_dispute"],
                                                 c["retained_a"], c["retained_b"]} <= VALUES:
            raise ValueError(f"Invalid review attributes: {uid}")
        if r["absent_passage_ids"] and a["citations_ok"] != "no":
            raise ValueError(f"An absent ID cannot pass citation review: {uid}")
        if len(r["selected_ids"].split()) != int(r["selected_n"]):
            raise ValueError(f"Inconsistent selected passage count: {uid}")
        if int(r["cap"]) and int(r["evidence_tokens"]) > int(r["cap"]):
            raise ValueError(f"Over-budget evidence: {uid}")
        targets = {"disambiguate": 2, "conflict": 2, "answer": 1, "abstain": 0}[action]
        if targets < 2 and (a["outcome"] == "one_sided" or c["retained_b"] != "na"):
            raise ValueError(f"Inconsistent target count: {uid}")
        seconds = sum(float(r[k]) for k in ("selection_s", "detector_s", "reader_s")) if r["selection_s"] else None
        rows.append(dict(r, cohort=cohort, model=model, family=family, stratum=stratum, expect=action,
                         cap=int(r["cap"]), targets=targets, status="ready", has_nuisance=False,
                         outcome=a["outcome"], spurious_dispute=a["spurious_dispute"], citations_ok=a["citations_ok"],
                         evidence_tokens=int(r["evidence_tokens"]), output_tokens=int(r["reader_out"]),
                         reader_tokens=int(r["reader_in"]) + int(r["reader_out"]), detector_tokens=int(r["detector_tokens"]),
                         generate_seconds=float(r["generation_s"]), sequential_seconds=seconds))
    for attr, lookup in (("context_id", contexts), ("answer_id", answers)):
        if {r[attr] for r in rows} != set(lookup):
            raise ValueError(f"Not all released labels were matched: {attr}")
    counts = dict(total=len(raw), eligible=len(rows), excluded=len(raw) - len(rows),
                  runs=Counter(r["run"] for r in raw), capped=Counter(r["run"] for r in raw if r["capped"] == "1"),
                  absent_literal_ids=Counter(r["run"] for r in raw if r["absent_passage_ids"]),
                  distinct_contexts=len(contexts), distinct_answers=len(answers))
    return unique_rows(rows), contexts, answers, flags, counts


def paired_counts(left, right):
    if left.keys() != right.keys():
        raise ValueError("Paired comparisons must use the same cases")
    pairs = [(success(left[k]), success(right[k])) for k in left]
    valid = [(a,b) for a,b in pairs if a is not None and b is not None]
    return dict(pairs=len(pairs), scored_pairs=len(valid), left_correct=sum(a for a,b in valid),
                right_correct=sum(b for a,b in valid), left_only=sum(a and not b for a,b in valid),
                right_only=sum(b and not a for a,b in valid), tied_correct=sum(a and b for a,b in valid),
                tied_incorrect=sum(not a and not b for a,b in valid),
                left_spurious=sum(r["spurious_dispute"]=="yes" for r in left.values()),
                right_spurious=sum(r["spurious_dispute"]=="yes" for r in right.values()))


def prompt_comparison(rows):
    general = [r for r in rows if r["cohort"] == "poster" and r["prompt"] == "general"]
    scope = {(r["case_id"], r["method"], r["cap"]):r for r in rows if r["cohort"] == "poster" and r["prompt"] == "scoped"}
    grouped = defaultdict(dict)
    for row in general:
        key = row["case_id"], row["method"], row["cap"]
        scoped = scope[key]
        if row["context_id"] != scoped["context_id"] or row["model"] != scoped["model"]:
            raise ValueError("Prompt arms used different evidence or readers")
        category = "natural" if row["stratum"] == "clean_ambiguity" else "fictional"
        grouped[category, row["method"]][row["case_id"]] = scoped, row
        grouped[category, "all"][key] = scoped, row
    return [dict(group=group, method=method, left="scoped", right="general",
                 median_scoped_output_tokens=median(a["output_tokens"] for a,b in values.values()),
                 median_general_output_tokens=median(b["output_tokens"] for a,b in values.values()),
                 **paired_counts({k:a for k,(a,b) in values.items()}, {k:b for k,(a,b) in values.items()}))
            for (group,method),values in sorted(grouped.items())]


def transfer_comparison(rows):
    mistral = [r for r in rows if r["model"] == MISTRAL]
    qwen = {(r["case_id"],r["method"],r["cap"]):r for r in rows
            if r["model"]==QWEN and r["cohort"]=="final" and is_primary(r)}
    groups = defaultdict(dict)
    for row in mistral:
        paired = qwen[row["case_id"],row["method"],row["cap"]]
        if row["context_id"] != paired["context_id"]:
            raise ValueError("Reader transfer changed evidence")
        groups[row["method"]][row["case_id"]] = paired, row
        groups["all"][row["case_id"],row["method"]] = paired, row
    return [dict(method=method, left="Qwen3-4B", right="Mistral-7B-Instruct-v0.3",
                 **paired_counts({k:a for k,(a,b) in values.items()},{k:b for k,(a,b) in values.items()}))
            for method,values in sorted(groups.items())]


def budgets(rows, contexts):
    data = defaultdict(dict)
    for row in rows:
        if (row["cohort"] == "final" and row["stratum"] == "clean_ambiguity" and row["model"] == QWEN
                and row["method"] in {"relevance","mmr","guarded_pairs"}):
            data[row["method"],row["cap"]][row["case_id"]] = row
    for method in ("relevance", "mmr", "guarded_pairs"):
        baseline = data[method,PRIMARY]
        for cap in (128,PRIMARY,512):
            current = data[method,cap]
            if current.keys() != baseline.keys():
                raise ValueError(f"Unmatched budget cases for {method}")
            counts = paired_counts(current,baseline)
            flags = [(contexts[r["context_id"]]["retained_a"],contexts[r["context_id"]]["retained_b"])
                     for r in current.values()]
            yield dict(method=method, cap=cap, n=len(current), correct=sum(success(r) is True for r in current.values()),
                       scored=sum(success(r) is not None for r in current.values()),
                       both_retained=flags.count(("yes","yes")),
                       retention_decidable=sum(set(pair) <= {"yes","no"} for pair in flags),
                       wins_vs_256=counts["left_only"], losses_vs_256=counts["right_only"],
                       median_evidence_tokens=median(r["evidence_tokens"] for r in current.values()))


def costs(primary):
    for method in METHODS:
        rows = [r for r in primary if r["method"] == method and r["stratum"] == "clean_ambiguity"]
        yield dict(method=method, n=len(rows), evidence_tokens_median=median(r["evidence_tokens"] for r in rows),
                   reader_input_output_tokens_median=median(r["reader_tokens"] for r in rows),
                   detector_tokens_median=median(r["detector_tokens"] for r in rows),
                   sequential_seconds_median=round(median(r["sequential_seconds"] for r in rows),3))


def joint_counts(primary, contexts):
    for method in METHODS:
        subset = [r for r in primary if r["method"] == method and r["stratum"] == "clean_ambiguity"]
        counts = Counter()
        for row in subset:
            c = contexts[row["context_id"]]
            pair = c["retained_a"], c["retained_b"]
            coverage = "unknown" if "unclear" in pair else ("present" if pair == ("yes", "yes") else "absent")
            result = {True: "complete", False: "error", None: "unclear"}[success(row)]
            counts[result + "_" + coverage] += 1
            counts[row["outcome"]] += 1
            counts["complete_cited"] += result == "complete" and row["citations_ok"] == "yes"
        keys = ["complete", "complete_cited", "partial", "one_sided", "abstain", "wrong", "unclear"]
        keys.extend(state + "_" + cov for state in ("complete", "error", "unclear")
                    for cov in ("present", "absent", "unknown"))
        yield dict(method=method, n=len(subset), **{k: counts[k] for k in keys})


def selection_counts(primary):
    by_key = {(r["case_id"], r["method"]): r for r in primary}
    groups = defaultdict(Counter)
    for row in primary:
        group = "natural" if row["stratum"] == "clean_ambiguity" else "fictional"
        counts = groups[group, row["method"], row["action"]]
        counts["cases"] += 1
        counts["learned_trials"] += int(row["learned_trials"])
        for baseline in ("relevance", "state_first"):
            other = by_key[row["case_id"], baseline]
            for attr in ("context_id", "answer_id"):
                counts[f"same_{attr}_as_{baseline}"] += row[attr] == other[attr]
            if None not in (success(row), success(other)):
                counts[f"wins_vs_{baseline}"] += success(row) > success(other)
                counts[f"losses_vs_{baseline}"] += success(row) < success(other)
    for (group, method, action), c in sorted(groups.items()):
        yield dict(group=group, method=method, action=action, **c)


def detector_counts(primary):
    for method in ("detected_pairs", "state_first"):
        for group in ("clean_ambiguity", "unresolved", "compatible", "corrected", "insufficient"):
            states = Counter(r["detector"] for r in primary if r["method"] == method and r["stratum"] == group)
            expected = {"clean_ambiguity": "ambiguity", "unresolved": "unresolved", "compatible": "unique",
                        "corrected": "unique", "insufficient": "insufficient"}[group]
            paired = states["ambiguity"] + states["unresolved"]
            n = sum(states.values())
            yield dict(method=method, stratum=group, cases=n, invalid=states["invalid"],
                       pair_proposed=paired, specifically_unresolved=states["unresolved"],
                       valid_no_pair=n - paired - states["invalid"],
                       state_correct=states[expected] if method == "state_first" else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, default=DATA / "observations.tsv")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, contexts, answers, flags, counts = load_review(args.observations)
    primary = [r for r in rows if r["cohort"] == "final" and r["model"] == QWEN and is_primary(r)]
    development = [r for r in rows if r["cohort"] == "poster" and is_primary(r)]
    scored = [(r, success(r)) for r in primary if success(r) is not None]
    contrasts = [
        ("detected_pairs","relevance"), ("mmr","relevance"), ("guarded_pairs","relevance"),
        ("llmlingua2","relevance"), ("guarded_pairs","mmr"), ("guarded_pairs","state_first"),
        ("detected_pairs","mmr"), ("llmlingua2","mmr"),
    ]
    metrics = {
        "final_256_metrics": list(tally(primary,contexts,answers)),
        "development_256_metrics": list(tally(development,contexts,answers)),
        "matched_final_comparisons": [row for a,b in contrasts for row in compared(scored,a,b,PRIMARY)],
        "budget_checks": list(budgets(rows,contexts)),
        "prompt_comparisons": prompt_comparison(rows),
        "mistral_transfer_comparisons": transfer_comparison(rows),
        "final_natural_costs": list(costs(primary)),
        "flags_review": flags,
        "joint_outcomes": list(joint_counts(primary, contexts)),
        "selection_actions": list(selection_counts(primary)),
        "detector_decisions": list(detector_counts(primary)),
    }
    for name, items in metrics.items():
        table(args.out / (name + ".tsv"), items)
    audit, _, _ = labels()
    summary = dict(source_decisions=Counter(a["decision"] for a in audit.values()),
                   counts=counts, unique_method_rows=len(rows), primary_rows=len(primary), development_rows=len(development),
                   scores_exclude_unclear=True, original_reviewed_answers_reused=sum(int(a["prior_exact"]) for a in answers.values()))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
