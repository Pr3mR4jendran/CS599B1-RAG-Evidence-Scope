"""Export method-blind review sheets and summarize only explicitly scored judgments."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from experiments.prepare import CASES, read_jsonl, write_jsonl, write_tsv

YN = {"yes", "no", "unclear", "na", ""}
OUTCOMES = {"complete", "one_sided", "partial", "abstain", "wrong", "unclear", ""}
BASE = ["review_id", "question", "expected_action", "target_a", "target_b", "nuisance", "evidence", "labels_status"]
CONTEXT_FIELDS = BASE + ["retained_a", "retained_b", "nuisance_retained", "notes"]
ANSWER_FIELDS = BASE + [
    "response", "hit_output_cap", "outcome", "spurious_dispute", "nuisance_endorsed", "citations_ok", "notes",
]


def index(rows, key):
    by_id = {r[key]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate {key} in input")
    return by_id


def blind_id(kind, row_id):
    digest = sha256(f"blind-order-20261110:{kind}:{row_id}".encode()).hexdigest()
    return f"{kind}-{digest[:14]}"


def display_text(value):
    # Treat strings as text when using a spreadsheet for the manual review.
    text = value or ""
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def export(run, cases_path):
    plan_file = run / "plan.jsonl"
    plan_sha = sha256(plan_file.read_bytes()).hexdigest()
    plan = index(read_jsonl(plan_file), "id")
    meta = json.loads((run / "plan_meta.json").read_text(encoding="utf-8"))
    if sha256(cases_path.read_bytes()).hexdigest() != meta["cases_sha256"]:
        raise ValueError("Case metadata is not the version used to prepare the run")
    cases = index(read_jsonl(cases_path), "id")
    response_path = run / "responses.jsonl"
    responses = index(read_jsonl(response_path), "id") if response_path.exists() else {}
    if any(i not in plan or plan[i]["status"] != "ready" or r["plan_sha256"] != plan_sha
           for i, r in responses.items()):
        raise ValueError("Responses do not match this plan")
    context_rows, answer_rows, key = [], [], []
    for row in plan.values():
        case = cases[row["case_id"]]
        item = {"plan_id": row["id"], "case_id": row["case_id"], "family": row["family"],
                "stratum": row["stratum"], "method": row["method"], "cap": row["comparison_cap"],
                "status": row["status"], "targets": len(case["targets"]), "expect": case["expect"],
                "context_id": None, "answer_id": None, "generate_seconds": None,
                "has_nuisance": bool(case["nuisance"])}
        key.append(item)
        if row["status"] != "ready":
            continue
        targets = [t["claim"] for t in case["targets"]] + ["", ""]
        nuisance = case["nuisance"]
        base = {
            "question": display_text(row["question"]), "expected_action": case["expect"],
            "target_a": display_text(targets[0]), "target_b": display_text(targets[1]),
            "nuisance": f"[{nuisance['source']}] {nuisance['description']}" if nuisance else "",
            "evidence": display_text(row["evidence"]),
            "labels_status": case.get("labels_status", "Verify the targets before scoring"),
        }
        item["context_id"] = blind_id("C", row["id"])
        context_rows.append(dict(base, review_id=item["context_id"]))
        if row["id"] in responses:
            response = responses[row["id"]]
            item["answer_id"] = blind_id("A", row["id"])
            item["generate_seconds"] = response["generate_seconds"]
            answer_rows.append(dict(base, review_id=item["answer_id"],
                                    response=display_text(response["response"]),
                                    hit_output_cap=response["hit_output_cap"]))
    directory = run / "review"
    directory.mkdir(exist_ok=False)
    write_tsv(directory / "context.tsv", sorted(context_rows, key=lambda r: r["review_id"]), CONTEXT_FIELDS)
    write_tsv(directory / "answers.tsv", sorted(answer_rows, key=lambda r: r["review_id"]), ANSWER_FIELDS)
    write_jsonl(directory / "key.jsonl", key)
    print(f"REVIEW_OK {len(context_rows)} contexts, {len(answer_rows)} responses -> {directory}")


def load_labels(path, valid_ids, rules):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = index(list(csv.DictReader(handle, delimiter="\t")), "review_id")
    if not rows.keys() <= valid_ids:
        raise ValueError(f"Unknown review IDs in {path}")
    for review_id, row in rows.items():
        for field, choices in rules.items():
            if field not in row or row[field] is None:
                raise ValueError(f"Missing {field} for {review_id}; preserve TSV columns")
            row[field] = row[field].strip().lower()
            if row[field] not in choices:
                raise ValueError(f"Invalid {field}={row[field]!r} for {review_id}")
    return rows


def tally(key, contexts, answers):
    groups = defaultdict(list)
    full_complete = {
        i["case_id"] for i in key if i["method"] == "full"
        and answers.get(i["answer_id"], {}).get("outcome") == "complete"
    }
    for item in key:
        groups[item["stratum"], item["method"], item["cap"]].append(item)
    for (stratum, method, cap), items in sorted(groups.items()):
        stats = defaultdict(int)
        for item in items:
            context = contexts.get(item["context_id"], {})
            response = answers.get(item["answer_id"], {})
            two = item["targets"] == 2
            outcome = response.get("outcome", "")
            if not two and outcome == "one_sided":
                raise ValueError(f"'one_sided' needs two eligible targets: {item['answer_id']}")
            scored_pair = two and all(context.get(k) in {"yes", "no"} for k in ("retained_a", "retained_b"))
            both = scored_pair and all(context[k] == "yes" for k in ("retained_a", "retained_b"))
            stats["pair_context_scored"] += scored_pair
            stats["both_retained"] += both
            stats["single_context_scored"] += item["targets"] == 1 and context.get("retained_a") in {"yes", "no"}
            stats["single_target_retained"] += item["targets"] == 1 and context.get("retained_a") == "yes"
            judged = outcome not in {"", "unclear"}
            stats["answers_scored"] += judged
            stats["two_target_answers_scored"] += judged and two
            stats["task_correct"] += outcome == ("abstain" if item["expect"] == "abstain" else "complete")
            diagnostic = two and judged and item["case_id"] in full_complete
            stats["full_complete_subset_scored"] += diagnostic
            stats["one_sided_in_full_complete_subset"] += diagnostic and outcome == "one_sided"
            if outcome == "one_sided":
                stats["one_sided"] += 1
                category = "both_present" if both else ("pair_missing" if scored_pair else "context_unscored")
                stats[f"one_sided_{category}"] += 1
            if item["has_nuisance"]:
                stats["nuisance_context_scored"] += context.get("nuisance_retained") in {"yes", "no"}
                stats["nuisance_retained"] += context.get("nuisance_retained") == "yes"
                stats["nuisance_answer_scored"] += response.get("nuisance_endorsed") in {"yes", "no"}
                stats["nuisance_endorsed"] += response.get("nuisance_endorsed") == "yes"
            stats["dispute_scored"] += response.get("spurious_dispute") in {"yes", "no"}
            stats["spurious_disputes"] += response.get("spurious_dispute") == "yes"
            stats["citations_scored"] += response.get("citations_ok") in {"yes", "no"}
            stats["citations_correct"] += response.get("citations_ok") == "yes"
        latency = [i["generate_seconds"] for i in items if i["generate_seconds"] is not None]
        fields = (
            "pair_context_scored", "both_retained", "single_context_scored", "single_target_retained",
            "answers_scored", "task_correct",
            "two_target_answers_scored", "one_sided", "one_sided_both_present",
            "one_sided_pair_missing", "one_sided_context_unscored",
            "full_complete_subset_scored", "one_sided_in_full_complete_subset", "dispute_scored",
            "spurious_disputes", "nuisance_context_scored", "nuisance_retained",
            "nuisance_answer_scored", "nuisance_endorsed", "citations_scored", "citations_correct",
        )
        yield {
            "stratum": stratum, "method": method, "comparison_cap": cap, "planned": len(items),
            "contexts_ready": sum(i["status"] == "ready" for i in items), "responses": len(latency),
            **{name: stats[name] for name in fields},
            "median_generate_seconds": round(median(latency), 3) if latency else "",
        }


def summarize(run, output):
    directory = run / "review"
    key = read_jsonl(directory / "key.jsonl")
    context_labels = load_labels(
        directory / "context.tsv", {i["context_id"] for i in key if i["context_id"]},
        {k: YN for k in ("retained_a", "retained_b", "nuisance_retained")},
    )
    answer_labels = load_labels(
        directory / "answers.tsv", {i["answer_id"] for i in key if i["answer_id"]},
        {"outcome": OUTCOMES, **{k: YN for k in ("spurious_dispute", "nuisance_endorsed", "citations_ok")}},
    )
    rows = list(tally(key, context_labels, answer_labels))
    write_tsv(output, rows, list(rows[0]))
    print(f"SCORES_OK {sum(r['answers_scored'] for r in rows)} scored responses -> {output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("export")
    prepare.add_argument("--run", type=Path, required=True)
    prepare.add_argument("--cases", type=Path, default=CASES)
    score = sub.add_parser("summarize")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "export":
        export(args.run, args.cases)
    else:
        summarize(args.run, args.out)


if __name__ == "__main__":
    main()
