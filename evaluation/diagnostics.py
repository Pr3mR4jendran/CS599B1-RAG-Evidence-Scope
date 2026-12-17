"""Summaries that can be generated immediately, without semantic grading."""
from collections import Counter, defaultdict
import csv
import io
import os
import re
from statistics import median

from experiments.methods import DETECTOR_FOR

LITERAL_ID = re.compile(r"\bD\d+\.S\d+\b")
PAIRS = {"ambiguity", "unresolved"}


def table(path, rows):
    if not rows:
        return
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(buffer.getvalue().encode("utf-8"))
    os.replace(temp, path)


def med(values):
    return round(median(values), 5) if values else ""


def control_rows(cases, detections):
    groups = defaultdict(Counter)
    for item in detections.values():
        case = cases[item["case_id"]]
        if case["provenance"]["dataset"] != "controlled_fiction":
            continue
        counts = groups[item["version"], case["stratum"]]
        result = item["parsed"]
        positive = case["expect"] == "conflict"
        kind = result["kind"]
        counts["cases"] += 1
        counts["invalid"] += not result["valid"]
        counts["specifically_unresolved"] += kind == "unresolved"
        counts["pair_proposed"] += kind in PAIRS
        counts["false_pair_proposed"] += (not positive and kind in PAIRS)
        counts["pair_decision_correct"] += result["valid"] and (kind in PAIRS) == positive
        expected = {"unresolved": "unresolved", "corrected": "unique",
                    "compatible": "unique", "insufficient": "insufficient"}[case["stratum"]]
        counts["state_correct"] += kind == expected
        anchored = [set(t["anchors"]) for t in case["targets"]]
        if anchored and all(anchored):
            counts["anchor_pool_cases"] += 1
            counts["exact_anchors_in_pool"] += all(a <= set(item["candidate_ids"]) for a in anchored)
    metrics = ("cases", "invalid", "specifically_unresolved", "pair_proposed", "false_pair_proposed",
               "pair_decision_correct", "anchor_pool_cases", "exact_anchors_in_pool")
    return [dict(detector=version, stratum=stratum, **{k: c[k] for k in metrics},
                 state_correct=c["state_correct"] if version == "state_first" else "",
                 scope="synthetic labels; pair/no-pair decision only, not semantic bundle accuracy")
            for (version, stratum), c in sorted(groups.items())]


def write_diagnostics(target, cases, plan, responses, detections, calls):
    by_case = {c["id"]: c for c in cases}
    table(target/"control_detector.tsv", control_rows(by_case, detections))
    groups = defaultdict(list)
    events = defaultdict(Counter)
    for row in plan:
        group = (row["prompt_version"], row["stratum"], row["method"], row["comparison_cap"])
        groups[group].append(row)
        events[group][row["selection_note"]] += 1
    statistics = []
    actions = []
    for (prompt, stratum, method, cap), rows in sorted(groups.items()):
        reader_seconds, reader_tokens, detector_seconds, selection_seconds, total_seconds = [], [], [], [], []
        evidence_tokens = []
        counts = Counter()
        for row in rows:
            response = responses[row["id"]]
            cited = set(LITERAL_ID.findall(response["response"]))
            chosen = set(row["selected"])
            evidence_tokens.append(row["evidence_tokens"])
            reader_seconds.append(response["call_seconds"])
            reader_tokens.append(response["input_tokens"] + response["output_tokens"])
            counts["literal_id_missing"] += not cited
            counts["out_of_context_id"] += bool(cited - chosen)
            counts["capped"] += response["hit_output_cap"]
            counts["binding"] += row["binding"]
            counts["reused_reader_rows"] += response["request_reused"]
            counts["scope_leads_kept"] += bool(set(row["added_scope_leads"]) & chosen)
            if row["detector_id"]:
                detector = detections[row["detector_id"]]
                # Nonbinding inputs would bypass detection in deployment. The
                # experiment still runs the detector for the standalone audit.
                if row["binding"]:
                    detector_seconds.append(calls[detector["request_key"]]["call_seconds"] + detector["preparation_seconds"])
                    counts["detector_tokens"] += calls[detector["request_key"]]["input_tokens"] + calls[detector["request_key"]]["output_tokens"]
            sel = row["selection_seconds"]
            if sel is not None:
                selection_seconds.append(sel)
                det = detector_seconds[-1] if row["detector_id"] and row["binding"] else 0
                total_seconds.append(sel + det + response["call_seconds"])
            case = by_case[row["case_id"]]
            if method != "llmlingua2" and case["provenance"]["dataset"] == "controlled_fiction":
                # Exact designated-unit coverage is intentionally narrower than
                # usable semantic support and is not a response score.
                anchors = [set(t["anchors"]) for t in case["targets"]]
                if anchors and all(anchors):
                    counts["exact_anchor_cases"] += 1
                    counts["exact_anchors_retained"] += all(bundle <= chosen for bundle in anchors)
                cue = set(case["provenance"].get("resolution_ids", []))
                if stratum == "corrected" and not cue and anchors:
                    cue = anchors[0]  # Original fictional corrected targets are anchored at their audit sentence.
                if cue:
                    counts["correction_cases"] += 1
                    counts["exact_cue_retained"] += cue <= chosen
        first = dict(prompt=prompt, stratum=stratum, method=method, cap=cap)
        metrics = ("binding", "capped", "literal_id_missing", "out_of_context_id", "reused_reader_rows",
                   "scope_leads_kept", "exact_anchor_cases", "exact_anchors_retained", "correction_cases",
                   "exact_cue_retained", "detector_tokens")
        statistics.append(dict(**first, rows=len(rows), median_evidence_tokens=med(evidence_tokens),
                               median_reader_total_tokens=med(reader_tokens), median_reader_seconds=med(reader_seconds),
                               median_detector_seconds_binding=med(detector_seconds), median_selection_seconds=med(selection_seconds),
                               median_sequential_seconds=med(total_seconds), **{k: counts[k] for k in metrics}))
        for note, n in sorted(events[prompt, stratum, method, cap].items()):
            actions.append(dict(**first, action=note, rows=n))
    table(target/"mechanical_summary.tsv", statistics)
    table(target/"selection_actions.tsv", actions)
    text = ["# Run diagnostics", "", "Reader meaning and correctness still require rubric review.", "",
            "Sequential time is the per-case sum of selection, any required detector preparation/inference, and reader calls. "
            "It uses recorded timings even for cached readers, excludes queue time and model loading, and is not a serving benchmark. "
            "A resumed run may mix timings from different sessions. Compare same hardware and disclose session differences.", "",
            "| Reader prompt | Evidence group | Method | Ceiling | Rows | Median evidence tokens | Median sequential seconds |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in statistics:
        if row["cap"] in {0, 256}:
            text.append(f"| {row['prompt']} | {row['stratum']} | {row['method']} | {row['cap'] or 'full'} | {row['rows']} | {row['median_evidence_tokens']} | {row['median_sequential_seconds'] or 'n/a'} |")
    text += ["", "`control_detector.tsv` evaluates the pair/no-pair decision against the authored fictional states. "
             "Invalid output is not a correct decision. `mechanical_summary.tsv` distinguishes exact designated source-unit coverage "
             "from literal citation-ID checks. LLMLingua units may contain partial text, so exact anchor coverage is not assigned to that arm.", ""]
    temp = target/"DIAGNOSTICS.tmp"
    temp.write_text("\n".join(text), encoding="utf-8")
    os.replace(temp, target/"DIAGNOSTICS.md")
