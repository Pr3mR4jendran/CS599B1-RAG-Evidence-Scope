"""Match completed runs to the released judgments by exact text digests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from common import DATA, ROOT, RUNS, digest, index, labels, table
from experiments.prepare import read_jsonl

REF = re.compile(r"\bD\d+\.S\d+\b")


def collect(source):
    audit, contexts, answers = labels()
    context_ids = {(r["case_id"], r["evidence_sha256"]): k for k, r in contexts.items()}
    answer_ids = {(r["context_id"], r["prompt"], r["model"], r["response_sha256"], r["capped"]): k
                  for k, r in answers.items()}
    if len(context_ids) != len(contexts) or len(answer_ids) != len(answers):
        raise ValueError("A single context or response maps to multiple labels")
    fingerprint = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))["cases_sha256"]
    unmatched = []
    observations = []
    for name in RUNS:
        folder = source / name
        meta = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        done = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
        plan_hash = sha256((folder / "plan.jsonl").read_bytes()).hexdigest()
        if (done["status"] != "complete" or done["plan_sha256"] != plan_hash
                or meta["cases_sha256"] != fingerprint or meta["phase"] + "-v1" != name):
            raise ValueError(f"Incomplete run or different study inputs in {name}")
        plan = index(read_jsonl(folder / "plan.jsonl"), "id")
        outputs = index(read_jsonl(folder / "responses.jsonl"), "id")
        detectors = index(read_jsonl(folder / "detectors.jsonl"), "id")
        calls = index(read_jsonl(folder / "model_calls.jsonl"), "key")
        if set(plan) != set(outputs) or len(plan) != done["completed_rows"]:
            raise ValueError(f"Plan and response counts differ in {name}")
        for key, r in plan.items():
            uid, prompt = r["case_id"], r["prompt_version"]
            output = outputs[key]
            if output["plan_sha256"] != plan_hash:
                raise ValueError(f"Response associated with wrong plan in {name}: {key}")
            raw, cap = output["response"], output["hit_output_cap"]
            absent = sorted(set(REF.findall(raw)) - set(r["selected"]))
            ctx, ans = "", ""
            if audit.get(uid, {}).get("decision", "include") == "include":
                ctx = context_ids.get((uid, digest(r["evidence"])), "")
                ans = answer_ids.get((ctx, prompt, meta["reader"], digest(raw), str(cap)), "")
                if not ctx or not ans:
                    unmatched.append(f"{name} {key} ({'answer' if ctx else 'context'})")
            detector, token_count, detector_s = "", 0, 0.0
            if r["detector_id"]:
                det = detectors[r["detector_id"]]
                detector = det["parsed"]["kind"]
                if r["binding"]:
                    call = calls[det["request_key"]]
                    detector_s = det["preparation_seconds"] + call["call_seconds"]
                    token_count = call["input_tokens"] + call["output_tokens"]
            observations.append(dict(
                run=name, case_id=uid, prompt=prompt, method=r["method"], cap=r["comparison_cap"],
                context_id=ctx, answer_id=ans, action=r["selection_note"], detector=detector,
                selected_n=len(r["selected"]), selected_ids=" ".join(r["selected"]),
                proposed_ids=" ".join(r["proposed_ids"]), added_scope_leads=" ".join(r["added_scope_leads"]),
                learned_trials=len((r["learned"] or {}).get("attempts", [])),
                full_tokens=r["full_tokens"], binding=int(r["binding"]),
                evidence_tokens=r["evidence_tokens"], reader_in=output["input_tokens"],
                reader_out=output["output_tokens"], detector_tokens=token_count,
                selection_s=r["selection_seconds"], detector_s=detector_s,
                reader_s=output["call_seconds"], generation_s=output["generate_seconds"],
                capped=int(cap), absent_passage_ids=" ".join(absent)))
    if unmatched:
        raise ValueError(f"{len(unmatched)} changed contexts or answers require fresh review. "
                         f"First differences: {unmatched[:10]}")
    return observations


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=ROOT / "runs")
    cli.add_argument("--out", type=Path, default=ROOT / "replay/observations.tsv")
    args = cli.parse_args()
    observations = collect(args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table(args.out, observations)
    print(f"Matched {len(observations)} run rows. Wrote {args.out}")
