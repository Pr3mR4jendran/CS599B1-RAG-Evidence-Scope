"""Run a frozen follow-up phase on one GPU, with resumable per-call logs."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from evaluation.diagnostics import write_diagnostics
from experiments.experiment import request_key
from experiments.learned import (
    LINGUA_MODEL, LINGUA_REV, TRANSFER_MODEL, TRANSFER_REV, WHEEL, LearnedCompressor,
    lingua_snapshot, transfer_snapshot,
)
from experiments.methods import (
    CAP, MAX_NEW, DETECTORS, DETECTOR_FOR, MMR_RELEVANCE, PROMPTS, arms,
    detector_input, parse_detection, reader_messages, select,
)
from experiments.prepare import CASES, ROOT, TOKENIZER_SHA, read_jsonl
from experiments.reader import MODEL, REVISION, checkpoint
from experiments.scaleup import (
    Engine, append_record, atomic_json, atomic_jsonl, export_subset, fingerprint, recover_jsonl,
)

PHASES = ("poster", "learned-poster", "final", "learned-final", "transfer")


def checked_data():
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    if sha256(CASES.read_bytes()).hexdigest() != manifest["cases_sha256"]:
        raise ValueError("Frozen case data differs from its manifest")
    return read_jsonl(CASES), manifest


def phase_cases(cases, data, phase):
    if phase == "transfer":
        return [c for c in cases if c["id"] in set(data["transfer_rows"])]
    return [c for c in cases if c["cohort"] == phase.removeprefix("learned-")]


def plan_counts(cases, data):
    for phase in PHASES:
        group = phase_cases(cases, data, phase)
        grid = [arm for case in group for arm in arms(case, phase)]
        detector = 2 * len(group) if phase in {"poster", "final"} else 0
        print(f"{phase}: {len(group)} cases | {len(grid)} reader rows | "
              f"at most {detector} detector calls, before request reuse")


def strict_index(rows, key, label):
    index = {r[key]: r for r in rows}
    if len(rows) != len(index):
        raise ValueError(f"Duplicate keys in {label}")
    return index


def file_hashes():
    return fingerprint(WHEEL)


def transfer_plan(source, current):
    meta = json.loads((source / "run_manifest.json").read_text(encoding="utf-8"))
    complete = json.loads((source / "complete.json").read_text(encoding="utf-8"))
    path = source / "plan.jsonl"
    digest = sha256(path.read_bytes()).hexdigest()
    if (meta["phase"] != "final" or complete["status"] != "complete" or digest != complete["plan_sha256"]
            or meta["files"] != current["files"] or meta["reader_revision"] != REVISION):
        raise ValueError("Transfer requires the completed Qwen final plan from this exact bundle")
    return strict_index(read_jsonl(path), "id", "transfer source plan"), digest


def write_review(target, name, rows, responses, cases_sha):
    if rows:
        export_subset(target, name, rows, list(responses.values()), cases_sha)


def export_reviews(target, phase, plan, responses, cases_sha):
    for prompt in PROMPTS:
        selected = [r for r in plan if r["prompt_version"] == prompt]
        write_review(target, f"review_{prompt}", selected, responses, cases_sha)
    matched_prompt = {r["selection_key"] for r in plan if r["prompt_version"] == "general"}
    if matched_prompt:
        for prompt in PROMPTS:
            selected = [r for r in plan if r["prompt_version"] == prompt and r["selection_key"] in matched_prompt]
            write_review(target, f"review_prompt_{prompt}", selected, responses, cases_sha)
    policies = {
        "poster": {"mmr", "guarded_pairs"},
        "learned-poster": {"llmlingua2"},
        "final": {"full", "relevance", "mmr", "guarded_pairs"},
        "learned-final": {"llmlingua2"},
        "transfer": {"full", "relevance", "mmr", "guarded_pairs"},
    }
    # This focus is chosen before any answer. The complete panels remain available.
    priority = [r for r in plan if r["stratum"] == "clean_ambiguity" and r["comparison_cap"] in {0, CAP}
                and r["prompt_version"] == "scoped" and r["method"] in policies[phase]]
    write_review(target, "review_priority", priority, responses, cases_sha)


def process_run(target, phase, cases, signature, count, engine_factory, learned_factory, reused_plan=None):
    """Create a deterministic plan and log actual calls separately from replay cost."""
    begun = perf_counter()
    job = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    session_path = target / f"session-{job}.json"
    session = {"status": "running", "job": job, "phase": phase,
               "started_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(session_path, session)
    engine = None
    compressor = None
    cached = strict_index(recover_jsonl(target/"model_calls.jsonl"), "key", "model calls")
    selections = strict_index(recover_jsonl(target/"selections.jsonl"), "selection_key", "selections")
    detections = strict_index(recover_jsonl(target/"detectors.jsonl"), "id", "detectors")
    try:
        with ExitStack() as stack:
            def stream(name):
                return stack.enter_context((target/name).open("a", encoding="utf-8", newline="\n"))

            calls_file, selections_file, detector_file = map(stream, ("model_calls.jsonl", "selections.jsonl", "detectors.jsonl"))

            def call(messages, purpose):
                nonlocal engine
                key = request_key(messages, MAX_NEW)
                if key in cached:
                    if cached[key]["purpose"] != purpose:
                        raise ValueError("A persisted request has an unexpected purpose")
                    return cached[key], True
                if engine is None:
                    engine = engine_factory()
                    session["engine"] = engine.metadata
                    atomic_json(session_path, session)
                start = perf_counter()
                item = dict(engine.generate(messages, MAX_NEW), key=key, purpose=purpose, cap=MAX_NEW,
                            call_seconds=round(perf_counter()-start, 6))
                append_record(calls_file, item)
                cached[key] = item
                return item, False

            def detector(case, vm):
                key = f"{case['id']}:{vm}"
                if key not in detections:
                    start = perf_counter()
                    allowed, messages = detector_input(case, count, vm)
                    prep_s = perf_counter() - start
                    response, reused = call(messages, "detector_" + vm)
                    start = perf_counter()
                    parsed = parse_detection(response["response"], allowed, vm, response["hit_output_cap"])
                    prep_s += perf_counter() - start
                    detections[key] = dict(id=key, case_id=case["id"], version=vm, candidate_ids=allowed,
                                           request_key=response["key"], request_reused=reused, parsed=parsed,
                                           raw_output=response["response"], preparation_seconds=round(prep_s, 6))
                    append_record(detector_file, detections[key])
                return detections[key]

            def selection(case, method, cap):
                nonlocal compressor
                key = f"{case['id']}:{method}:{cap}"
                if key in selections:
                    return selections[key]
                det = detector(case, DETECTOR_FOR[method]) if method in DETECTOR_FOR else None
                if method == "llmlingua2" and compressor is None:
                    start = perf_counter()
                    compressor = learned_factory()
                    session["compressor_load_seconds"] = round(perf_counter()-start, 3)
                    atomic_json(session_path, session)
                start = perf_counter()
                row = select(case, method, cap, count, decision=det["parsed"] if det else None, learned=compressor)
                row.update(selection_key=key, selection_seconds=round(perf_counter()-start, 6),
                           detector_id=det["id"] if det else None)
                append_record(selections_file, row)
                selections[key] = row
                return row

            plan = []
            for i, case in enumerate(cases, 1):
                for prompt, method, cap in arms(case, phase):
                    row_id = f"{case['id']}:{prompt}:{method}:{cap}"
                    if reused_plan is None:
                        row = selection(case, method, cap)
                    else:
                        # Reader swap uses the exact rendered Qwen evidence. No detector rerun.
                        row = dict(reused_plan[row_id], detector_id=None, selection_seconds=None)
                    plan.append(dict(row, id=row_id, prompt_version=prompt))
                if i == 1 or i % 5 == 0 or i == len(cases):
                    print(f"CONTEXTS {i}/{len(cases)} cases prepared", flush=True)
            plan_path = target/"plan.jsonl"
            atomic_jsonl(plan_path, plan)
            plan_sha = sha256(plan_path.read_bytes()).hexdigest()
            atomic_json(target/"plan_meta.json", dict(cases_sha256=signature["cases_sha256"],
                                                       planned_rows=len(plan), ready_rows=len(plan)))
            responses = strict_index(recover_jsonl(target/"responses.jsonl"), "id", "responses")
            if not responses.keys() <= {row["id"] for row in plan} or any(
                r["plan_sha256"] != plan_sha or r["key"] not in cached for r in responses.values()
            ):
                raise ValueError("Persisted responses do not match this plan and cache")
            output = stream("responses.jsonl")
            for i, row in enumerate(plan, 1):
                if row["id"] not in responses:
                    messages = reader_messages(row["question"], row["evidence"], row["prompt_version"])
                    result, reused = call(messages, "reader")
                    item = dict(result, id=row["id"], request_reused=reused, plan_sha256=plan_sha)
                    append_record(output, item)
                    responses[row["id"]] = item
                if i == 1 or i % 20 == 0 or i == len(plan):
                    progress = dict(phase=phase, completed_rows=len(responses), ready_rows=len(plan),
                                    unique_model_calls=len(cached), wall_seconds=round(perf_counter()-begun,2), job=job)
                    atomic_json(target/"progress.json", progress)
                    print(f"RESPONSES {len(responses)}/{len(plan)}", flush=True)
        export_reviews(target, phase, plan, responses, signature["cases_sha256"])
        write_diagnostics(target, cases, plan, responses, detections, cached)
        calls = Counter(r["purpose"] for r in cached.values())
        complete = dict(status="complete", phase=phase, cases=len(cases), planned_rows=len(plan),
                        completed_rows=len(responses), plan_sha256=plan_sha, unique_model_calls=len(cached),
                        unique_calls_by_purpose=dict(calls), current_session_wall_seconds=round(perf_counter()-begun,2),
                        capped_response_rows=sum(r["hit_output_cap"] for r in responses.values()),
                        blank_response_rows=sum(not r["response"].strip() for r in responses.values()),
                        semantic_scores="pending review")
        if engine is not None:
            session["peak_allocated_gib"] = engine.peak()
        session.update(status="complete", wall_seconds=complete["current_session_wall_seconds"])
        atomic_json(session_path, session)
        atomic_json(target/"complete.json", complete)
        print(f"FOLLOWUP_OK {phase}: {len(responses)}/{len(plan)} reader rows, {len(cached)} unique model calls", flush=True)
        return complete
    except BaseException as exc:
        session.update(status="interrupted_or_failed", error=f"{type(exc).__name__}: {exc}",
                       wall_seconds=round(perf_counter()-begun,2))
        atomic_json(session_path, session)
        raise


def run(args):
    import fcntl
    from tokenizers import Tokenizer

    cases, data = checked_data()
    selected = phase_cases(cases, data, args.phase)
    target = args.run.resolve()
    target.mkdir(parents=True, exist_ok=True)
    with (target/".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another job is already writing this run directory") from exc
        signature = dict(files=file_hashes(), phase=args.phase, cases_sha256=data["cases_sha256"],
                         case_ids=[c["id"] for c in selected],
                         reader=TRANSFER_MODEL if args.phase == "transfer" else MODEL,
                         reader_revision=TRANSFER_REV if args.phase == "transfer" else REVISION,
                         compressor={"model": LINGUA_MODEL, "revision": LINGUA_REV} if args.phase.startswith("learned-") else None,
                         qwen_tokenizer_sha256=TOKENIZER_SHA, cap=CAP, max_new_tokens=MAX_NEW,
                         mmr_relevance=MMR_RELEVANCE, reader_prompts=PROMPTS, detector_prompts=DETECTORS,
                         software={name: version(name) for name in ("torch", "transformers", "tokenizers")})
        reused_plan = None
        if args.phase == "transfer":
            if args.source_run is None:
                raise ValueError("Transfer requires --source-run pointing to the successful final run")
            reused_plan, digest = transfer_plan(args.source_run, signature)
            signature["source_plan_sha256"] = digest
        manifest = target/"run_manifest.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError("Run inputs or versions changed. Use a new run directory")
        if (target/"complete.json").exists():
            print(f"FOLLOWUP_ALREADY_COMPLETE {target}", flush=True)
            return
        atomic_json(manifest, signature)
        qwen = checkpoint(online=False)
        reader_snapshot = transfer_snapshot() if args.phase == "transfer" else qwen
        encoder = Tokenizer.from_file(str(qwen/"tokenizer.json"))

        @lru_cache(maxsize=18000)
        def count(text):
            return len(encoder.encode(text, add_special_tokens=False).ids)

        lingua_path = lingua_snapshot() if args.phase.startswith("learned-") else None
        process_run(target, args.phase, selected, signature, count, lambda: Engine(reader_snapshot),
                    lambda: LearnedCompressor(lingua_path), reused_plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=PHASES)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--plan-counts", action="store_true")
    args = parser.parse_args()
    if args.plan_counts:
        plan_counts(*checked_data())
    else:
        if not args.phase or args.run is None:
            parser.error("phase and --run are required")
        run(args)
