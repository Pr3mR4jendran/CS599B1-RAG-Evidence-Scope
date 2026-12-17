"""One-GPU, offline, resumable development experiment."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
from functools import lru_cache
from time import perf_counter

from evaluation import review
from experiments.experiment import (
    ORIGINAL, SCOPED, DETECTOR, detector_request, parse_pair, reader_request, request_key, rows_for,
)
from experiments.prepare import CASES, ROOT, read_jsonl, write_jsonl
from experiments.reader import MODEL, REVISION, checkpoint


def atomic_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def recover_jsonl(path):
    """Preserve good flushed records, salvaging only an unfinished final line."""
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    result, valid_length = [], 0
    for i, line in enumerate(lines):
        try:
            item = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i != len(lines)-1 or line.endswith(b"\n"):
                raise ValueError(f"Corrupt non-final record in {path}")
            path.with_name(path.name + ".partial-tail").write_bytes(line)
            with path.open("r+b") as f:
                f.truncate(valid_length)
            break
        result.append(item)
        valid_length += len(line)
    if result and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("ab") as f:
            f.write(b"\n")
    return result


def append_record(handle, item):
    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def atomic_jsonl(path, rows):
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing plan differs: {path}")
        return
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def fingerprint(*extra_files):
    """Check the code and inputs before resuming or transferring a run."""
    files = [CASES, ROOT / "data/manifest.json", *extra_files]
    for folder in ("experiments", "evaluation"):
        files.extend(sorted((ROOT / folder).rglob("*.py")))
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}


def export_subset(run, name, rows, responses, cases_sha):
    published = run / name
    if (published / ".export_complete").exists():
        return  # Preserve labels on a resumed/completed run.
    if published.exists():
        raise ValueError(f"Unexpected incomplete published export: {published}")
    out = Path(tempfile.mkdtemp(prefix=name + ".staging-", dir=run))
    planfile = out / "plan.jsonl"
    atomic_jsonl(planfile, rows)
    digest = sha256(planfile.read_bytes()).hexdigest()
    byid = {r["id"]: r for r in responses}
    exported = [dict(byid[row["id"]], plan_sha256=digest) for row in rows if row["id"] in byid]
    responsefile = out / "responses.jsonl"
    if not responsefile.exists():
        write_jsonl(responsefile, exported)
    atomic_json(out/"plan_meta.json", {"cases_sha256": cases_sha, "planned_rows": len(rows),
                                     "ready_rows": sum(r["status"] == "ready" for r in rows)})
    review.export(out, ROOT/"data/cases.jsonl")
    (out/".export_complete").write_text("complete\n", encoding="utf-8")
    os.replace(out, published)


def run(args):
    import fcntl
    from tokenizers import Tokenizer
    from experiments.prepare import TOKENIZER_SHA

    target = args.run.resolve()
    target.mkdir(parents=True, exist_ok=True)
    lock_handle = (target/".run.lock").open("a")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another process is already writing this run directory")
    signature = {"files": fingerprint(), "model": MODEL, "revision": REVISION, "reader_cap": 384,
                 "detector_cap": 384, "prompts": {"original": ORIGINAL, "scoped": SCOPED, "detector": DETECTOR}}
    manifestfile = target/"run_manifest.json"
    if manifestfile.exists():
        if json.loads(manifestfile.read_text(encoding="utf-8")) != signature:
            raise ValueError("Code/data/settings changed. Use a new run directory.")
    else:
        atomic_json(manifestfile, signature)
    if (target/"complete.json").exists():
        print(f"SCALEUP_ALREADY_COMPLETE {target}", flush=True)
        lock_handle.close()
        return
    snapshot = checkpoint(online=False)
    if sha256((snapshot/"tokenizer.json").read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    fast = Tokenizer.from_file(str(snapshot/"tokenizer.json"))
    @lru_cache(maxsize=20000)
    def count(s):
        return len(fast.encode(s, add_special_tokens=False).ids)

    cases = read_jsonl(ROOT/"data/cases.jsonl")
    cases_sha = sha256((ROOT/"data/cases.jsonl").read_bytes()).hexdigest()
    selection = json.loads((ROOT/"data/manifest.json").read_text(encoding="utf-8"))
    if selection["cases_sha256"] != cases_sha:
        raise ValueError("Data manifest does not match cases")
    requestfile = target/"model_calls.jsonl"
    requests = recover_jsonl(requestfile)
    cached = {r["key"]: r for r in requests}
    if len(cached) != len(requests):
        raise ValueError("Duplicate model request IDs")
    detectorfile = target/"detectors.jsonl"
    detectors = recover_jsonl(detectorfile)
    bycase = {r["case_id"]: r for r in detectors}
    if len(bycase) != len(detectors) or not set(bycase) <= {c["id"] for c in cases}:
        raise ValueError("Invalid detector cache")
    engine = None
    session = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(), "resumed_calls": len(requests),
        "cases_sha256": cases_sha,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    sessionfile = target / f"session-{stamp}.json"
    atomic_json(sessionfile, session)
    started = perf_counter()
    callsfile = requestfile.open("a", encoding="utf-8", newline="\n")

    def call(messages, cap, purpose):
        nonlocal engine
        key = request_key(messages, cap)
        if key in cached:
            return cached[key], True
        if engine is None:
            engine = Engine(snapshot)
            session.update(engine.metadata)
            atomic_json(sessionfile, session)
        result = dict(engine.generate(messages, cap), key=key, purpose=purpose, cap=cap)
        append_record(callsfile, result)
        cached[key] = result
        if len(cached) % 25 == 0:
            print(f"MODEL_CALLS {len(cached)} unique persisted", flush=True)
        return result, False

    try:
        with detectorfile.open("a", encoding="utf-8", newline="\n") as df:
            for i, case in enumerate(cases, 1):
                if case["id"] not in bycase:
                    allowed, msg = detector_request(case, count)
                    result, reused = call(msg, 384, "pair_detection")
                    parsed = parse_pair(result["response"], allowed)
                    if result["hit_output_cap"]:
                        parsed = {"valid": False, "reason": "detector_output_capped", "required": []}
                    item = {
                        "case_id": case["id"], "candidate_ids": allowed,
                        "candidate_evidence_tokens": count("\n".join(
                            f"[{u['id']}] {u['text']}" for u in case["units"] if u["id"] in allowed)),
                        "request_key": result["key"], "request_reused": reused,
                        "parsed": parsed, "raw_output": result["response"],
                    }
                    append_record(df, item)
                    bycase[case["id"]] = item
                if i == 1 or i % 20 == 0 or i == len(cases):
                    print(f"DETECTORS {i}/{len(cases)} processed", flush=True)
        plan = [r for c in cases for r in rows_for(c, bycase[c["id"]]["parsed"], count)]
        planfile = target/"plan.jsonl"
        atomic_jsonl(planfile, plan)
        plan_sha = sha256(planfile.read_bytes()).hexdigest()
        atomic_json(target/"plan_meta.json", {"cases_sha256": cases_sha,
                                            "planned_rows": len(plan),
                                            "ready_rows": sum(r["status"] == "ready" for r in plan)})
        responsefile = target/"responses.jsonl"
        responses = recover_jsonl(responsefile)
        completed = {r["id"]: r for r in responses}
        ready = [r for r in plan if r["status"] == "ready"]
        if len(completed) != len(responses) or not completed.keys() <= {r["id"] for r in ready}:
            raise ValueError("Invalid response cache")
        if any(r["plan_sha256"] != plan_sha for r in responses):
            raise ValueError("Cached responses have another plan hash")
        if any(r["key"] not in cached for r in responses):
            raise ValueError("A response is missing its corresponding persisted model call")
        with responsefile.open("a", encoding="utf-8", newline="\n") as rf:
            for i, row in enumerate(ready, 1):
                if row["id"] not in completed:
                    result, reused = call(reader_request(row), 384, "reader")
                    item = dict(result, id=row["id"], plan_sha256=plan_sha, request_reused=reused,
                                charged_generate_seconds=0.0 if reused else result["generate_seconds"])
                    append_record(rf, item)
                    responses.append(item)
                    completed[row["id"]] = item
                if i == 1 or i % 50 == 0 or i == len(ready):
                    print(f"RESPONSES {i}/{len(ready)} processed", flush=True)
                    atomic_json(target/"progress.json", {
                        "processed_in_order": i, "ready": len(ready), "unique_calls": len(cached),
                        "pid": os.getpid(), "elapsed_session_s": round(perf_counter()-started, 1),
                    })
        for prompt in ("original", "scoped"):
            rows = [r for r in plan if r["prompt_version"] == prompt]
            export_subset(target, f"review_{prompt}", rows, responses, cases_sha)
        panel_families = set(selection["manual_review_panel"])
        panel = [r for r in plan if r["family"] in panel_families and r["stratum"] == "clean_ambiguity"
                 and r["prompt_version"] == "scoped" and
                 (r["method"] == "full" or r["comparison_cap"] == 256)]
        export_subset(target, "review_panel", panel, responses, cases_sha)
        diagnostic = {
            "status": "complete", "planned_rows": len(plan), "ready_rows": len(ready),
            "infeasible_rows": len(plan)-len(ready), "completed_rows": len(responses),
            "unique_model_calls": len(cached),
            "unique_call_seconds": round(sum(r["generate_seconds"] for r in cached.values()), 2),
            "unique_calls_by_purpose": dict(Counter(r["purpose"] for r in cached.values())),
            "unique_seconds_by_purpose": {
                purpose: round(sum(r["generate_seconds"] for r in cached.values() if r["purpose"] == purpose), 2)
                for purpose in ("pair_detection", "reader")
            },
            "unique_input_tokens_by_purpose": {
                purpose: sum(r["input_tokens"] for r in cached.values() if r["purpose"] == purpose)
                for purpose in ("pair_detection", "reader")
            },
            "unique_output_tokens_by_purpose": {
                purpose: sum(r["output_tokens"] for r in cached.values() if r["purpose"] == purpose)
                for purpose in ("pair_detection", "reader")
            },
            "reader_cap_hit_rows": sum(r["hit_output_cap"] for r in responses),
            "detector_parse_reasons": dict(Counter(v["parsed"]["reason"] for v in bycase.values())),
            "selection_notes": dict(Counter(r["selection_note"] or "standard" for r in plan)),
            "panel_rows": len(panel), "human_semantic_scores": "not computed",
        }
        atomic_json(target/"complete.json", diagnostic)
        session.update(status="complete", wall_seconds=round(perf_counter()-started, 2),
                       unique_calls_now=len(cached))
        if engine is not None:
            session["peak_allocated_gib"] = engine.peak()
        atomic_json(sessionfile, session)
        print(f"SCALEUP_OK {len(responses)} responses; {len(cached)} unique calls -> {target}", flush=True)
    except BaseException as exc:
        session.update(status="interrupted_or_failed", error=f"{type(exc).__name__}: {exc}",
                       elapsed_s=round(perf_counter()-started, 2))
        atomic_json(sessionfile, session)
        raise
    finally:
        callsfile.close()
        lock_handle.close()


class Engine:
    def __init__(self, snapshot):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("This runner requires exactly one visible CUDA device.")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16-capable GPU is required")
        t0 = perf_counter()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to("cuda:0").eval()
        torch.cuda.synchronize()
        self.metadata = {
            "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "visible_cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "load_seconds": round(perf_counter()-t0, 3), "dtype": "bfloat16",
            "decoding": "greedy", "thinking": False, "batch_size": 1,
        }
        print("ENGINE_READY " + json.dumps(self.metadata), flush=True)

    def generate(self, messages, cap):
        from transformers import GenerationConfig
        torch = self.torch
        text = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        n = inputs.input_ids.shape[-1]
        if n + cap > self.model.config.max_position_embeddings:
            raise ValueError("Prompt exceeds the checkpoint's native context window")
        eos = self.model.generation_config.eos_token_id or self.tokenizer.eos_token_id
        eos_set = {eos} if isinstance(eos, int) else set(eos)
        config = GenerationConfig(
            do_sample=False, temperature=1.0, top_p=1.0, top_k=50,
            max_new_tokens=cap, use_cache=True, eos_token_id=eos,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        torch.cuda.synchronize()
        t0 = perf_counter()
        with torch.inference_mode():
            result = self.model.generate(**inputs, generation_config=config)
        torch.cuda.synchronize()
        duration = perf_counter()-t0
        ids = result[0, n:].tolist()
        return {
            "response": self.tokenizer.decode(ids, skip_special_tokens=True).strip(),
            "input_tokens": n, "output_tokens": len(ids), "generate_seconds": round(duration, 4),
            "hit_output_cap": len(ids) == cap and bool(ids) and ids[-1] not in eos_set,
        }

    def peak(self):
        return round(self.torch.cuda.max_memory_allocated()/2**30, 3)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=ROOT/"runs/scaleup-v1")
    run(cli.parse_args())
