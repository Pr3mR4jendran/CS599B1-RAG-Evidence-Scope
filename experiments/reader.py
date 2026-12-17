"""Prefetch the pinned Qwen checkpoint and run the development pilot on one GPU."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from experiments.prepare import TOKENIZER_SHA, read_jsonl

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
MODEL_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "model.safetensors.index.json", "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors",
    "vocab.json", "merges.txt",
)
SYSTEM = (
    "Answer from the supplied passages only. If different interpretations of the question "
    "have support, state the answers separately with their identifying details. If passages "
    "disagree about the same entity, time, and fact without a resolution, explain the "
    "disagreement and give the competing claims. Respect explicit corrections and do not "
    "treat unrelated material as evidence. If the passages are insufficient, say what is "
    "missing. Cite the passage IDs in brackets. Answer concisely."
)


def messages(question, evidence):
    # Only question and evidence are used. Gold roles, targets and method
    # labels are kept outside the reader prompt.
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nPassages:\n{evidence or '(none)'}"},
    ]


def checkpoint(online):
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(
        repo_id=MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES),
        local_files_only=not online, max_workers=2,
    ))
    for name in MODEL_FILES:
        if not (path / name).is_file() or not (path / name).stat().st_size:
            raise RuntimeError(f"Incomplete model snapshot ({name}). Run python -m experiments.learned reader to refresh the cache.")
    if sha256((path / "tokenizer.json").read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise RuntimeError("Checkpoint tokenizer does not match the pinned tokenizer.")
    return path


def prefetch():
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    print(f"Python={sys.version.split()[0]} torch={torch.__version__} "
          f"transformers={transformers.__version__} jinja2={version('jinja2')}", flush=True)
    AutoConfig.for_model("qwen3")  # Fail early if the environment predates Qwen3 support.
    path = checkpoint(online=True)
    AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    tokenizer.apply_chat_template(messages("What is supported?", ""), tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False)
    print(f"PREFETCH_OK {MODEL}@{REVISION} {path}", flush=True)


def generate(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("This runner requires exactly one visible CUDA device.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The assigned GPU does not support bfloat16.")
    plan_sha = sha256(args.plan.read_bytes()).hexdigest()
    rows = [row for row in read_jsonl(args.plan) if row["status"] == "ready"]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise RuntimeError("No ready rows in the plan")
    meta_path = args.output.with_suffix(".meta.json")
    if args.output.exists() or meta_path.exists():
        raise FileExistsError("Use a new output filename so existing results stay intact.")
    path = checkpoint(online=False)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    meta = {
        "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(), "plan_sha256": plan_sha, "model": MODEL,
        "model_revision": REVISION, "reader_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "gpu": props.name, "gpu_memory_gib": round(props.total_memory / 2**30, 2),
        "dtype": "bfloat16", "attention": "sdpa", "thinking": False, "decoding": "greedy",
        "max_new_tokens": args.max_new_tokens, "batch_size": 1, "ready_requested": len(rows),
        "limit": args.limit, "system_prompt": SYSTEM,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device).eval()
    torch.cuda.synchronize()
    meta["load_seconds"] = round(perf_counter() - started, 3)
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    eos_set = {eos} if isinstance(eos, int) else set(eos or [])
    generation = GenerationConfig(
        do_sample=False, max_new_tokens=args.max_new_tokens, eos_token_id=eos,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(eos_set),
        use_cache=True,
    )
    with args.output.open("x", encoding="utf-8", newline="\n") as handle, torch.inference_mode():
        for i, row in enumerate(rows, 1):
            prompt = tokenizer.apply_chat_template(
                messages(row["question"], row["evidence"]), tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
            input_tokens = inputs.input_ids.shape[-1]
            torch.cuda.synchronize()
            t0 = perf_counter()
            out = model.generate(**inputs, generation_config=generation)
            torch.cuda.synchronize()
            seconds = perf_counter() - t0
            new_ids = out[0, input_tokens:].tolist()
            result = {
                "id": row["id"], "plan_sha256": plan_sha, "input_tokens": input_tokens,
                "output_tokens": len(new_ids), "generate_seconds": round(seconds, 4),
                "hit_output_cap": len(new_ids) == args.max_new_tokens and new_ids[-1] not in eos_set,
                "response": tokenizer.decode(new_ids, skip_special_tokens=True).strip(),
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if i == 1 or i % 8 == 0 or i == len(rows):
                print(f"Generated {i}/{len(rows)} reader responses", flush=True)
    meta.update(status="complete", completed_rows=len(rows),
                wall_seconds=round(perf_counter() - started, 3),
                peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"READER_OK {len(rows)} responses -> {args.output}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("prefetch")
    sub.add_parser("cached-path")
    run = sub.add_parser("generate")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--max-new-tokens", type=int, default=160)
    args = cli.parse_args()
    if args.command == "prefetch":
        prefetch()
    elif args.command == "cached-path":
        print(checkpoint(online=False))
    else:
        if args.max_new_tokens <= 0 or (args.limit is not None and args.limit <= 0):
            cli.error("Token cap and optional limit must be positive")
        generate(args)


if __name__ == "__main__":
    main()
