"""Released LLMLingua-2 with source IDs restored and a Qwen evidence ceiling."""
from hashlib import sha256
from pathlib import Path
import sys

from experiments.prepare import ROOT

LINGUA_MODEL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
LINGUA_REV = "5f0c82792b7ea14c6484e015b6a072009496b7f2"
LINGUA_FILES = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
                "tokenizer_config.json", "vocab.txt")
WHEEL = ROOT / "vendor/llmlingua-0.2.2-py3-none-any.whl"
WHEEL_SHA = "da55137efe0db78063b3395396efe8a0dcfe4ae5a09aea0d503c34b7bf1d800c"
TRANSFER_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
TRANSFER_REV = "c170c708c41dac9275d15a8fff4eca08d52bab71"
TRANSFER_FILES = ("config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json",
                  "tokenizer_config.json", "model.safetensors.index.json", "model-00001-of-00003.safetensors",
                  "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors")


def snapshot(repo, rev, files, online=False):
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=repo, revision=rev, allow_patterns=list(files),
                                  local_files_only=not online, max_workers=2))
    for name in files:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise RuntimeError(f"Incomplete pinned snapshot for {repo}: {name}. Repeat the model download step in the README.")
    return path


def lingua_snapshot(online=False):
    return snapshot(LINGUA_MODEL, LINGUA_REV, LINGUA_FILES, online)


def transfer_snapshot(online=False):
    return snapshot(TRANSFER_MODEL, TRANSFER_REV, TRANSFER_FILES, online)


def budget_lingua(compress, units, budget, count):
    """Fit native compressed segments without truncating source IDs or text."""
    full = count("\n".join(f"[{u['id']}] {u['text']}" for u in units))
    # The released package's input is per source unit, in source order. Its
    # internal rate uses another tokenizer. Check the actual reader tokenizer.
    lower, upper = 0.0, 1.0
    rate = min(0.95, budget / full)
    best = None
    attempts = []
    target = max(1, int(budget * 0.96))
    for _ in range(7):
        output = compress([u["text"] for u in units], rate=rate,
                          use_context_level_filter=False, use_token_level_filter=True)
        segments = output["compressed_prompt_list"]
        if len(segments) != len(units) or any(not isinstance(s, str) for s in segments):
            raise ValueError("LLMLingua-2 lost source-unit alignment")
        spans = [(u["id"], s.strip()) for u, s in zip(units, segments) if s.strip()]
        rendered = "\n".join(f"[{uid}] {text}" for uid, text in spans)
        tokens = count(rendered)
        attempts.append(dict(rate=round(rate, 8), qwen_tokens=tokens))
        if tokens <= budget:
            if tokens and (best is None or tokens > best[0]):
                best = (tokens, rate, spans, rendered)
            if tokens >= target:
                break
            lower = rate
        else:
            upper = rate
        rate = (lower + upper) / 2
    if best is None:
        # At a very small rate, the percentile filter may still retain several
        # tied words. Explicitly log the empty outcome rather than change arms.
        return set(), "", dict(rate=None, attempts=attempts, fitting_tokens=0)
    tokens, rate, spans, rendered = best
    return {uid for uid, _ in spans}, rendered, dict(rate=round(rate, 8), attempts=attempts, fitting_tokens=tokens)


class LearnedCompressor:
    def __init__(self, path, device="cuda:0"):
        if sha256(WHEEL.read_bytes()).hexdigest() != WHEEL_SHA:
            raise ValueError("Unexpected LLMLingua 0.2.2 wheel")
        sys.path.insert(0, str(WHEEL))
        from llmlingua import PromptCompressor

        self.model = PromptCompressor(model_name=str(path), device_map=device, use_llmlingua2=True,
                                      model_config={"trust_remote_code": False, "local_files_only": True},
                                      llmlingua2_config={"max_batch_size": 12})

    def compress(self, units, budget, count):
        return budget_lingua(self.model.compress_prompt, units, budget, count)


def prefetch(kind):
    if kind == "learned":
        import tiktoken
        tiktoken.get_encoding("cl100k_base")  # The released package initializes this tokenizer.
        path = lingua_snapshot(online=True)
        comp = LearnedCompressor(path, "cpu")
        # Exercise the actual released API and tokenizer cache before running inference.
        result = comp.model.compress_prompt(["The record for cabinet A gives 43 percent.",
                                             "An audit withdraws the second value."], rate=0.6,
                                            use_context_level_filter=False, use_token_level_filter=True)
        if len(result["compressed_prompt_list"]) != 2:
            raise ValueError("The LLMLingua-2 prefetch smoke test did not preserve alignment")
        print(f"PREFETCH_LEARNED_OK {LINGUA_MODEL}@{LINGUA_REV}", flush=True)
    elif kind == "transfer":
        from transformers import AutoTokenizer
        path = transfer_snapshot(online=True)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        rendered = tokenizer.apply_chat_template([{"role": "system", "content": "Use the evidence."},
                                                   {"role": "user", "content": "A test question."}],
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if "Use the evidence." not in rendered or "A test question." not in rendered:
            raise ValueError("The transfer template did not render the system and user messages")
        print(f"PREFETCH_TRANSFER_OK {TRANSFER_MODEL}@{TRANSFER_REV}", flush=True)
    else:
        from experiments.reader import prefetch as prefetch_reader
        prefetch_reader()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("learned", "transfer", "reader"))
    prefetch(parser.parse_args().kind)
