"""Shared paths and input checks for the released observation tables."""
import csv
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.review import index
from evaluation.diagnostics import table

DATA = ROOT / "data"
RUNS = ("final-v1", "learned-final-v1", "transfer-v1", "poster-v1", "learned-poster-v1")
QWEN = "Qwen/Qwen3-4B"
MISTRAL = "mistralai/Mistral-7B-Instruct-v0.3"


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def labels():
    audit = index(tsv(DATA / "audit.tsv"), "case_id")
    if len(audit) != 32 or any(r["decision"] not in {"include", "exclude", "unclear"} for r in audit.values()):
        raise ValueError("Incomplete source audit")
    return (audit, index(tsv(DATA / "contexts.tsv"), "context_id"),
            index(tsv(DATA / "answers.tsv"), "answer_id"))
