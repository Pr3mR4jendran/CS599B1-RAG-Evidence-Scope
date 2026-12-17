"""Shared RAMDocs segmentation, sentence identifiers, and authored development fixtures."""
from hashlib import sha256
import json
import re

from experiments.prepare import ROOT

DATA = ROOT / "data"
RAMDOCS_SHA = "c67f699c97349f00cf1bd08d1dbf8ca1d0cc38c306715c93a10a4f961dcf28b7"
RAMDOCS_REV = "d44454c9ebb0bf513d8236a03decc9fb58704cad"


def split_sentences(text):
    # Text is verbatim apart from whitespace normalization and segmentation.
    pattern = r"(?<!\bNo\.)(?<!\bOp\.)(?<!\bSt\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+|[\r\n]+"
    return [" ".join(part.split()) for part in re.split(pattern, text.strip()) if part.strip()]


def neutral_ids(family, doc_ids):
    # Shuffle once per family independently of source roles. Keep IDs and
    # relative order stable when the challenge document is inserted.
    ordered = sorted(doc_ids, key=lambda idx: sha256(f"doc-order-20261110:{family}:{idx}".encode()).digest())
    return {idx: f"D{rank:02d}" for rank, idx in enumerate(ordered, 1)}


def unit_id(ids, doc, sent):
    return f"{ids[doc]}.S{sent:02d}"


def units_for(docs, ids, included):
    return [
        {"id": unit_id(ids, doc, sent), "text": text}
        for doc in sorted(included, key=ids.get)
        for sent, text in enumerate(docs[doc], 1)
    ]


def controlled_cases():
    specs = json.loads((DATA / "controlled_families.json").read_text(encoding="utf-8"))
    for spec in specs:
        family = spec["family"]
        ids = neutral_ids(family, range(1, len(spec["docs"]) + 1))
        for variant in spec["variants"]:
            docs = {i: list(doc) for i, doc in enumerate(spec["docs"], 1)}
            for doc, sent, text in variant.get("edits", []):
                docs[doc][sent - 1] = text
            stratum = variant["stratum"]
            yield {
                "id": f"{family}-{stratum}", "family": family, "stratum": stratum,
                "question": spec["question"], "expect": variant["expect"],
                "targets": [{"claim": t[0], "anchors": [unit_id(ids, d, s) for d, s in t[1]]}
                            for t in variant["targets"]],
                "units": units_for(docs, ids, docs),
                "nuisance": None,
                "provenance": {"dataset": "controlled_fiction", "original_document_by_id":
                               {ids[i]: i for i in docs}},
            }
