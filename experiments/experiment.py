"""Pure selection logic shared by the resumable GPU runner and CPU checks."""
from collections import defaultdict
from hashlib import sha256
import json
import re

from experiments.prepare import tfidf_rank, pack, render
from experiments.reader import SYSTEM as ORIGINAL

BUDGETS = (128, 256, 512)
SCOPED = (
    "Answer only from the supplied passages. First distinguish the referent, time, and "
    "scope of each answer. If the question can refer to different people, places, works, "
    "or editions, give EACH supported interpretation with its answer and identifying details. "
    "A shared name or title alone does not make different referents contradict each other. "
    "Describe an unresolved disagreement only for incompatible claims about the SAME referent, "
    "time, and fact. Apply any explicit correction or retraction in the passages. "
    "Do not invent a cause or reconciliation for a discrepancy. If support is insufficient, "
    "say so. Cite supplied passage IDs for factual claims. Use a short paragraph or concise bullets."
)
DETECTOR = (
    "Identify two evidence bundles that must be retained together to answer the question "
    "faithfully. Use only the question and supplied candidate passages. They may be distinct "
    "valid readings of an underspecified question, or incompatible claims about the same "
    "referent, time, and fact without a supplied resolution. Different referents are ambiguity, "
    "not contradiction. Do not pair an irrelevant passage or a claim that a supplied correction "
    "explicitly retracts. Include passage IDs needed to establish the scope on each side. "
    "Return ONLY a JSON object: {\"kind\":\"ambiguity\" or \"unresolved\","
    "\"a\":[\"D01.S01\"],\"b\":[\"D02.S02\"]}. If no admissible pair can be supported, return "
    "{\"kind\":\"none\",\"a\":[],\"b\":[]}. Do not use outside knowledge to decide a claim is false."
)


def balanced_rank(question, units):
    """Round-robin documents, using TF-IDF order within each."""
    rank = tfidf_rank(question, units)
    docs = defaultdict(list)
    for uid in rank:
        docs[uid.split(".")[0]].append(uid)
    order = sorted(docs)
    return [docs[doc][i] for i in range(max(map(len, docs.values())))
            for doc in order if i < len(docs[doc])]


def candidate_ids(case, count, limit=36, token_cap=3072):
    units = case["units"]
    ranked = tfidf_rank(case["question"], units)
    first, seen = [], set()
    for uid in ranked:
        doc = uid.split(".")[0]
        if doc not in seen:
            first.append(uid)
            seen.add(doc)
    ordering = list(dict.fromkeys(first + ranked))
    chosen = set()
    for uid in ordering:
        if len(chosen) == limit:
            break
        if count(render(units, chosen | {uid})) <= token_cap:
            chosen.add(uid)
    return [u["id"] for u in units if u["id"] in chosen]


def parse_pair(text, allowed):
    text = text.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        text = re.sub("^" + fence + r"(?:json)?\s*|\s*" + fence + "$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return {"valid": False, "reason": "invalid_json", "required": []}
    if not isinstance(obj, dict) or obj.get("kind") not in {"ambiguity", "unresolved", "none"}:
        return {"valid": False, "reason": "invalid_kind", "required": []}
    a, b = obj.get("a"), obj.get("b")
    if not all(isinstance(x, list) and all(isinstance(s, str) for s in x) for x in (a, b)):
        return {"valid": False, "reason": "invalid_id_lists", "required": []}
    if not set(a + b) <= set(allowed):
        return {"valid": False, "reason": "unknown_id", "required": []}
    if obj["kind"] == "none":
        if a or b:
            return {"valid": False, "reason": "none_with_ids", "required": []}
        return {"valid": True, "reason": "no_pair", "kind": "none", "required": []}
    if not a or not b or set(a) == set(b):
        return {"valid": False, "reason": "empty_or_identical_sides", "required": []}
    return {"valid": True, "reason": "accepted_ids_only", "kind": obj["kind"],
            "a": a, "b": b, "required": sorted(set(a + b))}


def detector_request(case, count):
    ids = candidate_ids(case, count)
    evidence = render(case["units"], set(ids))
    return ids, [
        {"role": "system", "content": DETECTOR},
        {"role": "user", "content": f"Question: {case['question']}\n\nCandidate passages:\n{evidence}"},
    ]


def rows_for(case, detector, count):
    units = case["units"]
    all_ids = {u["id"] for u in units}
    full_text = render(units, all_ids)
    full_tokens = count(full_text)
    relevance = tfidf_rank(case["question"], units)
    balanced = balanced_rank(case["question"], units)
    oracle_ids = set(a for t in case["targets"] for a in t["anchors"])
    have_oracle = case["cohort"] == "pilot" and len(case["targets"]) == 2 and bool(oracle_ids)
    for prompt in (("original", "scoped") if case["cohort"] == "pilot" else ("scoped",)):
        if prompt == "original":
            combinations = [("full", 256), ("relevance", 256)] + ([("oracle", 256)] if have_oracle else [])
        else:
            combinations = [("full", 0)]
            combinations += [(m, b) for b in BUDGETS for m in
                             (("relevance", "document_balanced", "detected_pairs", "oracle")
                              if have_oracle else ("relevance", "document_balanced", "detected_pairs"))]
        for method, budget in combinations:
            status, reason = "ready", None
            if method == "full":
                chosen = all_ids
            elif full_tokens <= budget:
                chosen = all_ids
                reason = "budget_nonbinding"
            elif method == "oracle":
                chosen = pack(units, relevance, budget, count, oracle_ids)
                if chosen is None:
                    status, reason = "infeasible", "designated_oracle_bundles_do_not_fit"
            elif method == "document_balanced":
                chosen = pack(units, balanced, budget, count)
            elif method == "detected_pairs":
                required = detector["required"] if detector["valid"] else []
                chosen = pack(units, relevance, budget, count, required)
                if chosen is None or not required:
                    reason = "pair_exceeds_budget" if chosen is None else detector["reason"]
                    chosen = pack(units, relevance, budget, count)
                else:
                    reason = "pair_reserved"
            else:
                chosen = pack(units, relevance, budget, count)
            evidence = render(units, chosen) if chosen is not None else None
            tokens = count(evidence) if evidence is not None else None
            if method != "full" and tokens is not None and tokens > budget:
                raise RuntimeError("Evidence cap exceeded")
            yield {
                "id": f"{case['id']}:{prompt}:{method}:{budget}",
                "case_id": case["id"], "family": case["family"], "stratum": case["stratum"],
                "cohort": case["cohort"], "prompt_version": prompt, "method": method,
                "comparison_cap": budget, "cap": None if method == "full" else budget,
                "status": status, "selection_note": reason,
                "binding": method != "full" and full_tokens > budget, "full_tokens": full_tokens,
                "evidence_tokens": tokens, "question": case["question"], "evidence": evidence,
                "selected": [u["id"] for u in units if chosen is not None and u["id"] in chosen],
                "anchors_hit": ([set(t["anchors"]) <= chosen for t in case["targets"]]
                                if chosen is not None and case["cohort"] == "pilot" else None),
                "label_status": case["labels_status"],
            }


def request_key(messages, cap):
    return sha256(json.dumps({"messages": messages, "cap": cap}, ensure_ascii=False,
                             sort_keys=True).encode()).hexdigest()


def reader_request(row):
    return [
        {"role": "system", "content": ORIGINAL if row["prompt_version"] == "original" else SCOPED},
        {"role": "user", "content": f"Question: {row['question']}\n\nPassages:\n{row['evidence']}"},
    ]
