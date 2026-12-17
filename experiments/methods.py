"""Budgeted selectors and the locked follow-up experiment grid."""
from collections import Counter
import json
from math import log, sqrt
import re

from experiments.experiment import SCOPED, DETECTOR, balanced_rank, detector_request, parse_pair
from experiments.prepare import pack, render, tfidf_rank

CAP = 256
MAX_NEW = 384
MMR_RELEVANCE = 0.6
GENERAL = ("Answer the question using only the supplied passages. Cite passage IDs for factual claims. "
           "If the passages do not support an answer, say so.")
GUARDED = (
    "Decide what the supplied passages support for the question. Use only evidence for the requested entity, "
    "time, and fact. First check for a dated correction, explicit retraction, different referents, "
    "different times, and blank fields. A blank field does not dispute a reported value. A withdrawn value "
    "is not an alternative. If exactly one answer is supported, choose unique; list support in a and any "
    "explicit correction or retraction in resolution. If no answer is supported, choose insufficient and "
    "leave all lists empty. If there are two plausible interpretations with different referents or scopes, "
    "choose ambiguity. If two values are incompatible for the identical entity, time, and fact and "
    "neither is retracted, choose unresolved. For either of those last two states list each claim in a "
    "or b, including passage IDs that identify its referent and time. Leave resolution empty for a pair. "
    "Use one of ambiguity, unresolved, unique, insufficient. Return only a JSON object with these exact "
    'fields, for example {"state":"unique","a":["D01.S02"],"b":[],"resolution":[]}. '
    "Do not invent missing values or identifiers."
)
PROMPTS = {"scoped": SCOPED, "general": GENERAL}
DETECTORS = {"v1": DETECTOR, "state_first": GUARDED}
DETECTOR_FOR = {"detected_pairs": "v1", "state_first": "state_first", "guarded_pairs": "state_first"}
PAIR_METHODS = ("detected_pairs", "guarded_pairs")
TRANSFER_METHODS = ("full", "relevance", "mmr", *PAIR_METHODS)
LEAD = re.compile(r"^(?:he|she|it|they|his|her|its|their|this|that|these|those|the (?:film|house|school|city|work|album))\b", re.I)


def arms(case, phase):
    """List (prompt, selector, ceiling) without looking at any answer."""
    natural = case["stratum"] == "clean_ambiguity"
    if phase.startswith("learned-"):
        return [("scoped", name, CAP) for name in ("relevance", "llmlingua2")]
    if phase == "transfer":
        return [("scoped", name, 0 if name == "full" else CAP) for name in TRANSFER_METHODS]
    methods = ["full", "relevance", "mmr", *PAIR_METHODS]
    if phase == "poster" and natural:
        methods.insert(2, "document_balanced")
    out = [("scoped", name, 0 if name == "full" else CAP) for name in methods]
    if phase == "poster":
        out += [("general", name, 0 if name == "full" else CAP) for name in ("full", "relevance", "mmr", "guarded_pairs")]
    if phase == "final":
        # The guard-only arm isolates the effect of adding scope units.
        out.append(("scoped", "state_first", CAP))
        if natural:
            out += [("scoped", name, cap) for cap in (128, 512) for name in ("relevance", "mmr", "guarded_pairs")]
    return out


def reader_messages(question, evidence, prompt):
    return [{"role": "system", "content": PROMPTS[prompt]},
            {"role": "user", "content": f"Question: {question}\n\nPassages:\n{evidence}"}]


def detector_input(case, count, version):
    allowed, messages = detector_request(case, count)
    messages[0] = {"role": "system", "content": DETECTORS[version]}
    return allowed, messages


def invalid(reason):
    return dict(valid=False, reason=reason, kind="invalid", required=[])


def parse_detection(text, allowed, version, capped=False):
    if capped:
        return invalid("detector_output_capped")
    if version == "v1":
        try:
            result = parse_pair(text, allowed)
        except TypeError:  # The original parser expects a string kind value.
            return invalid("invalid_kind")
        return result if result["valid"] else invalid(result["reason"])
    stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        result = json.loads(stripped)
    except json.JSONDecodeError:
        return invalid("invalid_json")
    if not isinstance(result, dict) or set(result) != {"state", "a", "b", "resolution"}:
        return invalid("invalid_schema")
    kind = result["state"]
    if not isinstance(kind, str) or kind not in {"ambiguity", "unresolved", "unique", "insufficient"}:
        return invalid("invalid_kind")
    lists = [result[name] for name in ("a", "b", "resolution")]
    if any(not isinstance(ids, list) or any(not isinstance(uid, str) for uid in ids) for ids in lists):
        return invalid("invalid_id_lists")
    a, b, fix = map(set, lists)
    if not a | b | fix <= set(allowed):
        return invalid("unknown_id")
    if kind in {"ambiguity", "unresolved"} and (not a or not b or a == b or fix):
        return invalid("invalid_pair_sides")
    if kind == "unique" and (not a or b):
        return invalid("invalid_unique_support")
    if kind == "insufficient" and (a or b or fix):
        return invalid("insufficient_with_ids")
    return dict(valid=True, reason="accepted_ids_only", kind=kind, a=sorted(a), b=sorted(b),
                resolution=sorted(fix), required=sorted(a | b | fix))


def scoped_leads(units, reserved):
    """Include a document's lead for an otherwise unscoped pronoun-led unit."""
    known = {u["id"]: u["text"] for u in units}
    leads = set()
    for uid in reserved:
        lead = uid.split(".", 1)[0] + ".S01"
        if lead in known and lead not in reserved and LEAD.match(known[uid]):
            leads.add(lead)
    return leads


def mmr_pack(question, units, budget, count, weight=MMR_RELEVANCE):
    """Maximal marginal relevance over the same TF--IDF vocabulary as relevance."""
    def terms(s):
        return Counter(re.findall(r"[^\W_]+", s.casefold()))

    unit_terms = {u["id"]: terms(u["text"]) for u in units}
    df = Counter(t for counts in unit_terms.values() for t in counts)

    def vector(counts):
        weights = {t: (1 + log(n)) * (1 + log((1 + len(units)) / (1 + df[t]))) for t, n in counts.items()}
        norm = sqrt(sum(w * w for w in weights.values())) or 1
        return {t: w / norm for t, w in weights.items()}

    def sim(a, b):
        return sum(w * b.get(t, 0.0) for t, w in a.items())

    q = vector(terms(question))
    vectors = {uid: vector(counts) for uid, counts in unit_terms.items()}
    relevance = {uid: sim(v, q) for uid, v in vectors.items()}
    order = {u["id"]: i for i, u in enumerate(units)}
    novelty_penalty = dict.fromkeys(vectors, 0.0)
    remaining = set(vectors)
    selected = set()
    while remaining:
        def priority(uid):
            return (weight * relevance[uid] - (1 - weight) * novelty_penalty[uid], -order[uid])
        uid = max(remaining, key=priority)
        remaining.remove(uid)
        if count(render(units, selected | {uid})) <= budget:
            selected.add(uid)
            for other in remaining:
                novelty_penalty[other] = max(novelty_penalty[other], sim(vectors[other], vectors[uid]))
    return selected


def select(case, method, budget, count, decision=None, learned=None):
    units, question = case["units"], case["question"]
    all_ids = {u["id"] for u in units}
    full = render(units, all_ids)
    full_tokens = count(full)
    note, leads, protected, learned_info = "standard", set(), set(), None
    if method == "full" or full_tokens <= budget:
        chosen = all_ids
        note = "full_reference" if method == "full" else "budget_nonbinding"
    elif method == "llmlingua2":
        chosen, evidence, learned_info = learned.compress(units, budget, count)
        note = "learned_compressed" if chosen else "no_nonempty_learned_fit"
    elif method == "mmr":
        chosen = mmr_pack(question, units, budget, count)
    elif method == "document_balanced":
        chosen = pack(units, balanced_rank(question, units), budget, count)
    else:
        rank = tfidf_rank(question, units)
        if method in DETECTOR_FOR:
            protected = set(decision["required"])
            if method == "guarded_pairs" and protected:
                leads = scoped_leads(units, protected)
            if not decision["valid"]:
                note = "fallback_" + decision["reason"]
            elif not protected:
                note = "fallback_" + decision["kind"]
            else:
                candidate = pack(units, rank, budget, count, protected | leads)
                if candidate is not None:
                    evidence = render(units, candidate)
                    return record(case, method, budget, count, full_tokens, candidate, evidence,
                                  "unique_support_reserved" if decision["kind"] == "unique" else "pair_reserved",
                                  leads, protected, learned_info)
                note = "fallback_scope_bundle_over_budget" if leads else "fallback_bundle_over_budget"
        chosen = pack(units, rank, budget, count)
    if learned_info is None:
        evidence = render(units, chosen)
    return record(case, method, budget, count, full_tokens, chosen, evidence, note, leads, protected, learned_info)


def record(case, method, budget, count, full_tokens, chosen, evidence, note, leads, protected, learned_info):
    tokens = count(evidence)
    if method != "full" and tokens > budget:
        raise ValueError(f"{method} exceeded the evidence ceiling for {case['id']}")
    return dict(case_id=case["id"], family=case["family"], cohort=case["cohort"], stratum=case["stratum"],
                method=method, comparison_cap=budget, cap=None if method == "full" else budget,
                status="ready", question=case["question"], evidence=evidence, evidence_tokens=tokens,
                full_tokens=full_tokens, binding=method != "full" and full_tokens > budget,
                selected=[u["id"] for u in case["units"] if u["id"] in chosen], selection_note=note,
                proposed_ids=sorted(protected), added_scope_leads=sorted(leads), learned=learned_info)
