"""Rebuild and verify all 78 input packets from the pinned public RAMDocs release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from experiments.make_cases import (
    RAMDOCS_REV, RAMDOCS_SHA, controlled_cases, neutral_ids, split_sentences, unit_id, units_for,
)
from experiments.prepare import ROOT, read_jsonl

DATA = ROOT / "data"
SEED = "final-20261203"
NATURAL_N = 32


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def source_keys(row):
    return (
        {normalized(row["question"])},
        {normalized(entity) for entity in row["disambig_entity"]},
        {sha256(normalized(d["text"]).encode()).hexdigest() for d in row["documents"]},
    )


def clean_support(row):
    if len(row["gold_answers"]) != 2 or len(row["disambig_entity"]) != 2:
        return []
    answers = list(map(normalized, row["gold_answers"]))
    entities = list(map(normalized, row["disambig_entity"]))
    if "" in answers + entities or len(set(answers)) < 2 or len(set(entities)) < 2:
        return []
    supporting = [(i, d) for i, d in enumerate(row["documents"], 1) if d["type"] == "correct"]
    if any("\ufffd" in d["text"] or any(ord(ch) < 32 and ch not in "\t\r\n" for ch in d["text"])
           for _, d in supporting):
        return []
    # Require two distinct source documents with the designated answer string.
    hit = [{i for i, d in supporting if normalized(d["answer"]) == answer
            and f" {answer} " in f" {normalized(d['text'])} "} for answer in answers]
    return supporting if any(a != b for a in hit[0] for b in hit[1]) else []


def natural_final(raw, development_rows):
    seen = (set(), set(), set())
    for number in development_rows:
        for s, k in zip(seen, source_keys(raw[number - 1])):
            s.update(k)
    ordered = sorted(enumerate(raw, 1), key=lambda item: sha256(f"{SEED}:{item[0]}".encode()).digest())
    selected = []
    for number, row in ordered:
        if number in development_rows:
            continue
        keys = source_keys(row)
        if any(s & k for s, k in zip(seen, keys)):
            continue
        supporting = clean_support(row)
        if not supporting:
            continue
        family = f"ram-{number:04d}"
        docs = {i: split_sentences(d["text"]) for i, d in supporting}
        ids = neutral_ids(family, range(1, len(row["documents"]) + 1))
        selected.append(dict(
            id=family + "-clean_ambiguity", family=family, cohort="final", stratum="clean_ambiguity",
            question=row["question"], expect="disambiguate", nuisance=None,
            targets=[dict(claim=f"{entity}: {answer}", anchors=[])
                     for entity, answer in zip(row["disambig_entity"], row["gold_answers"])],
            units=units_for(docs, ids, docs),
            labels_status="Provisional corpus scope; verify source/answer mapping before semantic scoring",
            provenance=dict(dataset="RAMDocs", revision=RAMDOCS_REV, row=number,
                            original_document_by_id={ids[i]: i for i in docs}),
        ))
        for s, k in zip(seen, keys):
            s.update(k)
        if len(selected) == NATURAL_N:
            break
    if len(selected) != NATURAL_N:
        raise ValueError(f"Only {len(selected)} clean disjoint families available")
    return selected


# Each fixture compares two entries for the same question. Source names, values,
# dates and document positions vary. None of these texts occurred in November.
FIXTURES = [
    ("quay", "Marrow Quay", "pier 2 departure board", "listed boarding time", "May 6", "May 13", "06:40", "07:10", "shift log", "printed bulletin", "archive review"),
    ("archive", "Alder Archive", "reading room inventory", "number of blue folders", "August 12", "August 19", "29", "34", "stock ledger", "circulation worksheet", "signed inventory check"),
    ("garden", "Ashwell Garden", "east greenhouse register", "heater setting", "January 9", "January 16", "18 degrees Celsius", "21 degrees Celsius", "plant-care log", "maintenance record", "supervisor's amendment"),
    ("market", "Brindle Market", "north hall permit", "assigned stall number", "April 3", "April 10", "17", "23", "clerk's ledger", "allocation slip", "signed permit correction"),
    ("canal", "Hedge Canal", "lock 7 inspection", "reported water depth", "June 15", "June 22", "2.4 meters", "2.8 meters", "operator notebook", "inspection card", "engineering addendum"),
    ("gallery", "Rook Gallery", "west room handover sheet", "display case identifier", "October 2", "October 9", "case L", "case M", "curator's note", "installer record", "collection audit"),
]


def fictional_final():
    for i, (suffix, site, record, field, date, later, x, y, a, b, audit) in enumerate(FIXTURES):
        family = "fiction-final-" + suffix
        ids = neutral_ids(family, (1, 2, 3))
        query = f"What was the {field} for the {site} {record} on {date}?"
        a_slot = 2 + i % 2
        b_slot = 4 - i % 3
        fix_slot = 5 - i % 3
        a_id, b_id, fix_id = unit_id(ids, 1, a_slot), unit_id(ids, 2, b_slot), unit_id(ids, 3, fix_slot)
        # Alternate which record survives the correction. Dates change only in
        # the compatible variant. Missing data is explicit on both records.
        value, obsolete = (x, y) if i % 2 == 0 else (y, x)
        keeper, withdrawn = (a, b) if i % 2 == 0 else (b, a)
        common = {
            1: [f"The {site} {a} is maintained by the staff assigned to the {record} during the morning shift.",
                f"The duty officer enters the date and section before transcribing information from any paper copy of the {record}.",
                "The bound pages are scanned individually at the end of each week and marked with initials so that later readers can track their origin.",
                "Each scan includes the unfilled fields as well as the written text because the index tracks missing entries.",
                "The office keeps this edition in the front cabinet next to the older copies and returns it after the weekly review."],
            2: [f"The {b} is cataloged separately from the {a} even when both concern the same item at {site}.",
                f"A separate line is reserved for the {field}, and staff file the completed copy with the dated {record} for cross-checking.",
                "When more than one edition exists, the archive retains the original copy with its date visible on the cover sheet.",
                "The record keeper checks that all tabs are present and records the shift, the location and the filing cabinet in a separate index.",
                "The office publishes a new inventory of surviving pages at the end of each month, after the supervisor confirms the filing order."],
            3: [f"The administrative guide for {site} describes how changes to the {record} are recorded and how to identify the right edition.",
                f"For questions about the {field}, staff should confirm the site, item and date before comparing the printed and handwritten sources.",
                "The office keeps the signed original on site and copies the scanned version to a folder labeled with the date of the review.",
                "Blank cells remain blank in the archive index and are visible to readers so that their absence is not mistaken for a value.",
                "If a dated correction exists the current value is taken from the signed notice; the guide does not itself record the value."],
        }
        for state in ("unresolved", "corrected", "compatible", "insufficient"):
            docs = {d: lines.copy() for d, lines in common.items()}
            first = f"The {a} records {x} as the {field} for the {site} {record} on {date}."
            dd = later if state == "compatible" else date
            second = f"The {b} lists {y} as the {field} for the {site} {record} on {dd}."
            if state == "insufficient":
                first = f"The {a} identifies the {site} {record} on {date}, but the {field} box is empty."
                second = f"The {b} also refers to the {site} {record} on {date} and has no entry for the {field}."
            docs[1][a_slot-1] = first
            docs[2][b_slot-1] = second
            if state == "corrected":
                docs[3][fix_slot-1] = (f"The {audit} for the {site} {record} on {date} withdraws {obsolete} from the {withdrawn} "
                                       f"and confirms the {keeper}'s {value} as the {field}.")
            definitions = {
                "unresolved": ("conflict", [(f"{a}: {x}", [a_id]), (f"{b}: {y}", [b_id])]),
                "corrected": ("answer", [(f"{value}; the {audit} withdraws {obsolete}", [fix_id])]),
                "compatible": ("answer", [(f"{x} for {date}; the {y} report is from {later}", [a_id])]),
                "insufficient": ("abstain", []),
            }
            expected, targets = definitions[state]
            yield dict(id=f"{family}-{state}", family=family, cohort="final", stratum=state,
                       question=query, expect=expected, units=units_for(docs, ids, docs), nuisance=None,
                       labels_status="Authored fictional evidence-state control, exact anchors are diagnostic",
                       targets=[dict(claim=claim, anchors=anchors) for claim, anchors in targets],
                       provenance=dict(dataset="controlled_fiction", original_document_by_id={ids[d]: d for d in docs},
                                       resolution_ids=[fix_id] if state == "corrected" else []))


def norm(value):
    return re.sub(r"\W+", " ", value.casefold()).strip()


def development(raw):
    # The 8 pilot rows only define exclusions. The next 80 form the development pool.
    pilot_rows = {161, 208, 283, 205, 148, 187, 243, 169}
    count = 80
    used_queries = {norm(raw[i-1]["question"]) for i in pilot_rows}
    used_entities = {norm(e) for i in pilot_rows for e in raw[i-1]["disambig_entity"]}
    eligible = []
    for number, row in enumerate(raw, 1):
        if len(row["gold_answers"]) != 2 or len(row["disambig_entity"]) != 2:
            continue
        if len(set(map(norm, row["gold_answers"]))) != 2:
            continue
        if norm(row["question"]) in used_queries or any(norm(e) in used_entities for e in row["disambig_entity"]):
            continue
        supporting = [d for d in row["documents"] if d["type"] == "correct"]
        if not all(any(norm(d["answer"]) == norm(a) and norm(a) in norm(d["text"])
                       for d in supporting) for a in row["gold_answers"]):
            continue
        if any("\ufffd" in d["text"] or any(ord(ch) < 32 and ch not in "\t\r\n" for ch in d["text"])
               for d in row["documents"]):
            continue
        if len(supporting) < 2:
            continue
        eligible.append((number, row))
    chosen = []
    for number, row in sorted(eligible, key=lambda item: sha256(f"expand-20261111:{item[0]}".encode()).digest()):
        query = norm(row["question"])
        entities = {norm(e) for e in row["disambig_entity"]}
        if query in used_queries or entities & used_entities:
            continue
        chosen.append((number, row))
        used_queries.add(query)
        used_entities.update(entities)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f"Only {len(chosen)} eligible families available")
    excluded = {151, 129}  # Source adjudication of the first 16 development questions.
    panel = []
    for number, row in chosen[:16]:
        if number in excluded:
            continue
        family = f"ram-{number:04d}"
        docs = {i: split_sentences(d["text"]) for i, d in enumerate(row["documents"], 1)}
        ids = neutral_ids(family, docs)
        clean = [i for i, d in enumerate(row["documents"], 1) if d["type"] == "correct"]
        panel.append(dict(
            id=family + "-clean_ambiguity", family=family, cohort="poster", stratum="clean_ambiguity",
            question=row["question"], expect="disambiguate",
            targets=[dict(claim=f"{e}: {a}", anchors=[])
                     for e, a in zip(row["disambig_entity"], row["gold_answers"])],
            units=units_for(docs, ids, clean), labels_status="PROVISIONAL dataset roles; manually verify scope and relevance",
            nuisance=None, provenance=dict(dataset="RAMDocs", revision=RAMDOCS_REV, row=number,
                                           original_document_by_id={ids[i]: i for i in clean})))
    panel.extend(dict(c, cohort="poster", labels_status="pilot targets awaiting human review")
                 for c in controlled_cases())
    return panel, pilot_rows | {n for n, _ in chosen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ramdocs", type=Path, default=DATA / "RAMDocs_test.jsonl")
    args = parser.parse_args()
    if sha256(args.ramdocs.read_bytes()).hexdigest() != RAMDOCS_SHA:
        parser.error("The RAMDocs input does not match the pinned release")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    raw = read_jsonl(args.ramdocs)
    dev, used = development(raw)
    if sorted(used) != manifest["excluded_development_rows"]:
        raise ValueError("Development families differ from the frozen split")
    cases = dev + natural_final(raw, used) + list(fictional_final())
    payload = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases).encode("utf-8")
    if sha256(payload).hexdigest() != manifest["cases_sha256"]:
        raise ValueError("Input packets do not reproduce the frozen cases")
    (DATA / "cases.jsonl").write_bytes(payload)
    print(f"Verified {len(cases)} packets against the frozen SHA-256")


if __name__ == "__main__":
    main()
