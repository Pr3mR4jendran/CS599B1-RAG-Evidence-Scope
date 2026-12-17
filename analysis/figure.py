"""Write the paper's natural-question figure and supporting diagnostics (stdlib only)."""
import argparse
from pathlib import Path
from statistics import median

from common import DATA, ROOT, table, tsv

METHODS = [
    ("full", "Full context", "626971"),
    ("detected_pairs", "Paired", "962538"),
    ("relevance", "TF-IDF", "254D63"),
    ("state_first", "State-first", "254D63"),
    ("mmr", "MMR", "254D63"),
    ("llmlingua2", "LLMLingua-2", "254D63"),
]


def draw(results, out):
    # Every row is a matched set of 20 questions. The optional lead rule
    # gives exactly the state-first inputs and answers at the primary budget.
    scores = {r["method"]: r for r in tsv(results / "joint_outcomes.tsv")}
    actions = tsv(results / "selection_actions.tsv")
    for group, size in [("natural", 20), ("fictional", 24)]:
        lead = [r for r in actions if r["method"] == "guarded_pairs" and r["group"] == group]
        for field in ["same_answer_id_as_state_first", "same_context_id_as_state_first"]:
            if sum(int(r[field]) for r in lead) != size:
                raise ValueError("The scope-lead variant needs a separate entry")
    tex = [r"\begin{tikzpicture}[x=.021\columnwidth,y=1.36em,font=\small]"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="730" height="306" viewBox="0 0 730 306" role="img">',
           '<title>Complete answers on the same 20 RAMDocs questions</title>',
           '<rect width="730" height="306" fill="white"/>',
           '<g font-family="Arial, sans-serif" font-size="18" fill="#1b2631">',
           '<text x="16" y="28" font-weight="bold">Complete answers on 20 ambiguous questions</text>']
    for j, (key, label, color) in enumerate(METHODS):
        n, k = int(scores[key]["n"]), int(scores[key]["complete"])
        if n != 20 or not 0 <= k <= n:
            raise ValueError("Panel size or score changed")
        y = -j
        tex.extend([rf"\definecolor{{series}}{{HTML}}{{{color}}}",
                    rf"\node[anchor=east] at (0,{y}) {{{label}}};",
                    rf"\fill[black!9] (0,{y-.25}) rectangle ({n},{y+.25});",
                    rf"\fill[series] (0,{y-.25}) rectangle ({k},{y+.25});",
                    rf"\node[anchor=west] at ({n},{y}) {{{k}/{n}}};"])
        top = 49 + 36*j
        svg.extend([f'<text x="16" y="{top+16}">{label}</text>',
                    f'<rect x="158" y="{top}" width="484" height="19" fill="#e6ebee"/>',
                    f'<rect x="158" y="{top}" width="{484*k/n:.1f}" height="19" fill="#{color}"/>',
                    f'<text x="660" y="{top+16}">{k}/{n}</text>'])
    tex.append(r"\end{tikzpicture}")
    svg.extend(['<text x="16" y="284" font-size="16">Qwen3-4B with 256 evidence tokens. Full context uses all supplied passages.</text>',
                '</g></svg>'])
    out.mkdir(exist_ok=True, parents=True)
    for ext, lines in [("tex", tex), ("svg", svg)]:
        (out / ("completeness." + ext)).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def describe(observations, out):
    rows = [r for r in tsv(observations) if r["run"] in ("final-v1", "learned-final-v1")
            and r["case_id"].startswith("ram-") and r["answer_id"]]
    answers = {a["answer_id"]: a["outcome"] for a in tsv(DATA / "answers.tsv")}
    def select(method, cap):
        run = "learned-final-v1" if method == "llmlingua2" else "final-v1"
        return {r["case_id"]: r for r in rows if r["method"] == method and r["run"] == run and int(r["cap"]) == cap}
    full = select("full", 0)
    counts = []
    for key, _, _ in METHODS + [("guarded_pairs", "", "")]:
        caps = [0] if key == "full" else [128, 256, 512] if key in ("relevance", "guarded_pairs", "mmr") else [256]
        for b in caps:
            current = select(key, b)
            if current.keys() != full.keys():
                raise ValueError("Unmatched natural questions")
            complete = lambda row: answers[row["answer_id"]] == "complete"
            trials = [int(r["learned_trials"]) for r in current.values()]
            ids = [int(r["selected_n"]) for r in current.values()]
            binding = [r for r in current.values() if b and int(r["full_tokens"]) > b]
            counts.append(dict(method=key, cap=b, questions=len(current), binding=len(binding),
                               correct_binding=sum(map(complete, binding)), median_ids=median(ids),
                               min_trials=min(trials), median_trials=median(trials), max_trials=max(trials),
                               lost_vs_full=sum(complete(full[q]) and not complete(r) for q,r in current.items()),
                               gained_vs_full=sum(not complete(full[q]) and complete(r) for q,r in current.items())))
    table(out / "budget_diagnostics.tsv", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--observations", type=Path, default=DATA / "observations.tsv")
    args = parser.parse_args()
    draw(args.results, args.out)
    describe(args.observations, args.out)
