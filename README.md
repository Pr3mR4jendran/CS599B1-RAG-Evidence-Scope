# When Compression Hides Alternatives: Evidence Scope and Reader Failures in RAG

This repository reproduces the study of evidence selection and answer completeness on ambiguous RAMDocs questions and fictional controls. The main comparison holds the source passages, their order, the reader and its prompt fixed. The experiment tests whether a selector preserves the evidence for both interpretations and whether the reader uses it.

![Complete answers by selector on the 20 audited questions](figures/completeness.svg)

## Recompute the results offline

From the repository root, run this with Python 3.11 or newer. The analysis uses only the standard library.

```sh
python analysis/score.py
python analysis/figure.py
```

The scorer writes tables to `results/`. [Reference tables](tables/) contain the corresponding outputs from the released observations. The figure script rebuilds the chart in SVG and TikZ, plus [additional budget checks](figures/budget_diagnostics.tsv) on the questions where the full text exceeded each limit. The summary should count 956 planned response rows, 753 eligible rows, 350 distinct contexts, 435 distinct answer records and 308 primary comparisons. Those 308 rows cover seven methods on the same 20 natural questions and 24 fictional cases.

| File in `results/` | What to check |
|---|---|
| `final_256_metrics.tsv` | Per-method answer, retention, dispute and citation counts by stratum. Full context has cap 0 and no evidence ceiling. |
| `joint_outcomes.tsv` | Natural answer errors cross-tabulated by evidence status. “Present” means both readings survive. “Absent” means at least one fails under two decidable judgments. “Unknown” means at least one judgment is unclear. “Complete cited” requires both completeness and citation support. |
| `selection_actions.tsv` | Reservations, fallbacks, total learned-compression attempts and exact rendered-input matches by method and action. Sum the actions for a method to obtain its total. |
| `detector_decisions.tsv` | Pair proposals, valid no-pair decisions and invalid outputs before evidence packing. |
| `matched_final_comparisons.tsv` | Paired wins, losses and accuracy differences with 5,000 family bootstrap draws, seed 20261203. Multiply differences by 100 for percentage points. |
| `final_natural_costs.tsv` | Medians for evidence length, reader and detector tokens, and sequential time including selection, any required detector call and the reader. Model loading and queue time are excluded. |
| `budget_checks.tsv` | Matched 128-, 256- and 512-token runs on natural questions. |
| `development_256_metrics.tsv`, `prompt_comparisons.tsv` | Development comparisons including two reader prompts on identical evidence. |
| `mistral_transfer_comparisons.tsv` | Five audited questions under five conditions with identical evidence for both readers. |
| `flags_review.tsv`, `summary.json` | Outputs at the generation cap, absent literal passage IDs, row counts and provenance. |

In the tables, `relevance` is TF-IDF, `mmr` is maximal marginal relevance, `detected_pairs` is the original pairing method, `state_first` classifies the evidence state before reserving support, and `guarded_pairs` adds a scope-lead heuristic. `llmlingua2` uses the frozen multilingual token classifier. Run names containing `poster` designate the development split.

### Trace a result to the reviewed observations

- [Source audit](data/audit.tsv) records decisions for all 32 final natural candidates. Twenty were included, eight excluded and four classified as unclear. The audit preceded inspection of the final natural responses.
- [Observations](data/observations.tsv) lists conditions, sentence IDs, detector state, selection action, compression trials, token counts, timings and review keys. Join `context_id` to [context judgments](data/contexts.tsv) and `answer_id` to [answer judgments](data/answers.tsv). Source exclusions have blank review keys. SHA-256 digests permit exact matching without distributing source passages or generated answers.
- [The rubric](REVIEW_RUBRIC.md) defines the two passes. Nineteen previously reviewed exact answer matches are marked `prior_exact`. Unclear decisions are omitted only from the affected metric. Independent annotator agreement was not measured.
- For example, filter for `ram-0202-clean_ambiguity` and `detected_pairs` in `final-v1`. The detector returned `unresolved`, yet it reserved D01.S05 and D05.S03. Context C13-09 and answer A13-06 record the resulting retention and completeness. The corresponding TF-IDF record uses C13-06 and A13-11.
- Repeated TF-IDF conditions from learned-model runs are counted once after exact context and answer checks. Sequential time uses each method's own recorded call costs even when a call was reused. Realized timings will vary across hardware.

## Rebuild the inputs

Download [RAMDocs_test.jsonl](https://raw.githubusercontent.com/HanNight/RAMDocs/d44454c9ebb0bf513d8236a03decc9fb58704cad/RAMDocs_test.jsonl) from the [pinned RAMDocs release](https://github.com/HanNight/RAMDocs/tree/d44454c9ebb0bf513d8236a03decc9fb58704cad). The builder verifies the upstream SHA-256 and the byte-level digest of the reconstructed study inputs against the [manifest](data/manifest.json). See the [RAMDocs license](data/RAMDocs-LICENSE.txt).

```sh
curl -fL https://raw.githubusercontent.com/HanNight/RAMDocs/d44454c9ebb0bf513d8236a03decc9fb58704cad/RAMDocs_test.jsonl -o data/RAMDocs_test.jsonl
python -m experiments.build_cases
python -m experiments.run_followup --plan-counts
```

An existing download can be supplied with `python -m experiments.build_cases --ramdocs /path/to/RAMDocs_test.jsonl`. The generated `data/cases.jsonl` contains 22 development and 56 final packets before source exclusions. [build_cases.py](experiments/build_cases.py) reconstructs the 88 previously used natural families, freezes the 32 new questions and builds the six fictional scenarios in four variants each. The older authored control specifications are in [controlled_families.json](data/controlled_families.json). Only the question and rendered evidence reach the reader. The target labels and source audit are for evaluation.

## Regenerate the model outputs

The following shell commands assume Linux and one visible CUDA device with BF16 support. The study used an NVIDIA A40, Python 3.13.5, PyTorch 2.13.0+cu132, CUDA 13.2, Transformers 5.16.1 and Tokenizers 0.23.1. Use a compatible GPU build of PyTorch. The remaining optional package pins below are setup defaults. The recorded model revisions, tokenizer and wheel checksums are embedded in [reader.py](experiments/reader.py), [prepare.py](experiments/prepare.py) and [learned.py](experiments/learned.py). [methods.py](experiments/methods.py) and [experiment.py](experiments/experiment.py) contain the exact selection rules and prompts. No training is required.

In a fresh Python environment with the appropriate PyTorch build installed, prepare the release wheel and model snapshots while internet access is available.

```sh
python -m pip install transformers==5.16.1 tokenizers==0.23.1 huggingface_hub jinja2 numpy accelerate==1.12.0 tiktoken==0.12.0 nltk==3.9.2
mkdir -p vendor
python -m pip download --only-binary=:all: --no-deps llmlingua==0.2.2 -d vendor
python -m experiments.learned reader
python -m experiments.learned learned
python -m experiments.learned transfer
```

All phases fingerprint the wheel, even those that use only Qwen. Keep the same model cache and environment across steps. The transfer run reads the completed final Qwen plan. Each command creates a separate run folder and can resume an interrupted run with the same inputs.

```sh
export HF_HUB_OFFLINE=1
python -m experiments.run_followup poster --run runs/poster-v1
python -m experiments.run_followup learned-poster --run runs/learned-poster-v1
python -m experiments.run_followup final --run runs/final-v1
python -m experiments.run_followup learned-final --run runs/learned-final-v1
python -m experiments.run_followup transfer --run runs/transfer-v1 --source-run runs/final-v1
python analysis/collect.py
python analysis/score.py --observations replay/observations.tsv --out replay/tables
```

The five phases generate 212, 44, 528, 112 and 60 response rows, respectively.

The collection step checks run completion, input digests, plan identity and exact agreement with the released context and answer digests. Greedy decoding can still change across hardware and software versions. For changed outputs the collector stops before applying any stale judgment. Use the new run's `review_scoped/review/` or `review_general/review/` sheets and the rubric to assess those outputs separately. The released offline results remain reproducible without GPU access.

## Sources

RAMDocs is from Wang et al., [Retrieval-Augmented Generation with Conflicting Evidence](https://proceedings.colm.cc/paper_files/paper/2025/hash/fe989bb038b5dcc44181255dd6913e43-Abstract-Conference.html). The baselines draw on [Carbonell and Goldstein, 1998](https://doi.org/10.1145/290941.291025) and [Pan et al., 2024](https://aclanthology.org/2024.findings-acl.57/). Model weights are obtained from the [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [LLMLingua-2](https://huggingface.co/microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank) and [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) repositories.
