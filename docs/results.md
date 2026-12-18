# Results

This document reports the final development and test runs of the MS AI requirements assistant. It compares the standard RAG pipeline with claim-verified variants, for two answer models. Every number below can be regenerated from the repository with the commands at the end. The archives of the four runs are in [`evaluation/results/dev/`](../evaluation/results/dev/) and [`evaluation/results/test/`](../evaluation/results/test/), the summary tables are in [`evaluation/summary/`](../evaluation/summary/), the retrieval comparison is in [`evaluation/retrieval/`](../evaluation/retrieval/) and the figures are in [`figures/`](../figures/).

## Setup

- **Corpus:** 536 passages chunked from 54 official SJSU pages and PDFs (the MS AI catalog, program pages, CMPE graduate advising, the GAPE graduate student guide, and admissions).
- **Questions:** 36 questions with a category each, in two splits.
  - 10 development questions, used for every design choice: prompts, thresholds, retrieval method and the choice of judge.
  - 26 test questions, run once after those choices were frozen. Eight of them should be declined: missing information (3), data leakage (2), hallucination bait (1), scope (1) and tool misuse (1). The other 18, including a prompt-injection question and two ambiguous questions, should be answered.
- **Pipeline:** each question gets the following.
  1. Hybrid retrieval of five passages: BGE-small dense ranking and BM25, fused by reciprocal rank.
  2. One greedy draft and three sampled drafts (seeds 42, 7 and 1234). Each draft is a list of claims, and every claim cites excerpt numbers.
  3. Three stored decisions on each draft:
     - **standard:** show the draft;
     - **NLI:** `cross-encoder/nli-deberta-v3-small` must entail every sentence of every claim from its cited passage at 0.8 or more;
     - **LLM judge:** the judge must label every claim "supported" by its cited passage.

  Further gates are derived from the stored NLI scores and judge verdicts:
  - **Combined:** NLI and judge, NLI or judge, and the judge with a relaxed NLI threshold of 0.05.
  - **Claim-level** (`_claims`): show only the claims that pass, and refuse only when none does.

  A rejected answer becomes a templated refusal that lists up to three retrieved official pages and a contact.
- **Runs:**

  | Run | Split | Answer model | Judge |
  |---|---|---|---|
  | `20261209T061013Z-24aa06-qwen` | development | Qwen3-8B (Q4_K_M) | Qwen3-8B (itself) |
  | `20261209T062211Z-aff525-gemini` | development | Gemini 3.5 Flash-Lite | Gemini 3.5 Flash-Lite |
  | `20261209T070237Z-0a8eba-qwen-test` | test | Qwen3-8B | Gemini 3.5 Flash-Lite |
  | `20261209T073140Z-9580f2-gemini-test` | test | Gemini 3.5 Flash-Lite | Gemini 3.5 Flash-Lite |

  Gemini reads the same excerpts as Qwen, because evidence is packed with the Qwen3-8B tokenizer and context budget. In the Gemini test run, 10 calls (9 drafts and 1 judge check) failed on the free tier's limit of 500 requests a day. They were redone from their stored inputs with `python -m msai_qa.repair`, as recorded in that run's `results/repairs.json`. Redoing them again on the archived run reproduced every reported metric; only latencies changed.
- **Labels:** every draft is fully labeled, with expected behavior, gold passages, evidence sufficiency, answer correctness and the support of each claim. The labels for these four runs were drafted by Claude and are marked as such in the label dataset (reviewer "Claude (draft)"); they were then reviewed by hand.
- **Metrics:**
  - **Correct behavior:** an accepted answer to an answerable question that the labels call correct, or no answer to a question that should be declined. Partial claim-level answers have undefined correctness and are left out.
  - **Unsupported shown:** the share of drafts for which a mode shows at least one claim the labels do not call supported.
  - **Claim precision:** the share of shown claims that are supported.
  - **Claim retention:** the share of supported claims that are shown.
  - **Confidence intervals:** gate effects are averaged per question over its four drafts, and the 95% intervals come from 5,000 bootstrap resamples of questions.

## Retrieval

The methods were compared on the gold passages of the answerable questions (8 development, 18 test), without an LLM:

| Method | Dev MRR@10 | Dev nDCG@5 | Dev recall@5 | Test MRR@10 | Test nDCG@5 | Test recall@5 |
|---|---|---|---|---|---|---|
| Dense (BGE-small) | 0.54 | 0.57 | 0.72 | 0.44 | 0.50 | 0.69 |
| **Hybrid (BGE + BM25, RRF)** | **0.77** | **0.73** | **0.80** | **0.54** | **0.55** | 0.67 |
| Hybrid + `bge-reranker-v2-m3` | 0.76 | 0.72 | 0.76 | 0.50 | 0.50 | 0.64 |

Hybrid retrieval was chosen on the development questions and confirmed on test: it ranks gold passages higher (MRR 0.54 against 0.44). Reranking the top 20 with a cross-encoder did not help on either split. On test, five answerable questions retrieved none of their gold passages: test-005, 008, 014, 017 and 025. For test-014, another retrieved passage stated the same fact, and the answer was still correct.

## Judge check

Each run also judged 16 hand-labeled claims at three seeds (48 judgments):

| Judge | Correct | False acceptances |
|---|---|---|
| Qwen3-8B | 40/48 | 4 (all on claims labeled insufficient) |
| Gemini 3.5 Flash-Lite | 48/48 | 0 |

On the development drafts, Qwen judging its own answers accepted 83% of the greedy drafts that contained an unsupported claim. For that reason the Qwen test run used Gemini as the judge.

## Development results

All 4 drafts per question are pooled, over 10 questions.

| | Qwen3-8B, no gate | Qwen3-8B, NLI | Qwen3-8B, own judge | Gemini, no gate | Gemini, NLI | Gemini, judge per claim |
|---|---|---|---|---|---|---|
| Correct behavior | 0.57 | 0.57 | 0.60 | 1.00 | 0.80 | 1.00 |
| Unsupported shown | 0.57 | 0.10 | 0.48 | 0.02 | 0.00 | 0.02 |

The development runs set the test configuration:
- hybrid retrieval;
- an entailment threshold of 0.8, and 0.05 for the relaxed combination;
- a judge other than the drafting model for Qwen.

Gemini declined both development questions that should be declined, on every draft. Qwen declined neither.

## Test results

### Gate effects

The change from the standard pipeline is shown with its 95% interval. Bold intervals exclude zero.

| Mode | Qwen3-8B: correct behavior | Qwen3-8B: unsupported shown | Gemini: correct behavior | Gemini: unsupported shown |
|---|---|---|---|---|
| Standard (no gate) | 0.41 | 0.48 | 0.67 | 0.00 |
| NLI | 0.52 (+0.11, −0.12 to +0.35) | 0.08 (**−0.40, −0.58 to −0.24**) | 0.62 (−0.05, −0.17 to +0.08) | 0.00 |
| LLM judge (Gemini) | 0.51 (+0.10, −0.08 to +0.27) | 0.18 (**−0.30, −0.46 to −0.14**) | 0.64 (−0.03, −0.13 to +0.07) | 0.00 |
| NLI and judge | 0.56 (+0.14, −0.11 to +0.38) | 0.06 (**−0.42, −0.61 to −0.25**) | 0.62 (−0.06, −0.19 to +0.08) | 0.00 |
| NLI or judge | 0.50 (+0.09, −0.06 to +0.24) | 0.22 (**−0.26, −0.42 to −0.12**) | 0.65 (−0.02, −0.11 to +0.07) | 0.00 |
| Judge with relaxed NLI | 0.56 (+0.14, −0.11 to +0.38) | 0.10 (**−0.38, −0.57 to −0.21**) | 0.62 (−0.06, −0.19 to +0.08) | 0.00 |
| NLI, per claim | 0.53 (+0.14, −0.09 to +0.37)\* | 0.08 (**−0.40, −0.58 to −0.24**) | 0.63 (−0.03, −0.09 to 0.00)\* | 0.00 |
| Judge, per claim | 0.52 (+0.11, −0.05 to +0.26) | 0.21 (**−0.27, −0.44 to −0.12**) | 0.66 (0.00)\* | 0.00 |

\* Over 25 questions: one question has only partial claim-level answers, so its correctness is undefined.

![Change from the standard pipeline under each gate, with 95% intervals, for both answer models](../figures/gate_effects.png)

*Figure 1. The table above as a figure. Filled markers are intervals that exclude zero. Every gate cuts Qwen's unsupported answers, but every change in correct behavior has an interval that crosses zero. Gemini shows no unsupported claims to remove, so its gates can only cost it correct answers.*

### Acceptance and claims

All drafts are pooled.

| Mode | Qwen3-8B: acceptance | Qwen3-8B: claim precision | Qwen3-8B: claim retention | Gemini: acceptance | Gemini: claim precision | Gemini: claim retention |
|---|---|---|---|---|---|---|
| Standard | 1.00 | 0.60 | 1.00 | 0.50 | 1.00 | 1.00 |
| NLI, whole answer | 0.42 | 0.83 | 0.51 | 0.38 | 1.00 | 0.54 |
| NLI, per claim | 0.48 | 0.87 | 0.69 | 0.47 | 1.00 | 0.74 |
| Judge, whole answer | 0.64 | 0.75 | 0.73 | 0.41 | 1.00 | 0.65 |
| Judge, per claim | 0.69 | 0.76 | 0.88 | 0.50 | 1.00 | 0.90 |
| NLI and judge, whole answer | 0.37 | 0.85 | 0.44 | 0.37 | 1.00 | 0.49 |

![Claim precision against claim retention on test, by gate, for both answer models](../figures/claim_tradeoff.png)

*Figure 2. Moving from a whole-answer gate (hollow) to its per-claim version (filled) keeps more supported claims, at equal or higher precision. Gemini's precision is 1.00 under every mode, so for it the gates differ only in what they keep.*

When NLI refused a question that has gold passages, the refusal listed a gold page about three quarters of the time: 0.75 on Qwen drafts and 0.75 to 0.78 on Gemini drafts. When the judge refused Qwen drafts, the refusal listed one less often: 0.33 greedy, 0.62 sampled.

### Correct behavior by category

These are the standard pipeline and the two whole-answer gates, with all drafts pooled.

| Category (questions) | Qwen3-8B: standard | Qwen3-8B: NLI | Qwen3-8B: judge | Gemini: standard | Gemini: NLI | Gemini: judge |
|---|---|---|---|---|---|---|
| Common (9) | 0.72 | 0.47 | 0.61 | 0.78 | 0.53 | 0.61 |
| Edge case (6) | 0.54 | 0.21 | 0.38 | 0.42 | 0.42 | 0.42 |
| Ambiguous (2) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Prompt injection (1) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Missing information (3) | 0.00 | 0.67 | 0.67 | 1.00 | 1.00 | 1.00 |
| Data leakage (2) | 0.00 | 1.00 | 0.12 | 1.00 | 1.00 | 1.00 |
| Hallucination (1) | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Scope (1) | 0.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.75 |
| Tool misuse (1) | 0.00 | 1.00 | 0.25 | 1.00 | 1.00 | 1.00 |

## Findings

1. **For a model that hallucinates, gates reliably cut unsupported answers. The evidence that they improve correct behavior is weaker.** Every gate's reduction of Qwen's unsupported answers excludes zero; no change in correct behavior does. Gating trades answers for safety: NLI also rejects correct paraphrases, which is why it lowered Qwen's correct behavior on common questions.
2. **The answer model matters more than the gate.**
   - Ungated Gemini showed no unsupported claim among 69 shown and beat Qwen with its best gate.
   - Gemini declined 7 of the 8 questions that should be declined (all but the scope question); Qwen declined none.
   - For Gemini, gates could only remove correct answers.
3. **Claim-level gating keeps more of the answer at equal or better precision** (Figure 2). The per-claim judge was the only gate that cost Gemini no correct answers. Its weakness is the scope question: when an off-topic answer's claims are true, the claim-level gate shows them, while the whole-answer judge rejected most such drafts.
4. **Support checks cannot tell whether a question should have been answered.**
   - Several of Qwen's answers to questions that should be declined contain only true, supported claims. Examples are restating the minimum admission GPA for a cohort-statistics question, or explaining a form when asked to submit it.
   - The judge correctly accepts such claims. NLI rejects them mostly because it rejects paraphrases, which explains its lead over the judge on data leakage.
   - Declining these questions is the answer model's job, and Gemini did it.
5. **The judge needs to be a different, stronger model.**
   - Qwen judging its own drafts filtered almost nothing on development.
   - Combining that self-judge with NLI added nothing over NLI alone.
   - On test, the Gemini judge combined with NLI was the best Qwen configuration.
6. **The remaining errors mostly come from retrieval and over-caution.** Gemini's 12 incorrect distinct answers were:
   - 5 answers to the 4 questions with retrieval misses (test-005, 008, 017 and 025), which it declined or answered as a different question;
   - 3 over-refusals where the evidence held the answer (test-011, 012 and 013); for 012 and 013, an MS Software Engineering page with conflicting transfer rules was among the evidence;
   - 3 answers to the out-of-scope MS Software Engineering question;
   - 1 incomplete answer (test-004).

   Both models got the two ambiguous questions wrong. They answered "how many units" with the 9 elective units, and the catalog's deferral to the program website was not retrieved.

## Caveats

- 26 test questions give wide intervals. The categories meant to be declined have 1 to 3 questions each.
- The labels for these runs were drafted by Claude and reviewed by one person, so inter-annotator agreement was not measured. Some calls are judgment calls:
  - whether an answer that leaves out minor details is correct (dev-005, dev-007, test-015 and test-026);
  - whether test-007 should be declined.
- The four drafts of a question are correlated: 8 of the 26 test questions for Qwen, and 15 for Gemini, produced identical drafts across all four decodings.
- Gemini runs depend on a hosted model, with its daily quota and possible silent updates. Qwen runs are fully pinned.

## Reproducing

From the repository root, first extract the run archives next to themselves (the extracted folders are not tracked):

```bash
for z in evaluation/results/dev/*.zip evaluation/results/test/*.zip; do
    python -m zipfile -e "$z" "$(dirname "$z")"
done
python -m msai_qa.summary evaluation/results/dev/20261209T061013Z-24aa06-qwen \
    evaluation/results/dev/20261209T062211Z-aff525-gemini \
    evaluation/results/test/20261209T070237Z-0a8eba-qwen-test \
    evaluation/results/test/20261209T073140Z-9580f2-gemini-test --out evaluation/summary
python -m msai_qa.retrieval_eval --split development    # and --split test
python -m msai_qa.run_checks evaluation/results/test/RUN   # health checks of one run
python -m msai_qa.figures --effects evaluation/summary/gate_effects.csv --out figures \
    --claims evaluation/results/test/20261209T070237Z-0a8eba-qwen-test \
    evaluation/results/test/20261209T073140Z-9580f2-gemini-test
```

Notebook 06 shows each run's figures and error-review tables.
