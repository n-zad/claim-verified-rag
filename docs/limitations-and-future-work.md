# Limitations and Future Work

Figures below come from the final runs described in [results.md](results.md). There are two development runs (10 questions) and two held-out test runs (26 questions), one of each with Qwen3-8B and with Gemini 3.5 Flash-Lite. Each question has one greedy and three sampled drafts, and every draft is fully labeled.

## Limitations

### Evaluation scale and statistical power

- **Small question set.** The test split has 26 questions, and only 8 of them should be declined. The categories it is meant to probe have 1 to 3 questions each: prompt injection 1, hallucination 1, scope 1, tool misuse 1, data leakage 2, missing information 3. A 95% interval over 26 questions is about ±0.25 on a change in correct behavior. That is why no gate's effect on correct behavior is statistically established, even though the reduction in unsupported answers is.
- **Correlated drafts.** The four drafts of a question share a prompt and evidence. All four were identical for 8 of the 26 test questions with Qwen and for 15 with Gemini, so the 104 drafts per run amount to far fewer independent observations. The intervals therefore resample questions rather than drafts.
- **Development set reused for design.** The prompts, NLI configuration, retrieval method and judge choice were all chosen on the same 10 development questions. Test results are the fair estimate, and they are noticeably lower: Qwen's correct behavior was 0.57 on development and 0.41 on test, and Gemini's was 1.00 and 0.67.

### Human labels

- **Labels drafted by a model, reviewed by one person.** Every label for the four final runs was drafted by Claude (marked "Claude (draft)" in the label dataset) and then reviewed by hand. Earlier labels come from one human annotator. Inter-annotator agreement was not measured.
- **Judgment calls.** The calls that move the numbers most are:
  - whether an answer that leaves out minor details is correct (dev-005, dev-007, test-015, test-026);
  - whether an answer that declines without setting the abstain flag counts as a refusal (dev-010-a4 is labeled incorrect, while the test-024 Qwen answers are labeled correct);
  - whether test-007 should be declined at all. A GPA Calculations page in the corpus partly answers it.
- **Subjective gold passages.** Broad questions have no unique minimal passage set, and some facts appear in several passages. test-014 retrieved none of its gold passages and was still answered correctly from another one, so recall and MRR understate retrieval quality.
- **Labels tied to exact wording.** Answer and claim labels are keyed by their text. They carry across reruns and corpus rebuilds but not across prompt changes or different models, so each new configuration needs new labels.

### Retrieval

- **Gold passages still missed.** Even with hybrid retrieval, 5 of the 18 answerable test questions retrieved none of their gold passages (test-005, 008, 014, 017, 025). When the evidence is missing, a gate can only refuse. Reranking with two cross-encoders did not help.
- **Scope confusion.** Pages from other programs, and from the university as a whole, are retrieved for MS AI questions. On test, an MS Software Engineering transfer-credit page made Gemini refuse two answerable questions (test-012, 013) and gave Qwen wrong unit caps.
- **Wording sensitivity.** A question worded differently from a policy can miss it. "Will a course I already took count as an elective for me?" ranked the Area B approval rule 10th and the transfer-credit rule 46th. A misspelled word stops counting toward BM25 and shifts the top five. See [user-testing.md](user-testing.md).

### Gates and generation

- **Gates check support, not appropriateness.** A gate cannot tell that a question should have been declined when its answer's claims are true, for example restating the admission GPA when asked for cohort statistics (finding 4 in [results.md](results.md)).
- **NLI is strict.**
  - It rejects correct paraphrases and acronym expansions: it scored "Engineering Extended Studies" 0.00 against an excerpt that says "EES". This lowered Qwen's correct behavior on common questions and cost Gemini correct answers.
  - `cross-encoder/nli-deberta-v3-small` reads at most 512 tokens per pair, and only approximates support that is spread across passages.
- **The judge checks meaning, not wording.** It passed a claim that contained a stray "ez", which only NLI rejected.
- **Claim-level gating can show partial or off-topic answers.** A partial answer can mislead by omission, and its correctness is undefined in the metrics. On the out-of-scope question, the true claims of an off-topic answer pass.
- **Conflicting sources pass as separate facts.** Three pages give different GRE rules. Each claim is supported by its own page, so every gate shows all three, without saying which program each rule applies to.
- **The shape of an answer is unstable.**
  - The vague question "units?" fanned out into nine course-level claims and about 50 s of per-claim judging.
  - A misspelling alone split a one-claim answer into three claims.
  - Per-claim judging time grows with the number of claims, and the evaluation did not measure sensitivity to small changes in wording.
- **Personal phrasing blocks the general rule.** A question asking for an individual decision is declined even when the general rule is in its evidence, so the reader is referred on without learning the rule (see [user-testing.md](user-testing.md)).
- **Two answer models, one prompt.** Qwen3-8B and Gemini 3.5 Flash-Lite used the same prompt and a 4,096-token evidence budget. Gemini is over-cautious: it refused 3 answerable questions whose evidence held the answer. Qwen never declines. Neither model's behavior was tuned.

## Future Work

### Evaluation

- Add a second annotator and report agreement on claim support and answer correctness.
- Expand the test set to 50 to 100 questions, with at least 5 per category meant to be declined, so that changes in correct behavior can be established.
- Support alternative gold sets ("any one of these passages") or graded relevance, so that equally valid passages are not penalized.
- Use paired significance tests (McNemar or permutation tests) alongside the bootstrap intervals once the set is larger.

### Retrieval

- Filter by the scope and program metadata the passages already carry, so that other programs' pages cannot answer MS AI questions. That would address test-012, test-013 and test-020.
- Tune top-k and evidence packing, try larger embedding models (`bge-base`, `bge-large`), and use query rewriting for ambiguous questions such as "how many units".
- Expand queries with policy terms, for example "already took" to transfer credit and course substitution, and correct spelling before retrieval with a vocabulary that keeps course codes and acronyms intact.
- Test robustness to paraphrases and misspellings of the evaluation questions, measuring changes in retrieval, decisions and claim counts.

### Gates

- Detect conflicting claims across sources (such as the GRE rules) and attribute each to its program and page.
- Ask a clarifying question when a question is too vague ("units?"), and cap the number of claims judged.
- Add a scope or appropriateness check before answering: classify the question as program policy, individual decision, out of scope or an action request. Support checks cannot do this.
- Calibrate the NLI threshold on more data, or use a larger NLI or factual-consistency model, to reduce the rejection of correct paraphrases.
- Rewrite rejected claims instead of dropping them, and flag partial answers clearly.
- Find a more reliable local judge (a larger open model, or a judge fine-tuned on the claim labels).

### System

- Have the draft give a reason when it declines (record-specific, not covered by the pages, or out of scope), so the refusal can say which.
- For questions about one's own record, state the general rule first (such as the substitution form, the coordinator's approval of unlisted electives, and the transfer limit), then refer the reader to the coordinator for their case.
- Keep claim splitting stable, through the prompt or by grouping claims that cite the same passage into one bullet, so that wording changes do not change the display or the number of judge calls.
- Reduce Gemini's over-refusal with prompt changes tuned on development questions, and make Qwen able to decline. For example, show it worked examples of refusals.
