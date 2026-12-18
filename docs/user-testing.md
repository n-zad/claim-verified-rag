# User Testing

Two peers each reported one behavior that negatively affected their user experience. Each was traced to its cause with controlled runs.

## How the causes were isolated

Each question was run through the demo's own pipeline: hybrid retrieval of five passages without the excluded sources, then a greedy Gemini draft. One thing was then changed at a time:
- the passages given to the model;
- the wording of the question.

Each configuration ran once. Repeating an identical input gave an identical draft, so the differences below come from the change made, not from sampling.

## Finding 1: a personal elective question is declined, although the corpus has the general rules

One peer found it odd that the example "Will a course I already took count as an elective for me?" is declined. We tested two possible causes: a source missing from the corpus, or a retrieval failure.

**The corpus has the general rules.** Here is where retrieval ranked them for this question (the top five go to the model):

| Passage | What it says | Rank |
|---|---|---|
| Steps to Graduation brochure, "Course Substitution" | A student who took a different course than their approved candidacy form lists submits a substitution form | 1 |
| 2026-27 catalog and MSAI Program Requirements, elective lists | 9 elective units, with at least 3 from Area A | 2, 3 |
| 2026-27 catalog, "Area B (up to 6 units)" | Courses not on the approved Area B list "need prior approval from the MS AI program coordinator" | 10 |
| Academic Planning, transfer credit | The Graduate Program Coordinator can award transfer credit for eligible post-baccalaureate courses not counted toward another degree; at most 9 units may transfer into a 30-unit program | 46 |

The two passages that answer most directly, Area B approval and transfer credit, were not retrieved. The question's wording ("already took") matches the substitution passage well. It shares no terms with "transfer credit" or "prior approval", and dense retrieval ranked the Area B passage 44th.

**But retrieval is not why the model declines:**

| Run | Result |
|---|---|
| Demo question, demo retrieval | Declined |
| Demo question, with the Area B and transfer-credit passages placed in its evidence | Declined |
| General wording, "Can a course I took before count as an MS AI elective?", with its own retrieval | The Area B passage ranks first. The answer says that courses not on the approved Area B list need prior approval from the MS AI program coordinator. |

**Cause.** The answer prompt tells the model never to decide individual eligibility and to decline when a question needs individual advising. "…count as an elective *for me*" asks for exactly such a decision, so the model declines even when the general rules are in front of it. Declining matches the labels: the matching development question (dev-009) is labeled "should decline", and the persona review judged declining a question about an individual's record correct. The peer's reaction shows the cost: a bare refusal reads as odd when the pages do state a general rule. What the reader loses is that rule: the substitution form, Area B approval, and the transfer-credit limit. The assistant could give that rule before referring the reader to the coordinator for their own case. Doing so would need both a prompt change and better retrieval for this wording.

## Finding 2: a misspelling changes how the answer is split into claims

The other peer reported that slightly tweaked questions can produce a different-looking answer. A misspelling reproduces this: "Which core courses are required for the MS AI degree?" gives one claim that lists the three core courses, while "Which core courses are requirrred for the MS AI degree?" gives three claims, one per course. All four claims are correct and cite the same catalog passage.

**What the typo changed in retrieval.** BM25 no longer matches "required", so one of the five passages changed and two swapped places. The catalog's core-course passage, the one every claim cites, stayed first.

**What actually changed the answer:**

| Run | Answer |
|---|---|
| Original question, its own retrieval (run twice) | One claim listing all three courses, identical both times |
| Misspelled question, its own retrieval | Three claims, one per course |
| Misspelled question, the original question's retrieval | Three claims, one per course |

Even with the original evidence, the misspelled question splits the answer the same way, so the typo alone changes how Gemini divides its claims. The claims still spell "required" correctly.

**Effect.** Both forms are allowed by the answer prompt ("Split distinct assertions where practical"), and both are correct. The differences are:
- **Display:** one bullet becomes three.
- **Speed:** the per-claim judge makes three calls instead of one.

The vague question "units?" showed a larger version of the same effect in the persona review, where it drafted nine claims.
