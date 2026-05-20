## Student survey — 2525SEM2 (evasys, May 2026)

n=10 responses, 25 enrolled (40 % response rate)

### Quantitative scores (5 = Definitely Agree, 1 = Definitely Disagree)

| Item | Mean | Median |
|---|---|---|
| Relevance to programme | 4.8 | 5 |
| Workload manageable | 4.6 | 5 |
| Assessments contributed to knowledge/skills | 4.4 | 5 |
| Understood assessment requirements | 4.3 | 4.5 |
| Diverse range of perspectives | 4.2 | 5 |
| Received useful feedback | 4.1 | 4.5 |
| Module engaging | 3.9 | 4 |
| Module well organised | 4.0 | 4 |
| Staff good at explaining things | 3.7 | 4 |
| Teaching methods suited different learning styles | 3.3 | 4 |
| **Blackboard resources supported learning** | **3.2** | **3.5** |

### Qualitative themes

**Valued:**
- Lecturer engagement and helpfulness
- Yuja recordings of all lectures — described as "VERY helpful" for the assignment
- Coding element initially daunting but ultimately worthwhile
- Public health content and cross-module connections (links with Orla's module noted)
- Assignment developed transferable skills (data analysis, presenting) useful for placement and final year

**Improvement suggestions:**
- Jupyter notebooks lack visual structure — "big blocks of text", no slides or images; students struggled to navigate and engage
- Assessment brief was not on Blackboard 13 days before the deadline — one student had to contact the convenor to get information; this is a significant organisation complaint
- Weekly materials did not align with the teaching schedule (e.g. 1.08 covered in week 5 but no week 6 material visible without the GitHub link)
- Notebook links were hard to find in Blackboard learning materials
- Concepts explained too quickly; more thorough explanations requested
- More contact hours desired; content felt rushed

### Actions for 2026/27
- Post assessment briefs on Blackboard at the start of term
- Improve Blackboard structure: ensure notebooks are directly linked week by week
- Add more visual elements (diagrams, graphics) to notebooks — see also general comments below

---

## Tutor/reviewer notes

- More graphics to illustrate concepts, e.g. data transformation
- Better explanation of regression

1.08 should be split in two - one basic, one advanced section
Suggestion:

Start with three different questions:
-.linear, binary, time to event

How can they be measured?
Linear is trivial
Explain OR/RR and logit and differences
Explain hazard

Then go to regression (as they are essentially all the same)

Interpretation of results 
Scarp everything else

Needs to include
Concept of logit
Concept of regression (including diagnostic)
Concept of censoring

Close with counterfactuals 

Have additional notebook with advanced material



1.09 - 1.09 mention collider and mediator, but not more, brief interaction

Better Mediator example: show slat~CBF as well

1.10 - MICE results not shown in comparison table; differences are quite small
- missing data: Bayesian should be separate - this is about a new technique, not missing data

Missing data should be more dramatic

Assessment 1B – Notebook design: preview mode visibility (2025/26)
One student began work in PREVIEW mode and was misled by a coincidental repetition of their population name ("gentle-zephyr") into believing their dataset was stable across sessions. The baseline characteristics table appeared identical on both runs (expected, given n=2000 and stable marginal distributions), but regression outputs differed, causing confusion and a marking concern query.
Changes to consider for 2026/27:

Add a prominent visual warning (e.g. a bold red print statement or displayed HTML banner) when the notebook is running in PREVIEW mode, making clear that work should not begin until the release date.
Consider printing the release date explicitly in the student-facing prose, not only in the console output.
Optionally shorten the 60-day preview window, which is longer than necessary and increases the risk of students starting prematurely.

The underlying logic is sound; the issue is solely one of communication.


Better explanation of disability weights and the different methods they are derived. Also make clearer whether they're 1-0 or 0-1


Assessment 1:
marks are still too high - so it should be more challenging
- DAG should not be free drawing, but based on information (either given to students or they need to get it from literature)
- interpretation of results is too vague to get good data

Sugar and Salt campaigns should be lectures

