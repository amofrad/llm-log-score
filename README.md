# Beyond a Single Answer: Proper Scoring of LLM Uncertainty

Code and results for:

> *Beyond a Single Answer: Proper Scoring of LLM Uncertainty*
>
> Ali Kaazempur-Mofrad, Xiaowu Dai, and Xuming He

## Overview

The paper studies probability reports that list candidate answers and assign
probabilities to each candidate and to IDK, the event that none of the listed
answers is correct. One report supports report-based decisions (**RBD**), which
answer with the top candidate when its probability reaches a threshold, and
top-*p* sets of alternatives, without another model query.

We evaluate Gemini 4 Hydrogen, Claude Sonnet 5.5, and GPT-6.1 Terra on 4,000
factual questions, 1,000 each from TriviaQA, PopQA, SimpleQA Verified, and
HotpotQA. RBD is compared with **error-penalty prompting (EPP)**, which scores
+1 for a correct answer, −L for an incorrect answer, and 0 for abstention, with a
single answer and its stated probability of being correct, with self-consistency
and semantic-entropy reject options, and with two separate decision models (Jev
and the OpenAI Decisions API) applied to the candidates of each report.

## Reproduce the paper results

Use Python 3.12 or newer. The graded responses are included, so reproduction
requires no API credentials or model queries. The package versions in
`requirements.txt` reproduce the bootstrap intervals exactly; other NumPy versions
can draw different resamples.

```bash
python -m pip install -r requirements.txt
python analysis/reproduce_all.py
```

This takes a few minutes and writes the figures (PDFs with the data they plot) to
[`results/figures/`](results/figures/), Supplementary Tables 2–9 as CSV to
[`results/tables/`](results/tables/), and the values quoted in the text to
[`results/text_values.csv`](results/text_values.csv). Fig. 1 is a supplied
schematic. Bootstrap and random-split analyses use fixed seeds. The figures use TeX
Gyre Heros when it is installed (as with a TeX distribution) and otherwise
Helvetica, Arial, or Matplotlib's default font. Use `--out-dir PATH` to write the
outputs elsewhere.

## Repository contents

```text
llm-log-score/
├── data/                         Benchmark questions
│   ├── prepare.py                Sample the questions from the public datasets
│   └── *.jsonl                   1,000 questions per benchmark; replication.jsonl, the repeated-report subset
├── runner/                       Data collection
│   ├── run.py                    Probability reports, EPP responses, and single answers
│   ├── prompts.py                Prompts
│   ├── answers.py                Response parsing and fixed string rules for answers
│   ├── clients.py                API clients and response cache
│   └── batch.py                  Provider Batch APIs
├── grading/
│   ├── grade.py                  Grading rubric and grader
│   └── group.py                  Grouping of answers by meaning
├── decision_models/
│   ├── requests.py               Requests built from each report's candidates
│   └── run.py                    Jev and the OpenAI Decisions API
├── analysis/
│   ├── reproduce_all.py          All figures, tables, and quoted values
│   ├── common.py                 Data loading, answer groups, scores, statistics, and figure style
│   ├── decisions.py              RBD and the comparison methods
│   ├── sets.py                   Top-p sets and conformal prediction sets
│   ├── calibration.py            Calibration and error-controlled thresholds
│   ├── decision_models.py        Decision models' probabilities and EPP choices
│   └── robustness.py             Repeated reports, rho, and scoring guidance
├── results/
│   ├── responses/                Graded responses, one folder per model
│   ├── groups/                   Answer groups
│   ├── decision_models/          Requests and responses of the decision models
│   ├── figures/                  Figures and the data they plot
│   ├── tables/                   Supplementary Tables 2–9
│   └── text_values.csv           Values quoted in the text
├── README.md
└── requirements.txt
```

## Data

Each model's folder in `results/responses/` (`gemini4hydrogen`, `sonnet55`,
`gpt61terra`) holds compressed JSONL files with one record per question, in the
order of the question files:

| File | Contents |
|---|---|
| `reports.jsonl.gz` | Probability report at ρ = 0.5 (main analysis) |
| `epp_L0.jsonl.gz`, `epp_L3.jsonl.gz`, `epp_L6.jsonl.gz` | 20 EPP responses at L = 0, 3, 6 |
| `single_answer.jsonl.gz` | Single answer with its stated probability of being correct |
| `reports_linear.jsonl.gz`, `reports_none.jsonl.gz` | Reports under the linear score and with no stated rule |
| `reports_rho0.1.jsonl.gz`, `reports_rho0.9.jsonl.gz` | Reports at ρ = 0.1 and 0.9 (GPT-6.1 Terra) |
| `replication.jsonl.gz` | 20 reports for each of 1,000 questions (`replicate` 0 is the main report) |

Report records list `candidates` (answer, points, probability, and grade:
`correct`, `incorrect`, or `not_attempted` for IDK and non-answers) with the parse
status, the raw response, and token counts. EPP records list the distinct
`answers` with their counts and grades, the numbers of `correct`, `incorrect`, and
`abstain` responses, and the 20 raw responses.

`results/groups/main.jsonl.gz` gives the groups of answers with the same meaning
in each report (`source: report`) and among the EPP responses at L = 0
(`source: epp_L0`); the analyses combine the entries of a group into one candidate.
`results/groups/robustness.jsonl.gz` gives the groups formed over all repeated
reports of a question (`set: replication`) or over its reports under the different
prompts (`set: prompts`). `results/decision_models/` holds the requests sent to the
decision models and their responses without (`plain`) and with the EPP rule (`L3`,
`L6`).

## Figures and tables

| Paper | File in `results/` | Source in `analysis/` |
|---|---|---|
| Fig. 1 | `figures/Fig1_Concept.pdf` (schematic) | |
| Fig. 2, Supplementary Figs. 1–2 | `figures/Fig2_Decisions.pdf`, `FigS1_Decisions_pooled.pdf`, `FigS2_RejectOptions.pdf` | `decisions.py` |
| Fig. 3, Supplementary Figs. 3–4 | `figures/Fig3_Sets.pdf`, `FigS3_Sets_pooled.pdf`, `FigS4_Conformal.pdf` | `sets.py` |
| Figs. 4–6, Supplementary Figs. 5–7 | `figures/Fig4_Calibration.pdf`, `Fig5_ErrorControl.pdf`, `Fig6_IDK.pdf`, `FigS5_Reliability.pdf`, `FigS6_Calibration_pooled.pdf`, `FigS7_ErrorControl_pooled.pdf` | `calibration.py` |
| Supplementary Figs. 8–10 | `figures/FigS8_Replication.pdf`, `FigS9_RhoSensitivity.pdf`, `FigS10_PromptSensitivity.pdf` | `robustness.py` |
| Supplementary Tables 2–4, 6 | `tables/TableS2_PerBenchmarkGains.csv`, `TableS3_DecisionScores.csv`, `TableS4_MatchedAccuracy.csv`, `TableS6_TokenCosts.csv` | `decisions.py` |
| Supplementary Table 5 | `tables/TableS5_SetOutcomeIntervals.csv` | `sets.py` |
| Supplementary Tables 7–8 | `tables/TableS7_IsotonicCalibration.csv`, `TableS8_ErrorControlSplits.csv` | `calibration.py` |
| Supplementary Table 9 | `tables/TableS9_DecisionModelsEPP.csv` | `decision_models.py` |

Supplementary Tables 1 and 10 (methods comparison and model identifiers) are not
computed. The CSVs keep full precision. `python analysis/reproduce_all.py --only
sets calibration` regenerates the outputs of the named modules only.

## Collect or grade new responses

The pipeline that produced `results/` runs in this order (API keys:
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `TYPESAFE_API_KEY`; Google
Cloud credentials and `GOOGLE_CLOUD_PROJECT` for DeepSeek V4.1 Flash on Vertex AI):

```bash
python data/prepare.py                                           # questions
python runner/run.py reports --model gpt61terra --out results/responses/gpt61terra/reports.jsonl.gz
python runner/run.py epp --model gpt61terra --penalty 3 --out results/responses/gpt61terra/epp_L3.jsonl.gz
python grading/grade.py results/responses/gpt61terra/*.jsonl.gz  # grades
python grading/group.py main                                     # answer groups
python decision_models/requests.py
python decision_models/run.py jev                                # and --penalty 3, --penalty 6; openai
```

`python runner/run.py --help` lists the other collections (`single-answer`,
`--rule`, `--rho`, `--replicates`). With `--collect`, requests go through the
provider's Batch API with `runner/batch.py`. Responses are cached in
`results/cache/`, so interrupted runs resume. The model settings (low reasoning
effort for all three models; temperature 1 for Gemini 4 Hydrogen; output-token
limits) are in `runner/run.py`.

The shipped groups are those used in the paper; `grading/group.py robustness`
forms the groups of the robustness analyses after the main groups.
