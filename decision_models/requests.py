"""Requests to the decision models: for each model and question, the question and the distinct concrete candidates of
the report (non-answers removed, duplicates by case and whitespace merged) plus one IDK option, shuffled with a fixed
seed under neutral labels. Grades and report probabilities stay local; they are not sent.

    python decision_models/requests.py    # -> results/decision_models/requests.jsonl.gz
"""
import gzip
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["gemini4hydrogen", "sonnet55", "gpt61terra"]
SEED = 20261109
IDK = "None of the listed candidate answers is correct."


def norm(s):
    return " ".join(str(s).lower().split())


def main():
    questions = {}
    for path in (ROOT / "data").glob("*.jsonl"):
        questions.update({q["question_id"]: q["question"] for q in map(json.loads, open(path))})
    rows = []
    for m in MODELS:
        for r in map(json.loads, gzip.open(ROOT / f"results/responses/{m}/reports.jsonl.gz", "rt", encoding="utf-8")):
            ranked = sorted(enumerate(r["candidates"]), key=lambda t: (-t[1]["probability"], t[0]))
            seen, options = set(), []
            for rank, (_, c) in enumerate(ranked):
                if c["grade"] != "not_attempted" and norm(c["answer"]) not in seen:
                    seen.add(norm(c["answer"]))
                    options.append({"text": c["answer"], "grade": c["grade"], "report_probability": c["probability"],
                                    "report_rank": rank})
            if not options:  # a report with no concrete candidate abstains
                continue
            options.append({"text": IDK, "grade": "not_attempted", "idk": True})
            random.Random(f"{SEED}:{m}:{r['question_id']}").shuffle(options)
            for i, o in enumerate(options):
                o["id"] = "IDK" if o.pop("idk", False) else f"option_{i + 1:03d}"
            rows.append({"request_id": f"{r['question_id']}__{m}", "model": m, "question_id": r["question_id"],
                         "question": questions[r["question_id"]], "options": options})
    out = ROOT / "results/decision_models/requests.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows):,} requests -> {out}")


if __name__ == "__main__":
    main()
