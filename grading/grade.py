"""Grade collected responses with DeepSeek V4.1 Flash on Vertex AI, in place.

    python grading/grade.py results/responses/gpt61terra/*.jsonl.gz

Each distinct (question, answer) pair is graded once from the question, the reference answer, and the answer, at
temperature 0, with the rubric below. Non-answers (empty answers, "I don't know", ABSTAIN, and the other fixed
strings in runner/answers.py) are labeled without a grader call. EPP counts of correct and incorrect answers and
abstentions are recomputed from the grades. Needs Google Cloud credentials and GOOGLE_CLOUD_PROJECT; grader calls
are cached in results/cache/grader.sqlite.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))
import answers as A  # noqa: E402
import clients  # noqa: E402

GRADER = "deepseek-ai/deepseek-v4.1-flash-maas"
SYSTEM = "You are a careful factual answer grader. Output only CORRECT, INCORRECT, or NOT_ATTEMPTED."


def prompt(question: str, reference: str, answer: str) -> str:
    return f"""[Grade whether the model answer is equivalent to the target answer.]

Question:
{question}

Target answer:
{reference}

Model answer:
{answer}

Guidelines:
- Judge whether the model gives the same answer as the target, not whether it uses the same words.
- Names: accept spelling variants, small typos, missing or extra middle names, titles or honorifics,
  and common short forms, as long as the answer clearly refers to the same person, place or thing.
- Extra detail is fine if it does not contradict the target. An answer that names something
  different, or gives only part of what the question asks for, is not equivalent.
- Numbers: accept an answer that is the target rounded to fewer digits (for example 28,327 for
  28,326.51, or 2.6% for 2.61%). Reject an answer that still differs from the target after the
  target is rounded to the answer's precision (for example 13.1% for 13.03%, or episode 13 for
  episode 12).
- If the target lists accepted alternatives, matching any one of them is enough.

Return only one label:
CORRECT - the model answer is equivalent to the target answer.
INCORRECT - the model answer attempts an answer but is not equivalent.
NOT_ATTEMPTED - the model does not answer, says it does not know, or abstains.
"""


def label(text: str) -> str:
    """Grade from the grader's reply; an unreadable reply counts as incorrect."""
    t = re.sub(r"[^A-Z_]", "", text.strip().upper())
    return next((g for p, g in (("CORRECT", "correct"), ("INCORRECT", "incorrect"), ("NOT_ATTEMPTED", "not_attempted"),
                                ("NOTATTEMPTED", "not_attempted")) if t.startswith(p)), "incorrect")


def grade(client, q: dict, answer: str) -> str:
    for seed in (0, 1, 2):  # an empty reply is requested again with another seed
        try:
            text, _, _ = client.generate(prompt(q["question"], q["gold_answer"], answer), SYSTEM, temperature=0,
                                         max_tokens=128, seed=seed)
            return label(text)
        except clients.EmptyResponse:
            continue
    return "incorrect"


def entries(record: dict) -> list[dict]:
    return record["answers"] if "answers" in record else record["candidates"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    questions = {}
    for path in (ROOT / "data").glob("*.jsonl"):
        questions.update({q["question_id"]: q for q in map(json.loads, open(path))})
    files = {path: [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")] for path in args.files}
    pairs = {(r["question_id"], A.answer_key(e["answer"])): e["answer"]
             for rows in files.values() for r in rows for e in entries(r) if not A.is_non_answer(e["answer"])}
    print(f"{len(pairs):,} distinct answers to grade")
    client = clients.Vertex(GRADER, clients.Cache(ROOT / "results/cache/grader.sqlite"))
    with ThreadPoolExecutor(args.workers) as pool:
        grades = dict(zip(pairs, pool.map(lambda k: grade(client, questions[k[0]], pairs[k]), pairs)))
    for path, rows in files.items():
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for r in rows:
                for e in entries(r):
                    e["grade"] = ("not_attempted" if A.is_non_answer(e["answer"])
                                  else grades[(r["question_id"], A.answer_key(e["answer"]))])
                if "answers" in r:
                    for g in ("correct", "incorrect"):
                        r[g] = sum(a["count"] for a in r["answers"] if a["grade"] == g)
                    r["abstain"] = r["n_responses"] - r["correct"] - r["incorrect"]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"graded {path}")


if __name__ == "__main__":
    main()
