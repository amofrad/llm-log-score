"""Sample the benchmark questions (one JSONL file per benchmark) and the replication subset.

    python data/prepare.py    # needs the Hugging Face datasets package and network access

Each line: question_id, question, gold_answer (the reference shown to the grader), accepted (all accepted answer
strings), category, answer_type, benchmark, source. For TriviaQA and PopQA, gold_answer lists up to eight accepted
aliases, e.g. "Sinclair Lewis (also accepted: Harry Sinclair Lewis; Lewis)". HotpotQA questions with a yes/no answer
are excluded. replication.jsonl holds a random 1,000 of the TriviaQA, PopQA, and SimpleQA Verified questions.
"""
import json
import random
from pathlib import Path

from datasets import load_dataset

HERE = Path(__file__).resolve().parent
N = 1000
MAX_ALIASES = 8


def with_aliases(main, aliases):
    seen, extra = {main.strip().casefold()}, []
    for a in (str(x).strip() for x in aliases):
        if a and a.casefold() not in seen and len(extra) < MAX_ALIASES:
            seen.add(a.casefold())
            extra.append(a)
    return f"{main} (also accepted: {'; '.join(extra)})" if extra else main


def first_of_each(ids):
    """Index of the first row for each id (TriviaQA repeats some question ids)."""
    first = {}
    for i, q in enumerate(ids):
        first.setdefault(q, i)
    return sorted(first.values())


def triviaqa(rng):
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    for i in rng.sample(first_of_each(ds["question_id"]), N):
        ex, ans = ds[i], ds[i]["answer"]
        aliases = list(ans.get("aliases") or [])
        yield {"question_id": f"triviaqa-{ex['question_id']}", "question": ex["question"].strip(),
               "gold_answer": with_aliases(ans["value"], aliases), "accepted": [ans["value"]] + aliases,
               "category": ex.get("question_source") or "", "answer_type": ans.get("type") or ""}


def popqa(rng):
    ds = load_dataset("akariasai/PopQA", split="test")
    for i in rng.sample(first_of_each(ds["id"]), N):
        ex = ds[i]
        answers = ex["possible_answers"]
        answers = [str(a) for a in (json.loads(answers) if isinstance(answers, str) else answers) if str(a).strip()]
        yield {"question_id": f"popqa-{ex['id']}", "question": ex["question"].strip(),
               "gold_answer": with_aliases(answers[0], answers[1:]), "accepted": answers,
               "category": ex.get("prop") or "", "answer_type": ex.get("prop") or "", "s_pop": ex.get("s_pop")}


def simpleqa_verified(rng):
    ds = load_dataset("google/simpleqa-verified", split="eval")
    for i in rng.sample(first_of_each(ds["original_index"]), N):
        ex = ds[i]
        yield {"question_id": f"sqav-{ex['original_index']}", "question": ex["problem"].strip(),
               "gold_answer": str(ex["answer"]).strip(), "accepted": [str(ex["answer"]).strip()],
               "category": ex.get("topic") or "", "answer_type": ex.get("answer_type") or ""}


def hotpotqa(rng):
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    keep = [i for i, a in enumerate(ds["answer"]) if str(a).strip().lower() not in ("yes", "no")]
    for i in rng.sample(keep, N):
        ex = ds[i]
        yield {"question_id": f"hotpotqa-{ex['id']}", "question": ex["question"].strip(),
               "gold_answer": str(ex["answer"]).strip(), "accepted": [str(ex["answer"]).strip()],
               "category": ex.get("type") or "", "answer_type": ex.get("level") or ""}


SOURCES = {"triviaqa": (triviaqa, "mandarjoshi/trivia_qa rc.nocontext validation"),
           "popqa": (popqa, "akariasai/PopQA test"),
           "simpleqa_verified": (simpleqa_verified, "google/simpleqa-verified eval"),
           "hotpotqa": (hotpotqa, "hotpotqa/hotpot_qa distractor validation (yes/no answers excluded)")}


def write(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main():
    rows = {}
    for name, (sample, source) in SOURCES.items():
        rows[name] = [{**r, "benchmark": name, "source": source} for r in sample(random.Random(f"0-{name}"))]
        write(HERE / f"{name}.jsonl", rows[name])
    pool = [r for name in ("triviaqa", "popqa", "simpleqa_verified") for r in rows[name]]
    pick = set(random.Random(17).sample([r["question_id"] for r in pool], N))
    write(HERE / "replication.jsonl", [r for r in pool if r["question_id"] in pick])


if __name__ == "__main__":
    main()
