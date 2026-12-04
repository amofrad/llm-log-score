"""Group answers that differ only in wording (Supplementary Section "Grading and answer grouping").

    python grading/group.py main          # -> results/groups/main.jsonl.gz
    python grading/group.py robustness    # -> results/groups/robustness.jsonl.gz

main: for each model and question, the concrete candidates of the report and the distinct answers among the 20
EPP responses at L = 0, when there are at least two. robustness: the distinct answers (case, whitespace, and
surrounding punctuation ignored) that a question received across the 20 repeated reports ("replication"), or across
the reports under the different prompts ("prompts"); answers of the main reports keep their main groups.
DeepSeek V4.1 Flash (Vertex AI, temperature 0, thinking off) groups each list from the question and the answers
alone, without the reference answer or grades. Claude Opus 5.5 then checks every group with more than one answer
with the same prompt and splits it where its reply does. Needs GOOGLE_CLOUD_PROJECT and ANTHROPIC_API_KEY.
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
import clients  # noqa: E402

MODELS = ["gemini4hydrogen", "sonnet55", "gpt61terra"]
SYSTEM = "You group short answers to a question by meaning. Output only JSON."
INSTRUCTIONS = """Group the candidate answers that are different wordings of one and the same answer. Two answers
belong in the same group only if each implies the other: they name the same entity, number, date, or fact, and
differ only in wording, spelling, abbreviation, formatting, or added detail that does not change the answer.
Put answers in different groups whenever they differ in substance, even if both could be correct or they are
closely related: different people (for example, two co-authors of one book), different organizations (a company
and its parent company), different numbers or dates (even if close), different places, or a broader and a
narrower category (a species and the class it belongs to). For example, "Paris" and "Paris, France" belong
together, and so do "12" and "12 (a dozen)"; "New York City" and "Brooklyn", "inflation" and "hyperinflation",
and "1912" and "April 1912" belong apart. When in doubt, keep answers apart. Do not judge whether any answer is
correct.

Return exactly one JSON object that lists every number exactly once:
{"groups": [[1, 3], [2]]}"""


def prompt(question, answers):
    lines = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(answers))
    return f"Question: {question}\n\nCandidate answers:\n{lines}\n\n{INSTRUCTIONS}"


def parse(text, n):
    """Groups as 0-based index lists covering 0..n-1 exactly once, or None."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        groups = [[int(i) - 1 for i in g] for g in json.loads(m.group(0))["groups"] if g]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return groups if sorted(i for g in groups for i in g) == list(range(n)) else None


def ask(client, question, answers, max_tokens):
    """Groups from the model; a reply that does not list every answer once is requested again with another seed.
    One group per answer if no reply does."""
    for seed in (0, 1, 2):
        try:
            text, _, _ = client.generate(prompt(question, answers), SYSTEM, temperature=0, max_tokens=max_tokens,
                                         seed=seed)
        except Exception:  # noqa: BLE001  (an error is treated like an unreadable reply)
            continue
        groups = parse(text, len(answers))
        if groups is not None:
            return groups
    return [[i] for i in range(len(answers))]


def check(checker, question, answers, groups):
    """Each group with more than one answer, split where the checking model's grouping of it splits it."""
    out = []
    for g in groups:
        if len(g) == 1:
            out.append(g)
            continue
        out += [[g[i] for i in sub] for sub in ask(checker, question, [answers[i] for i in g], 2048)]
    return out


def norm(a):
    return re.sub(r"\s+", " ", str(a).strip().lower()).strip(" .,'\"")


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def concrete(record):
    return [c["answer"] for c in record["candidates"] if c["grade"] != "not_attempted"]


def main_lists():
    for m in MODELS:
        d = ROOT / "results/responses" / m
        for r in read(d / "reports.jsonl.gz"):
            yield {"model": m, "question_id": r["question_id"], "source": "report"}, concrete(r)
        for r in read(d / "epp_L0.jsonl.gz"):
            yield ({"model": m, "question_id": r["question_id"], "source": "epp_L0"},
                   [a["answer"] for a in r["answers"] if a["grade"] != "not_attempted" and a["count"] > 0])


def robust_lists():
    lists = {}
    for m in MODELS:
        d = ROOT / "results/responses" / m
        for kind, files in (("replication", ["replication.jsonl.gz"]),
                            ("prompts", ["reports.jsonl.gz"] + sorted(p.name for p in d.glob("reports_*.jsonl.gz")))):
            for f in files:
                for r in read(d / f):
                    seen = lists.setdefault((kind, m, r["question_id"]), [])
                    seen += [a for a in concrete(r) if norm(a) not in {norm(s) for s in seen}]
    for (kind, m, q), answers in sorted(lists.items()):
        yield {"set": kind, "model": m, "question_id": q}, answers


def keep_main_groups(key, answers, groups, main):
    """Answers of the main report keep their main groups: groups that share a main group are merged, and a group
    spanning several main groups is split along them, with its other answers kept apart."""
    got = main.get((key["model"], key["question_id"]))
    if not got:
        return groups
    mg = {norm(got[0][i]): g for g, members in enumerate(got[1]) for i in members}
    parent = list(range(len(answers)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for g in groups:
        for i in g[1:]:
            parent[find(i)] = find(g[0])
    first = {}
    for i, a in enumerate(answers):
        if norm(a) in mg:
            parent[find(i)] = find(first.setdefault(mg[norm(a)], i))
    comps = {}
    for i in range(len(answers)):
        comps.setdefault(find(i), []).append(i)
    out = []
    for c in comps.values():
        mains = {mg[norm(answers[i])] for i in c if norm(answers[i]) in mg}
        if len(mains) <= 1:
            out.append(c)
        else:
            out += [[i for i in c if mg.get(norm(answers[i])) == g] for g in sorted(mains)]
            out += [[i] for i in c if norm(answers[i]) not in mg]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["main", "robustness"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    questions = {}
    for path in (ROOT / "data").glob("*.jsonl"):
        questions.update({q["question_id"]: q["question"] for q in map(json.loads, open(path))})
    cache = clients.Cache(ROOT / "results/cache/grouping.sqlite")
    grouper = clients.Vertex("deepseek-ai/deepseek-v4.1-flash-maas", cache)
    checker = clients.Claude("claude-opus-5-5", cache)
    main_groups = {}
    if args.which == "robustness":
        main_groups = {(r["model"], r["question_id"]): (r["answers"], r["groups"])
                       for r in read(ROOT / "results/groups/main.jsonl.gz") if r["source"] == "report"}
    items = [(k, a) for k, a in (main_lists() if args.which == "main" else robust_lists()) if len(a) >= 2]

    def work(item):
        key, answers = item
        q = questions[key["question_id"]]
        groups = check(checker, q, answers, ask(grouper, q, answers, 1024 if args.which == "main" else 2048))
        if args.which == "robustness":
            groups = keep_main_groups(key, answers, groups, main_groups)
        return {**key, "answers": answers, "groups": groups}

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(work, items))
    out = ROOT / f"results/groups/{args.which}.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows):,} lists grouped -> {out}")


if __name__ == "__main__":
    main()
