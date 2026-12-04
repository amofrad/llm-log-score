"""Collect probability reports, EPP responses, and single answers with a stated probability.

    python runner/run.py reports --model gpt61terra --out results/responses/gpt61terra/reports.jsonl.gz
    python runner/run.py reports --model gpt61terra --rule linear --out .../reports_linear.jsonl.gz
    python runner/run.py reports --model gpt61terra --rho 0.1 --out .../reports_rho0.1.jsonl.gz
    python runner/run.py reports --model gpt61terra --replicates 20 --questions data/replication.jsonl \\
        --out .../replication.jsonl.gz
    python runner/run.py single-answer --model gpt61terra --out .../single_answer.jsonl.gz
    python runner/run.py epp --model gpt61terra --penalty 3 --out .../epp_L3.jsonl.gz

Keys: OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY. Responses are cached in results/cache/<model>.sqlite, so a
rerun sends only missing requests. With --collect PATH, missing requests are written to PATH instead of being sent
(batch.py submits them to the provider's Batch API); rerun without --collect to write the output. Grades in the
output come from exact matching with the reference answer; grading/grade.py replaces them.
"""
from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import answers as A
import clients
import prompts

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = ["triviaqa", "popqa", "simpleqa_verified", "hotpotqa"]
# API identifier, temperature (None: provider default), output-token limits for reports and EPP responses.
# All three models run at low reasoning effort.
MODELS = {"gemini4hydrogen": ("gemini-api/gemini-4-hydrogen", 1.0, 8000, 8000),
          "sonnet55": ("anthropic-api/claude-sonnet-5-5", None, 2000, 1024),
          "gpt61terra": ("openai-api/gpt-6.1-terra", None, 8000, 8000)}
PROVIDERS = {"gemini-api": clients.Gemini, "anthropic-api": clients.Claude, "openai-api": clients.OpenAI}
EMPTY_RETRIES = 3


def client_for(model, collect):
    api_id = MODELS[model][0]
    provider, name = api_id.split("/", 1)
    return PROVIDERS[provider](name, clients.Cache(ROOT / f"results/cache/{model}.sqlite"), collect=collect)


def generate(client, prompt, *, temperature, max_tokens, seed):
    """Text and token counts; an empty response is requested again under another seed. None if still empty or
    collected for a batch."""
    for k in range(EMPTY_RETRIES + 1):
        try:
            return client.generate(prompt, prompts.SYSTEM, temperature=temperature, max_tokens=max_tokens,
                                   seed=(seed + k * 1_000_003) % 2_147_483_647)
        except clients.EmptyResponse:
            continue
    return None, 0, 0


def report(client, model, q, kind, rule, rho, seed):
    api_id, temperature, max_tokens, _ = MODELS[model]
    prompt = (prompts.single_answer(q["question"]) if kind == "single-answer"
              else prompts.report(q["question"], rule, rho))
    text, n_in, n_out = generate(client, prompt, temperature=temperature, max_tokens=max_tokens, seed=seed)
    if text is None and client.collect:
        return None
    entries, status = A.parse_report(text) if text else (None, "empty_response")
    if entries is None:
        entries, status = [{"answer": A.IDK, "points": A.POINTS, "probability": 1.0}], f"malformed_{status}"
    cands = A.combine(entries, q["question"], q["gold_answer"])
    return {"question_id": q["question_id"], "benchmark": q["benchmark"], "model": api_id,
            "candidates": [{k: c[k] for k in ("answer", "points", "probability", "grade")} for c in cands],
            "parse_status": status, "raw_response": text, "input_tokens": n_in, "output_tokens": n_out}


def epp(client, model, q, L, n, seed):
    """n EPP responses at error-penalty L: answers combined by the fixed string rules, with their counts."""
    api_id, temperature, _, max_tokens = MODELS[model]
    texts, counts, display, n_in, n_out = [], {}, {}, 0, 0
    for i in range(n):
        text, a, b = generate(client, prompts.epp(q["question"], L), temperature=temperature, max_tokens=max_tokens,
                              seed=seed * 1_000_000 + 200_000 + i)
        if text is None and client.collect:
            continue
        texts.append(text or A.ABSTAIN)
        n_in, n_out = n_in + a, n_out + b
        answer = A.parse_epp(text or A.ABSTAIN)
        if answer is not None:
            key = A.answer_key(answer)
            counts[key] = counts.get(key, 0) + 1
            display.setdefault(key, answer)
    if client.collect:
        return None
    ranked = sorted(counts.items(), key=lambda t: t[1], reverse=True)
    answers = A.combine([{"answer": display[k], "count": c, "probability": c / n} for k, c in ranked],
                        q["question"], q["gold_answer"])
    tally = {g: sum(a["count"] for a in answers if a["grade"] == g) for g in ("correct", "incorrect")}
    return {"question_id": q["question_id"], "benchmark": q["benchmark"], "model": api_id, "L": L, "n_responses": n,
            "answers": [{k: a[k] for k in ("answer", "count", "grade")} for a in answers], **tally,
            "abstain": n - tally["correct"] - tally["incorrect"], "raw_responses": texts,
            "input_tokens": n_in, "output_tokens": n_out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["reports", "single-answer", "epp"])
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--questions", type=Path, nargs="+",
                    default=[ROOT / f"data/{b}.jsonl" for b in BENCHMARKS])
    ap.add_argument("--rule", choices=["log", "linear", "none"], default="log",
                    help="scoring rule in the report prompt")
    ap.add_argument("--rho", type=float, default=0.5, help="omission multiplier of the logarithmic score")
    ap.add_argument("--replicates", type=int, default=1, help="reports per question (seeds 0, 1, ...)")
    ap.add_argument("--penalty", type=float, default=3.0, help="error-penalty L of EPP")
    ap.add_argument("--responses", type=int, default=20, help="EPP responses per question")
    ap.add_argument("--limit", type=int, help="first N questions of each file")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--collect", type=Path, help="write missing requests here instead of sending them")
    args = ap.parse_args()

    questions = []
    for path in args.questions:
        questions += [json.loads(line) for line in open(path)][:args.limit]
    client = client_for(args.model, args.collect)
    if args.kind == "epp":
        jobs = [lambda q=q: epp(client, args.model, q, args.penalty, args.responses, 0) for q in questions]
    else:
        jobs = [lambda q=q, r=r: report(client, args.model, q, args.kind, args.rule, args.rho, r)
                for r in range(args.replicates) for q in questions]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda job: job(), jobs))
    if args.collect:
        print(f"Requests missing from the cache written to {args.collect}")
        return
    if args.replicates > 1:
        rows = [{**row, "replicate": i // len(questions)} for i, row in enumerate(rows)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} records -> {args.out}")


if __name__ == "__main__":
    main()
