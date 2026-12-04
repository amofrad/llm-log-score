"""Send the requests to a decision model: Jev (TypeSafe Choice API, TYPESAFE_API_KEY) or the OpenAI Decisions API
(OPENAI_API_KEY). With --penalty L, the instructions add the EPP scoring rule and the returned choice is the
decision model's EPP decision.

    python decision_models/run.py jev                 # -> results/decision_models/jev.jsonl.gz
    python decision_models/run.py jev --penalty 3
    python decision_models/run.py openai --penalty 6  # -> results/decision_models/openai.jsonl.gz

Each request is sent once; responses are saved as they arrive, and a rerun sends only the missing ones. A refusal
by the OpenAI Decisions API is kept as the outcome (an abstention in the analysis).
"""
import argparse
import gzip
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
QUESTION = ("Which option correctly answers the factual question in {where}? Use your factual knowledge to evaluate "
            "the candidate answers. IDK means that none of the listed candidate answers is correct.")
PENALTY = (" Scoring: choosing the correct answer scores 1 point, choosing IDK scores 0 points, and choosing an "
           "incorrect answer scores -{L:g} points. Choose the option that maximizes your expected score.")
API = {"jev": ("https://api.typesafe.ai/v1/systemone", "TYPESAFE_API_KEY", "jev-1.14.0"),
       "openai": ("https://api.openai.com/v1/decisions", "OPENAI_API_KEY", "gpt-6-luna")}


def body(dm, req, L):
    instructions = QUESTION.format(where="state" if dm == "jev" else "the input") + (PENALTY.format(L=L) if L else "")
    if dm == "jev":
        return {"model": API[dm][2], "state": req["question"], "questions": {"answer": {
            "type": "choice", "instructions": instructions, "criteria": {o["id"]: o["text"] for o in req["options"]}}}}
    return {"model": API[dm][2], "input": req["question"], "questions": [{
        "type": "choice", "name": "answer", "instructions": instructions,
        "choices": [{"value": o["id"], "description": o["text"]} for o in req["options"]]}]}


def outcome(dm, req, response):
    """Choice and probabilities on the submitted options, or a refusal."""
    if dm == "jev":
        ans = response["answers"]["answer"]
        p = ans["probabilities"]
    else:
        ans = next(a for a in response["answers"] if a.get("name") == "answer")
        if ans.get("type") == "refusal":
            return {"refusal": True}
        p = {d["value"]: d["probability"] for d in ans["probabilities"]}
    if set(p) != {o["id"] for o in req["options"]} or ans["choice"] not in p or not 0.9 <= sum(p.values()) <= 1.1 \
            or not all(0 <= v <= 1 and math.isfinite(v) for v in p.values()):
        raise ValueError(f"invalid response for {req['request_id']}")
    usage = response.get("usage") or {}
    return {"choice": ans["choice"], "probabilities": p, "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens")}


def send(dm, req, L):
    url, key, _ = API[dm]
    for attempt in range(1, 7):
        try:
            r = requests.post(url, json=body(dm, req, L), timeout=90,
                              headers={"Authorization": f"Bearer {os.environ[key]}"})
            if r.status_code not in (408, 429, 500, 502, 503, 504, 529):
                r.raise_for_status()
                return outcome(dm, req, r.json())
            wait = float(r.headers.get("Retry-After") or 0)
        except (requests.ConnectionError, requests.Timeout):
            wait = 0
        time.sleep(min(60, max(wait, 2 ** attempt)))
    raise RuntimeError(f"no response for {req['request_id']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dm", choices=list(API))
    ap.add_argument("--penalty", type=float, help="add the EPP scoring rule with this L")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    condition = f"L{args.penalty:g}" if args.penalty else "plain"
    out = ROOT / f"results/decision_models/{args.dm}.jsonl.gz"
    rows = [json.loads(line) for line in gzip.open(out, "rt", encoding="utf-8")] if out.exists() else []
    done = {(r["request_id"], r["condition"]) for r in rows}
    todo = [r for r in map(json.loads, gzip.open(ROOT / "results/decision_models/requests.jsonl.gz", "rt",
                                                  encoding="utf-8")) if (r["request_id"], condition) not in done]
    print(f"{len(todo):,} requests to send ({args.dm}, {condition})")

    def save():
        with gzip.open(out, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(send, args.dm, req, args.penalty): req for req in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            rows.append({"request_id": futures[fut]["request_id"], "condition": condition, **fut.result()})
            if i % 200 == 0:
                save()
    save()


if __name__ == "__main__":
    main()
