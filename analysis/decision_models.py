"""Separate decision models (Jev and the OpenAI Decisions API) on the candidates of each report: RBD on their
probabilities, their choices under the EPP rule (Supplementary Table 9), and summaries of their probabilities."""
from __future__ import annotations

import math
from functools import cache

import common as C
import numpy as np
import pandas as pd

FILES = {"Jev": "jev", "OpenAI": "openai"}
DM_LABELS = {"Jev": "Jev", "OpenAI": "OpenAI Decisions API"}
SEED_OFFSET = {"Jev": 100, "OpenAI": 200}


@cache
def requests() -> dict:
    """(model, question) -> request sent to the decision models; reports without a concrete candidate have none."""
    return {(r["model"], r["question_id"]): r for r in C.read_jsonl(C.RESULTS / "decision_models/requests.jsonl.gz")}


@cache
def responses(dm: str) -> dict:
    """(request, condition) -> (probabilities, choice), or None for a refusal."""
    return {(r["request_id"], r["condition"]): None if r.get("refusal") else (r["probabilities"], r["choice"])
            for r in C.read_jsonl(C.RESULTS / f"decision_models/{FILES[dm]}.jsonl.gz")}


def returned(model: str, qids: list[str], dm: str, condition: str = "plain"):
    """Per question: (request, response); the response is None without a request or for a refusal."""
    req, res = requests(), responses(dm)
    out = []
    for q in qids:
        r = req.get((model, q))
        out.append((r, res[(r["request_id"], condition)] if r else None))
    return out


def _norm(s):
    return " ".join(str(s).lower().split())


def top(req: dict, p: dict):
    """Probabilities (normalized to sum to one) summed within the report's answer groups: the largest sum (ties:
    report order), the correctness of that group's most probable candidate, and the IDK probability."""
    conc = sorted((o for o in req["options"] if o["id"] != "IDK"), key=lambda o: o["report_rank"])
    got = C.main_groups().get((req["model"], req["question_id"], "report"))
    if got:
        ids = C.group_ids(req["model"], req["question_id"], "report", got[0])
        pos = {}
        for i, a in enumerate(got[0]):
            pos.setdefault(a, i)
            pos.setdefault(_norm(a), i)
        group = {o["id"]: ids[pos[o["text"]] if o["text"] in pos else pos[_norm(o["text"])]] for o in conc}
    else:
        group = {o["id"]: i for i, o in enumerate(conc)}
    tot, best, first = {}, {}, {}
    for o in conc:
        g = group[o["id"]]
        tot[g] = tot.get(g, 0.0) + p[o["id"]]
        first.setdefault(g, o["report_rank"])
        if g not in best or p[o["id"]] > p[best[g]["id"]]:
            best[g] = o
    g = min(tot, key=lambda g: (-tot[g], first[g]))
    t = math.fsum(p.values())
    return tot[g] / t, int(best[g]["grade"] == "correct"), p.get("IDK", 0.0) / t


def scores(model: str, qids: list[str], dm: str, condition: str = "plain"):
    """RBD score from a decision model's probabilities, its correctness, and whether probabilities were returned."""
    s, y, has = [], [], []
    for req, res in returned(model, qids, dm, condition):
        sc, ok, _ = top(req, res[0]) if res else (0.0, 0, None)
        s.append(sc)
        y.append(ok)
        has.append(res is not None)
    return np.array(s, float), np.array(y), np.array(has)


def choices(model: str, qids: list[str], dm: str, condition: str):
    """Accuracy and abstention of the decision model's choice (IDK, a refusal, or no request: abstention)."""
    acc, abst = [], []
    for req, res in returned(model, qids, dm, condition):
        idk = res is None or res[1] == "IDK"
        acc.append(0.0 if idk else float(next(o for o in req["options"] if o["id"] == res[1])["grade"] == "correct"))
        abst.append(float(idk))
    return np.array(acc), np.array(abst)


def within(text: dict) -> pd.DataFrame:
    """Supplementary Table 9: each decision model's choice under the EPP rule against RBD on its probabilities
    from the request without the rule, at the same abstention rate."""
    rows = []
    for dm in FILES:
        name, gains, same, idk = DM_LABELS[dm], [], [], {}
        for mi, m in enumerate(C.MODELS):
            d = C.load(m)
            mats = {"RBD": C.decision_matrices(*scores(m, d.qids, dm))}
            idk[(m, 0)] = choices(m, d.qids, dm, "plain")[1].mean()
            for L in (3, 6):
                acc, abst = choices(m, d.qids, dm, f"L{L}")
                point, g = C.matched_gains(mats, acc, abst, C.SEED + SEED_OFFSET[dm] + 10 * mi + L,
                                           pairs=[("RBD", "EPP")])
                g = g[("RBD", "EPP")]
                rows.append({"decision_model": name, "model": C.LABELS[m], "L": L, "epp_abstention": abst.mean(),
                             "epp_accuracy": acc.mean(), "rbd_accuracy": point["RBD"], "gain_%": g[0],
                             "ci_low": g[1], "ci_high": g[2]})
                gains.append(g)
                ans, cor = C.decision_matrices(*scores(m, d.qids, dm, f"L{L}"))
                same.append(100 * (C.interp(1 - ans.mean(0), cor.mean(0), abst.mean()) - acc.mean()) / acc.mean())
                idk[(m, L)] = abst.mean()
        text[f"{name}: IDK choices without the rule (%)"] = _range([idk[(m, 0)] for m in C.MODELS], 100)
        text[f"{name}: IDK choices with the rule (%)"] = _range([idk[(m, L)] for m in C.MODELS for L in (3, 6)], 100)
        text[f"{name}: refusals without the rule, L=3, L=6"] = ", ".join(
            str(sum(res is None for (_, c), res in responses(dm).items() if c == cond))
            for cond in ("plain", "L3", "L6"))
        text[f"{name}: relative gain of RBD over its choice (%)"] = _range([g[0] for g in gains], 1, ".1f") + (
            "; every interval excludes zero" if all(g[1] > 0 for g in gains) else "; NOT every interval excludes zero")
        text[f"{name}: gain with the probabilities of the same request (%)"] = _range(same, 1, ".1f")
    return pd.DataFrame(rows)


def _range(v, scale=1, fmt=".0f"):
    return f"{scale * min(v):{fmt}} to {scale * max(v):{fmt}}"


def summaries(text: dict):
    """Requests, top-candidate correctness, probabilities of 1, and calibration of the decision models."""
    req = requests()
    text["Reports without a concrete candidate (Gemini, Sonnet, Terra)"] = ", ".join(
        str(C.load(m).n - sum(mm == m for mm, _ in req)) for m in C.MODELS)
    text["Requests to each decision model"] = f"{len(req):,}"
    rows = {}
    for m in C.MODELS:
        d = C.load(m)
        for src, (s, y, h) in (("report", C.rbd_scores(d.reports)), ("Jev", scores(m, d.qids, "Jev")),
                               ("OpenAI Decisions API", scores(m, d.qids, "OpenAI"))):
            rows[(m, src)] = {"correct": y[h].mean(), "one": (s[h] >= .9999).mean(), "ece": C.ece(s[h], y[h])}
    for title, key, scale, fmt in (("Top candidate correct (%)", "correct", 100, ".1f"),
                                   ("Top-candidate probability of 1 (%)", "one", 100, ".0f"),
                                   ("ECE of the top-candidate probability", "ece", 1, ".2f")):
        for src in ("report", "Jev", "OpenAI Decisions API"):
            text[f"{title}, {src}"] = ", ".join(f"{scale * rows[(m, src)][key]:{fmt}}" for m in C.MODELS)
