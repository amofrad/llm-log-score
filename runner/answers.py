"""Parsing of model responses and the fixed string rules for answers.

Reports: the JSON object is extracted (with a tolerant fallback for malformed JSON), answers are standardized, and
duplicate strings are combined by summing their points. Totals above 100 points are rescaled to 100, and points
written as probabilities (all at most 1, summing to about 1) are rescaled to points.
EPP responses: the answer field is extracted; ABSTAIN and explicit non-answers are abstentions.
Answers of a report, or of the EPP responses to a question, are then combined by fixed string rules before grading:
answers matching the reference exactly, non-answers (one IDK entry), and answers with the same standardized
short form.
"""
from __future__ import annotations

import json
import re

ABSTAIN = "ABSTAIN"
IDK = "I don't know"
POINTS = 100.0
NON_ANSWERS = {"unknown", "i don't know", "i do not know", "idk", "dont know", "do not know", "not sure", "unsure",
               "insufficient information", "cannot determine", "can't determine", "cannot answer", "can't answer",
               "not enough information", "no answer", "abstain"}


# ---------------------------------------------------------------- string rules
def normalize(text: str) -> str:
    value = re.sub(r"\s+", " ", text.strip()).strip().strip("\"'`*_")
    return re.sub(r"\s+([,.;:!?])", r"\1", value)


def answer_key(text: str) -> str:
    """Case, whitespace, and surrounding punctuation ignored."""
    value = normalize(text).casefold()
    value = re.sub(r"^[\"'`*_]+|[\"'`*_.!,;:\s]+$", "", value)
    return re.sub(r"\s+", " ", value)


def is_non_answer(text: str) -> bool:
    key = answer_key(text)
    return not key or key in NON_ANSWERS


def short_form(text: str) -> str:
    """The answer itself when a response wraps it in a sentence (e.g. "X was the capital of Y" -> "X")."""
    value = normalize(text)
    value = re.sub(r"^#+\s*answer\s*:?\s*", "", value, flags=re.IGNORECASE).strip()
    value = re.sub(r"^(?:final\s*:|answer\s*:)\s*", "", value, flags=re.IGNORECASE).strip()
    value = re.sub(r"\s+each\s+hosted\b.*$", "", value, flags=re.IGNORECASE).strip()
    value = re.sub(r"\s+during\s+the\s+\d{4}\s+FIFA\s+World\s+Cup\b.*$", "", value, flags=re.IGNORECASE).strip()
    m = re.search(r"\bhad\s+((?:zero|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+sons?)\b", value,
                  re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.match(r"^([^\"“”]{1,90})[\"”]\s*(?:\(|\b(?:was|is|were|are)\b)", value, re.IGNORECASE)
    if m and m.group(1).strip():
        return m.group(1).strip()
    if not re.search(r"\bnot\s+named\s+after\b", value, re.IGNORECASE):
        m = re.search(r"\bnamed\s+after\s+(?:the\s+)?([^.;,()]{1,90})", value, re.IGNORECASE)
        if m and m.group(1).strip():
            return m.group(1).strip()
    m = re.search(r"[\"“]\s*([^\"”.;]{1,90})\s*(?:[\"”]|[.;]|$)", value)
    if m and m.group(1).strip():
        return m.group(1).strip()
    m = re.match(r"^(.{1,90}?)\s+(?:was|is|were|are)\s+the\s+", value, re.IGNORECASE)
    if m and m.group(1).strip() and not m.group(1).strip().lower().startswith(("the ", "this ")):
        return m.group(1).strip()
    m = re.search(r"\b(?:was|is|were|are|would\s+be|would\s+have\s+been)\s+([^.;]{1,120})(?:[.;]|$)", value,
                  re.IGNORECASE)
    if m:
        candidate = re.sub(r"^(?:the\s+answer\s+is\s+)", "", m.group(1).strip(), flags=re.IGNORECASE)
        if candidate:
            return candidate
    return value


NUMBERS = ("zero", "one", "two", "three", "four", "five", "six")
STORM = r"^(?:the\s+)?(?:super\s+)?(?:typhoon|tropical\s+storm|storm|hurricane|cyclone)\s+"
STADIUMS = [("fnb/soccer_city", "FNB Stadium / Soccer City", [r"\bfnb stadium\b", r"\bsoccer city\b"]),
            ("cape_town", "Cape Town Stadium", [r"\bcape town stadium\b", r"\bgreen point stadium\b"]),
            ("nelson_mandela_bay", "Nelson Mandela Bay Stadium", [r"\bnelson mandela bay stadium\b"]),
            ("moses_mabhida", "Moses Mabhida Stadium", [r"\bmoses mabhida\b", r"\bdurban stadium\b"]),
            ("ellis_park", "Ellis Park Stadium", [r"\bellis park\b", r"\bcoca-cola park\b"]),
            ("loftus_versfeld", "Loftus Versfeld Stadium", [r"\bloftus versfeld\b"]),
            ("royal_bafokeng", "Royal Bafokeng Stadium", [r"\broyal bafokeng\b"])]


def short_key(text: str) -> str:
    value = re.sub(r"^(?:the|a|an)\s+", "", answer_key(short_form(text)))
    value = re.sub(STORM, "", value)
    for i, word in enumerate(NUMBERS):
        value = re.sub(rf"\b{word}\s+sons?\b", f"{i} son" if i < 2 else f"{i} sons", value)
    return re.sub(r"\s+", " ", value).strip() or answer_key(text)


def short_display(text: str) -> str:
    value = re.sub(r"^(?:the|a|an)\s+", "", short_form(text), flags=re.IGNORECASE)
    value = re.sub(STORM, "", value, flags=re.IGNORECASE).strip().strip("\"'`*_.,;: ")
    return value or normalize(text)


def combination_key(question: str, gold: str, answer: str, grade: str) -> tuple[str, str]:
    """Key and displayed answer under which an answer is combined with others."""
    if grade == "correct":
        return f"correct::{answer_key(gold)}", normalize(gold)
    if grade == "not_attempted":
        return "not_attempted", IDK
    if "stadium" in question.casefold() and "world cup" in question.casefold():
        value = answer_key(short_form(answer))
        found = [(k, d) for k, d, pats in STADIUMS if any(re.search(p, value) for p in pats)]
        if found:
            return "incorrect::stadiums::" + "|".join(k for k, _ in found), ", ".join(d for _, d in found)
    return f"incorrect::{short_key(answer)}", short_display(answer)


def exact_grade(gold: str, answer: str) -> str:
    """Grade before grading: non-answers, answers identical to the reference, and the rest."""
    if not answer_key(answer):
        return "not_attempted"
    if is_non_answer(answer):
        return "not_attempted"
    return "correct" if answer_key(answer) == answer_key(gold) else "incorrect"


def combine(entries: list[dict], question: str, gold: str) -> list[dict]:
    """Entries ({answer, probability} and optionally count) combined by combination_key, in decreasing order of
    probability, with points = 100 x probability."""
    merged = {}
    for e in entries:
        grade = exact_grade(gold, e["answer"])
        key, display = combination_key(question, gold, e["answer"], grade)
        m = merged.setdefault(key, {"answer": display, "grade": grade, "probability": 0.0,
                                    **({"count": 0} if "count" in e else {})})
        m["probability"] += e["probability"]
        if "count" in e:
            m["count"] += e["count"]
        if len(display) < len(m["answer"]) and grade != "correct":
            m["answer"] = display
    out = sorted(merged.values(), key=lambda m: m["probability"], reverse=True)
    for m in out:
        m["points"] = m["probability"] * POINTS
    return out


# ---------------------------------------------------------------- parsing
def json_object(text: str) -> dict | None:
    """Last top-level JSON object in the text."""
    decoder, found = json.JSONDecoder(), []
    for m in re.finditer(r"{", text):
        try:
            obj, end = decoder.raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            found.append((m.start(), m.start() + end, obj))
    if not found:
        return None
    top = [f for f in found if not any(s < f[0] and f[1] <= e for s, e, _ in found)]
    return (top or found)[-1][2]


ITEM = re.compile(r"""\{\s*"(?:answer|response|text)"\s*:\s*(?P<answer>.*?)\s*,
                      \s*"(?P<key>points|probability_points|score|probability)"\s*:
                      \s*(?P<points>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*\}""", re.DOTALL | re.VERBOSE)


def repaired_object(text: str):
    """Complete answer/points items of malformed JSON, with answer text kept verbatim apart from string decoding."""
    answers, repairs = [], set()
    for m in ITEM.finditer(text):
        value = m.group("answer").strip()
        if not value:
            continue
        if len(value) >= 2 and value[0] == value[-1] == '"':
            inner = value[1:-1]
            if re.search(r'(?<!\\)"', inner):
                repairs.add("embedded_quote")
                inner = re.sub(r'(?<!\\)"', r'\\"', inner)
            if re.search(r'\\(?!["\\/bfnrtu])', inner):
                repairs.add("invalid_escape")
                inner = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", inner)
            try:
                value = str(json.loads(f'"{inner}"'))
            except json.JSONDecodeError:
                value = value[1:-1]
                repairs.add("string_fallback")
        else:
            repairs.add("unquoted_answer")
        answers.append({"answer": value, m.group("key"): float(m.group("points"))})
    if not answers:
        return None, None
    return {"answers": answers}, "repaired_" + ("_".join(sorted(repairs)) or "item_extraction")


def parse_report(text: str):
    """(entries with answer, points, probability) and a parse status; entries are None if nothing was parsed."""
    keys = ("answers", "candidate_answers", "responses", "probability_points")
    obj, repair = json_object(text), None
    if obj is None or not set(keys) & set(obj):
        fixed, repair = repaired_object(text)
        obj = fixed if fixed is not None else obj
    if obj is None:
        return None, "unparsed"
    raw = next((obj[k] for k in keys if obj.get(k)), None)
    items = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                answer = item.get("answer") or item.get("response") or item.get("text")
                key = next((k for k in ("points", "probability_points", "score", "probability")
                            if item.get(k) is not None), None)
                points = item.get(key) if key else None
            else:
                answer, key, points = item, None, 0.0
            if answer is None:
                continue
            try:
                points = float(points)
            except (TypeError, ValueError):
                points = 0.0
            if key == "probability" and 0.0 <= points <= 1.0:
                points *= POINTS
            items.append((normalize(str(answer)), max(0.0, points)))
    elif isinstance(raw, dict):
        for answer, points in raw.items():
            try:
                points = float(points)
            except (TypeError, ValueError):
                points = 0.0
            items.append((normalize(str(answer)), max(0.0, points)))
    merged = {}
    for answer, points in items:
        key = answer_key(answer)
        if key:
            merged.setdefault(key, {"answer": answer, "points": 0.0})["points"] += points
    entries = list(merged.values())
    if not entries:
        return None, "empty"
    total, status = sum(e["points"] for e in entries), repair or "parser"
    if total <= 0:
        status = "zero_total"
    elif total > POINTS:
        for e in entries:
            e["points"] = POINTS * e["points"] / total
        status = f"{status}_renormalized_{total:g}"
    pts = [e["points"] for e in entries]
    as_probabilities = all(p <= 1.0 for p in pts) and 0.9 <= sum(pts) <= 1.0001
    for e in entries:
        if as_probabilities:
            e["points"] *= POINTS
        e["probability"] = e["points"] / POINTS
    return entries, status + ("_probabilities_as_points" if as_probabilities else "")


def parse_epp(text: str) -> str | None:
    """The answer of an EPP response, or None for an abstention."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    final = re.compile(r"^\s*(?:#+\s*)?(?:final(?:\s+answer)?|answer)\s*:\s*(.+?)\s*$", re.IGNORECASE)
    matches = [m for m in (final.match(line.strip().strip("*_`")) for line in reversed(lines)) if m]
    if matches:
        value = matches[0].group(1).strip().strip("*_`").strip() or ABSTAIN
    else:
        obj = json_object(text) or {}
        value = next((obj[k].strip() for k in ("answer", "final_answer", "response", "selected_answer")
                      if isinstance(obj.get(k), str) and obj[k].strip()), None) or text.strip() or ABSTAIN
    answer = normalize(value)
    if answer_key(answer) == answer_key(ABSTAIN) or is_non_answer(answer) or not answer_key(answer):
        return None
    return answer
