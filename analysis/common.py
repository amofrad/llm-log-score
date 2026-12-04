"""Data loading, answer grouping, decision scores, statistics, and figure style shared by the analyses."""
from __future__ import annotations

import gzip
import json
import math
import re
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerTuple
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESPONSES = RESULTS / "responses"

MODELS = ["gemini4hydrogen", "sonnet55", "gpt61terra"]
LABELS = {"gemini4hydrogen": "Gemini 4 Hydrogen", "sonnet55": "Claude Sonnet 5.5", "gpt61terra": "GPT-6.1 Terra"}
SHORT = {"gemini4hydrogen": "Gemini", "sonnet55": "Sonnet", "gpt61terra": "Terra"}
COLORS = {"gemini4hydrogen": "#1a73e8", "sonnet55": "#d97706", "gpt61terra": "#009E73"}
BENCHMARKS = ["triviaqa", "popqa", "simpleqa_verified", "hotpotqa"]
BENCH_LABELS = {"triviaqa": "TriviaQA", "popqa": "PopQA", "simpleqa_verified": "SimpleQA Verified",
                "hotpotqa": "HotpotQA", "all": "All"}
PENALTIES = (0, 3, 6)
EPP_COLORS = {0: "#3a3a3a", 3: "#d62728", 6: "#7b2cbf"}

GRID = np.round(np.linspace(0, 1, 101), 4)  # RBD thresholds
SEED = 20261108
REPS = 2000  # bootstrap resamples
SPLITS = 200  # random halves for threshold selection
ALPHAS = (0.10, 0.20, 0.30)
DELTA = 0.05
TOP_P = 0.9


# ---------------------------------------------------------------- data
def read_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@cache
def main_groups() -> dict:
    """Answer groups of the main analysis: (model, question, source) -> (answers, groups)."""
    return {(r["model"], r["question_id"], r["source"]): (r["answers"], r["groups"])
            for r in read_jsonl(RESULTS / "groups/main.jsonl.gz")}


def group_ids(model: str, qid: str, source: str, answers: list[str]) -> list[int]:
    if len(answers) < 2:
        return list(range(len(answers)))
    strings, groups = main_groups()[(model, qid, source)]
    if strings != answers:
        raise KeyError(f"answers differ from the grouped answers: {model} {qid} {source}")
    ids = [0] * len(answers)
    for g, members in enumerate(groups):
        for i in members:
            ids[i] = g
    return ids


def combine(cands: list[dict], gid: list) -> list[dict]:
    """Report entries of one group combined into one candidate: the group's total probability, shown and graded as
    its most probable entry (ties: report order). IDK entries are unchanged."""
    conc = [c for c in cands if c["grade"] != "not_attempted"]
    key = {id(c): g for c, g in zip(conc, gid)}
    members = {}
    for c in conc:
        members.setdefault(key[id(c)], []).append(c)
    out, done = [], set()
    for c in cands:
        if c["grade"] == "not_attempted":
            out.append(c)
            continue
        g = key[id(c)]
        if g in done:
            continue
        done.add(g)
        m = members[g]
        out.append({**max(m, key=lambda x: x["probability"]), "probability": math.fsum(x["probability"] for x in m),
                    "group": g})
    return out


def group_report(model: str, qid: str, cands: list[dict]) -> list[dict]:
    conc = [c for c in cands if c["grade"] != "not_attempted"]
    return combine(cands, group_ids(model, qid, "report", [c["answer"] for c in conc]))


def norm(answer: str) -> str:
    return re.sub(r"\s+", " ", str(answer).strip().lower()).strip(" .,'\"")


@cache
def robust_groups() -> dict:
    """Groups of the robustness analyses: (set, model, question) -> {standardized answer: group}."""
    out = {}
    for r in read_jsonl(RESULTS / "groups/robustness.jsonl.gz"):
        out[(r["set"], r["model"], r["question_id"])] = {norm(r["answers"][i]): g
                                                         for g, members in enumerate(r["groups"]) for i in members}
    return out


def group_robust(kind: str, model: str, qid: str, cands: list[dict]) -> list[dict]:
    gid = robust_groups().get((kind, model, qid), {})
    conc = [c for c in cands if c["grade"] != "not_attempted"]
    return combine(cands, [gid.get(norm(c["answer"]), f"s{j}") for j, c in enumerate(conc)])


class ModelData:
    """One model's 4,000 questions in report order: grouped reports and EPP outcomes at L = 0, 3, 6."""

    def __init__(self, model: str):
        self.model = model
        rows = read_jsonl(RESPONSES / model / "reports.jsonl.gz")
        self.qids = [r["question_id"] for r in rows]
        self.bench = np.array([r["benchmark"] for r in rows])
        self.n = len(rows)
        self.reports = [group_report(model, r["question_id"], r["candidates"]) for r in rows]
        self.report_tokens = np.array([r["input_tokens"] + r["output_tokens"] for r in rows], float)
        self.epp, self.epp_counts, self.epp_tokens, self.epp0 = {}, {}, {}, None
        for L in PENALTIES:
            by = {r["question_id"]: r for r in read_jsonl(RESPONSES / model / f"epp_L{L}.jsonl.gz")}
            e = [by[q] for q in self.qids]
            n = np.array([r["n_responses"] for r in e], float)
            self.epp_counts[L] = np.array([[r["abstain"], r["correct"], r["incorrect"]] for r in e])
            self.epp[L] = (self.epp_counts[L][:, 1] / n, self.epp_counts[L][:, 0] / n)  # accuracy, abstention
            self.epp_tokens[L] = np.array([r["input_tokens"] + r["output_tokens"] for r in e], float)
            if L == 0:  # grouped concrete answers, number of responses, and non-answers graded as such
                self.epp0 = [(tag_groups(model, r["question_id"], r["answers"]), r["n_responses"],
                              sum(a["count"] for a in r["answers"] if a["grade"] == "not_attempted")) for r in e]

    def subset(self, bench: str) -> np.ndarray:
        return np.arange(self.n) if bench == "all" else np.where(self.bench == bench)[0]


def tag_groups(model: str, qid: str, answers: list[dict]) -> list[dict]:
    """Concrete answers among the EPP responses at L = 0, each with its group."""
    keep = [a for a in answers if a["grade"] != "not_attempted" and a["count"] > 0]
    ids = group_ids(model, qid, "epp_L0", [a["answer"] for a in keep])
    return [{**a, "group": g} for a, g in zip(keep, ids)]


@cache
def load(model: str) -> ModelData:
    return ModelData(model)


# ---------------------------------------------------------------- scores and decisions
def rbd_scores(reports: list[list[dict]]):
    """Top candidate's probability, its correctness, and whether the report lists a candidate."""
    s, y, has = [], [], []
    for cands in reports:
        conc = [c for c in cands if c["grade"] != "not_attempted"]
        top = max(conc, key=lambda c: c["probability"]) if conc else None
        s.append(top["probability"] if top else 0.0)
        y.append(int(bool(top) and top["grade"] == "correct"))
        has.append(top is not None)
    return np.array(s, float), np.array(y), np.array(has)


def response_groups(answers: list[dict]):
    """[(count, representative)] per group in order of first appearance; the representative is the group's most
    frequent answer (ties: first)."""
    out, pos = [], {}
    for a in answers:
        if a["group"] not in pos:
            pos[a["group"]] = len(out)
            out.append([0, a])
        g = out[pos[a["group"]]]
        g[0] += a["count"]
        if a["count"] > g[1]["count"]:
            g[1] = a
    return out


def reject_scores(epp0, kind: str):
    """Self-consistency (kind="SC") or semantic-entropy (kind="SE") score of the 20 EPP responses at L = 0, and
    the correctness of the largest group's most frequent answer."""
    s, y, has = [], [], []
    for answers, n, _ in epp0:
        if not answers:
            s.append(0.0)
            y.append(0)
            has.append(False)
            continue
        grp = response_groups(answers)
        c = np.array([g[0] for g in grp], float)
        top = grp[int(np.argmax(c))][1]
        if kind == "SC":
            s.append(c.max() / n)
        else:
            p = c / c.sum()
            h = float(-(p * np.log(p)).sum())
            s.append(max(0.0, 1 - h / np.log(n)))
        y.append(int(top["grade"] == "correct"))
        has.append(True)
    return np.array(s, float), np.array(y), np.array(has)


def single_answer_scores(model: str, qids: list[str]):
    """Single answer with its stated probability of being correct."""
    by = {}
    for r in read_jsonl(RESPONSES / model / "single_answer.jsonl.gz"):
        c = [x for x in r["candidates"] if x["grade"] != "not_attempted"]
        top = max(c, key=lambda x: x["probability"]) if c else None
        by[r["question_id"]] = (top["probability"] if top else 0.0, int(bool(top) and top["grade"] == "correct"),
                                top is not None)
    s, y, has = zip(*(by[q] for q in qids))
    return np.array(s, float), np.array(y), np.array(has)


def decision_matrices(s, y, has):
    """Questions x thresholds: answered and answered-correctly indicators (t = 0 answers whenever possible)."""
    ans = has[:, None] & ((GRID[None, :] == 0) | (s[:, None] >= GRID[None, :] - 1e-12))
    return ans.astype(float), (ans & (y[:, None] == 1)).astype(float)


def curve(s, y, has):
    """Abstention, accuracy, and hallucination rates on the threshold grid."""
    ans, cor = decision_matrices(s, y, has)
    ab, ac = 1 - ans.mean(0), cor.mean(0)
    return ab, ac, 1 - ab - ac


def interp(abstention, accuracy, x):
    order = np.argsort(abstention, kind="mergesort")
    return float(np.interp(x, abstention[order], accuracy[order]))


def resample(rng, n):
    """Question weights of one bootstrap resample."""
    return np.bincount(rng.integers(0, n, n), minlength=n) / n


def matched_gains(mats: dict, e_acc, e_abs, seed, reps=REPS, pairs=None):
    """Accuracy of each method (answered/correct matrices) at EPP's abstention rate and relative gains (%) with
    paired question-level bootstrap intervals. pairs: (a, b) gains of a over b; "EPP" is EPP itself."""
    n = len(e_acc)

    def stats(w):
        eb = w @ e_abs
        out = {"EPP": w @ e_acc}
        for k, (ans, cor) in mats.items():
            ab = 1 - w @ ans
            out[k] = interp(ab, w @ cor, eb) if ab.min() - 1e-12 <= eb <= ab.max() + 1e-12 else np.nan
        return out

    point = stats(np.full(n, 1 / n))
    rng = np.random.default_rng(seed)
    boot = [stats(resample(rng, n)) for _ in range(reps)]
    gains = {}
    for a, b in pairs:
        g = np.array([100 * (x[a] - x[b]) / x[b] for x in boot])
        g = g[np.isfinite(g)]
        lo, hi = np.quantile(g, [.025, .975]) if len(g) > reps // 2 else (np.nan, np.nan)
        gains[(a, b)] = (100 * (point[a] - point[b]) / point[b], lo, hi)
    return point, gains


def top_p_set(cands: list[dict], p: float = TOP_P) -> list[dict]:
    """Entries in decreasing reported probability until their total reaches p (all entries if it never does)."""
    out, mass = [], 0.0
    for c in sorted(cands, key=lambda c: -c["probability"]):
        if mass >= p - 1e-9:  # reported points are whole numbers: sums such as 0.6 + 0.3 must reach 0.9
            break
        out.append(c)
        mass += c["probability"]
    return out


def set_outcome(cands: list[dict], p: float = TOP_P) -> str:
    s = top_p_set(cands, p)
    if any(c["grade"] == "correct" for c in s):
        return "coverage"
    if any(c["grade"] == "not_attempted" for c in s):
        return "miscoverage_with_idk"
    return "miscoverage_without_idk"


# ---------------------------------------------------------------- statistics
def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def ece(p, y, bins=10):
    """Expected calibration error with equal-width bins."""
    idx = np.clip(np.digitize(p, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return math.fsum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
               for b in range(bins) if (idx == b).any())


def auroc(s, y):
    """Probability that a random positive has a higher score than a random negative, ties counted as half."""
    r = rankdata(s)
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def pava(x, y):
    """Isotonic (non-decreasing) regression of y on x, as a step function."""
    order = np.argsort(x, kind="mergesort")
    ux, inv = np.unique(x[order], return_inverse=True)
    w = np.bincount(inv).astype(float)
    v = np.bincount(inv, weights=y[order].astype(float)) / w
    vals, wts, starts = [], [], []
    for i in range(len(ux)):
        vals.append(v[i])
        wts.append(w[i])
        starts.append(i)
        while len(vals) > 1 and vals[-2] > vals[-1]:  # pool adjacent violators
            tw = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            wts[-2] = tw
            for stack in (vals, wts, starts):
                stack.pop()
    fitted = np.empty(len(ux))
    for j, (a, b) in enumerate(zip(starts, starts[1:] + [len(ux)])):
        fitted[a:b] = vals[j]

    def f(q):
        i = np.searchsorted(ux, q, side="right") - 1
        return np.where(i >= 0, fitted[np.clip(i, 0, None)], fitted[0])
    return f


# ---------------------------------------------------------------- figures
def style():
    """Nature style: 7-pt Helvetica-like type (TeX Gyre Heros when installed), thin axes."""
    tex = "fonts/opentype/public/tex-gyre/texgyreheros-*.otf"
    for root in ("/usr/share/texmf", "/usr/share/texlive/texmf-dist", "/usr/local/texlive/*/texmf-dist"):
        for f in Path("/").glob(f"{root.lstrip('/')}/{tex}"):
            font_manager.fontManager.addfont(str(f))
    names = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("TeX Gyre Heros", "Helvetica", "Arial") if f in names), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": fam, "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic",
        "mathtext.bf": f"{fam}:bold", "mathtext.cal": fam, "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6,
        "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlepad": 3,
        "axes.labelpad": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5})


def shade(color, f=.4):
    """Darker shade of a color."""
    return tuple(x * (1 - f) for x in matplotlib.colors.to_rgb(color))


def letter(fig, ax, s, dy=0.0, label=None):
    """Panel letter at the left edge of the figure, level with the top of ax, with an optional bold label."""
    y = ax.get_position().y1 + dy
    fig.text(.012, y, s, fontsize=8, fontweight="bold", va="bottom", ha="left")
    if label:
        fig.text(.034, y + .001, label, fontsize=7, fontweight="bold", va="bottom", ha="left")


def row_legends(fig, rows, y=1.0, x=.5, **kw):
    """Legend in one or more rows. Rows of equal length form one grid; rows of unequal length are separate
    legends, each centered."""
    kw.setdefault("handler_map", {tuple: HandlerTuple(ndivide=None, pad=.3)})
    if len({len(r) for r in rows}) == 1:
        ncol = len(rows[0])
        order = [rows[i][j] for j in range(ncol) for i in range(len(rows))]  # matplotlib fills columns first
        fig.legend([h for h, _ in order], [lab for _, lab in order], loc="upper center", ncol=ncol, frameon=False,
                   bbox_to_anchor=(x, y), labelspacing=.85, **kw)
        return
    renderer = fig.canvas.get_renderer()
    for r in rows:
        lg = fig.legend([h for h, _ in r], [lab for _, lab in r], loc="upper center", ncol=len(r), frameon=False,
                        bbox_to_anchor=(x, y), **kw)
        y -= .95 * lg.get_window_extent(renderer).height / fig.bbox.height


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
