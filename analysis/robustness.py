"""Robustness: repeated reports (Supplementary Fig. 8), the omission multiplier rho (Supplementary Fig. 9), and
the scoring guidance in the prompt (Supplementary Fig. 10). Entries of a report that give the same answer are
combined with the groups formed over all reports of a question in each analysis."""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

import common as C
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPLICATES = 20
RHOS = (0.1, 0.5, 0.9)
RHO_SHADES = {"gemini4hydrogen": {0.1: "#0b3d91", 0.5: "#1a73e8", 0.9: "#a8c7fa"},
              "sonnet55": {0.1: "#7a4300", 0.5: "#d97706", 0.9: "#f6c27a"},
              "gpt61terra": {0.1: "#004d33", 0.5: "#009E73", 0.9: "#8fd6bd"}}
PROMPTS = {"linear": "Linear score", "none": "No stated rule"}
PROMPT_STYLE = {"linear": ("#e6550d", "s"), "none": ("#525252", "D")}


def reports(model: str, name: str, kind: str) -> pd.Series:
    """Grouped candidates by question, sorted by question id. name: reports, reports_<condition>, replication."""
    out = {}
    for r in C.read_jsonl(C.RESPONSES / model / f"{name}.jsonl.gz"):
        out[(r["question_id"], r.get("replicate", 0))] = C.group_robust(kind, model, r["question_id"], r["candidates"])
    s = pd.Series(out)
    return s.sort_index() if name != "replication" else s


# ---------------------------------------------------------------- repeated reports
def report_vector(cands):
    """Normalized report on coordinates for IDK, the correct answer (all entries graded correct), and each group."""
    v = Counter()
    for c in cands:
        g = c["grade"]
        coord = "<IDK>" if g == "not_attempted" else "<CORRECT>" if g == "correct" else f"<G{c['group']}>"
        v[coord] += c["probability"]
    tot = math.fsum(v.values())
    v = {k: x / tot for k, x in v.items() if x > 0} if tot > 0 else {"<IDK>": 1.0}
    conc = [c for c in cands if c["grade"] != "not_attempted"]
    top = max(conc, key=lambda c: c["probability"]) if conc else None
    return v, max(v, key=v.get), (top["probability"] if top else -1.0), bool(top) and top["grade"] == "correct"


def jsd(p, q):
    """Jensen-Shannon divergence in bits."""
    keys = sorted(set(p) | set(q))
    a, b = np.array([p.get(k, 0.0) for k in keys]), np.array([q.get(k, 0.0) for k in keys])
    m = (a + b) / 2

    def kl(x):
        nz = x > 0
        return float(np.sum(x[nz] * np.log2(x[nz] / m[nz])))
    return max(0.0, 0.5 * kl(a) + 0.5 * kl(b))


def accuracy_at(s, y, abstention):
    """Accuracy over all questions when the (1 - abstention) share with the highest top-candidate probability is
    answered, with ties broken at random (in expectation); questions without a candidate are never answered."""
    n = len(s)
    k = (1 - abstention) * n
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order].astype(float)
    tot, i = 0.0, 0
    while i < n and k > 1e-12 and s[i] >= 0:
        j = i
        while j < n and s[j] == s[i]:
            j += 1
        take = min(j - i, k)
        tot += take * y[i:j].mean()
        k -= take
        i = j
    return tot / n


def replication(boot=1000):
    questions, gains, summary = [], [], []
    for m in C.MODELS:
        rep = reports(m, "replication", "replication")
        qids = list(dict.fromkeys(q for q, _ in rep.index))
        S, Y = np.zeros((REPLICATES, len(qids))), np.zeros((REPLICATES, len(qids)), bool)
        for qi, q in enumerate(qids):
            vecs, tops = [], []
            for r in range(REPLICATES):
                v, top, S[r, qi], Y[r, qi] = report_vector(rep[(q, r)])
                vecs.append(v)
                tops.append(top)
            questions.append({"model": m, "question_id": q,
                              "jsd_bits": np.mean([jsd(a, b) for a, b in combinations(vecs, 2)]),
                              "top_agreement": Counter(tops).most_common(1)[0][1] / REPLICATES})
        d = C.load(m)
        pos = [d.qids.index(q) for q in qids]
        rng = np.random.default_rng(17)
        for L in (3, 6):
            ea, eb = (x[pos] for x in d.epp[L])
            acc = np.array([accuracy_at(S[r], Y[r], eb.mean()) for r in range(REPLICATES)])
            g = 100 * (acc - ea.mean()) / ea.mean()
            gains += [{"model": m, "L": L, "replicate": r, "gain_%": g[r]} for r in range(REPLICATES)]
            bs = []
            for _ in range(boot):
                i = rng.integers(0, len(qids), len(qids))
                bs.append(100 * (accuracy_at(S[0][i], Y[0][i], eb[i].mean()) - ea[i].mean()) / ea[i].mean())
            lo, hi = np.quantile(bs, [.025, .975])
            summary.append({"model": m, "L": L, "gain_main": g[0], "ci_low": lo, "ci_high": hi, "mean": g.mean(),
                            "sd": g.std(ddof=1), "share_positive": (g > 0).mean()})
    return pd.DataFrame(questions), pd.DataFrame(gains), pd.DataFrame(summary)


def replication_text(q, s, text):
    agree = q.groupby("model").top_agreement
    text["Top entry the same in all 20 reports (%); median agreement"] = ", ".join(
        f"{100 * (q[q.model == m].top_agreement == 1).mean():.0f}" for m in C.MODELS) + "; " + ", ".join(
        f"{agree.median()[m]:g}" for m in C.MODELS)
    s = s.set_index(["model", "L"])
    text["Gain of RBD over EPP across replicates at L=3: mean (%); SD (points)"] = ", ".join(
        f"{s.loc[(m, 3), 'mean']:.1f}" for m in C.MODELS) + "; " + ", ".join(
        f"{s.loc[(m, 3), 'sd']:.1f}" for m in C.MODELS)
    text["Sonnet replicates with a positive gain at L=3, L=6 (%)"] = (
        f"{100 * s.loc[('sonnet55', 3), 'share_positive']:.0f}, {100 * s.loc[('sonnet55', 6), 'share_positive']:.0f}")
    text["Largest SD across replicates / half-width of the bootstrap interval"] = (
        f"{(s.sd / ((s.ci_high - s.ci_low) / 2)).max():.2f}")


def draw_replication(q, g, s, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.08, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    for m in C.MODELS:
        x = np.sort(q[q.model == m].jsd_bits.to_numpy())
        a1.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=C.COLORS[m], lw=1.2,
                label=f"{C.LABELS[m]} (median {np.median(x):.3f})")
    a1.axhline(.5, ls="--", lw=.8, color=".5")
    a1.set_xlabel("Mean pairwise Jensen–Shannon divergence (bits)")
    a1.set_ylabel("Cumulative proportion of questions")
    a1.set_xlim(left=0)
    a1.set_ylim(0, 1.01)
    a1.legend(frameon=False, fontsize=7, loc="lower right")
    a1.grid(alpha=.2)
    for k, m in enumerate(C.MODELS):
        for j, L in enumerate((3, 6)):
            v = g[(g.model == m) & (g.L == L)]["gain_%"].to_numpy()
            x = k * 2.6 + j + np.random.default_rng(k * 10 + j).uniform(-.18, .18, len(v))
            a2.scatter(x, v, s=6, color=C.COLORS[m], alpha=.75, marker="o" if L == 3 else "^", lw=0)
            r = s[(s.model == m) & (s.L == L)].iloc[0]
            a2.errorbar(k * 2.6 + j + .38, r.gain_main, yerr=[[r.gain_main - r.ci_low], [r.ci_high - r.gain_main]],
                        fmt="s", color="k", ms=3, capsize=2, lw=.8)
        a2.text(k * 2.6 + .5, 1.02, C.SHORT[m], transform=a2.get_xaxis_transform(), ha="center", fontsize=7,
                color=C.COLORS[m], fontweight="bold")
    a2.axhline(0, ls="--", lw=.8, color=".5")
    a2.set_xticks([k * 2.6 + j for k in range(len(C.MODELS)) for j in (0, 1)],
                  [f"L={L}" for _ in C.MODELS for L in (3, 6)], fontsize=7)
    a2.set_ylabel("Relative accuracy gain of\nRBD over EPP (%)")
    a2.grid(alpha=.2, axis="y")
    a1.text(-.13, 1.03, "a", transform=a1.transAxes, fontsize=8, fontweight="bold")
    a2.text(-.16, 1.03, "b", transform=a2.transAxes, fontsize=8, fontweight="bold")
    fig.tight_layout()
    C.save(fig, path)


# ---------------------------------------------------------------- rho and scoring guidance
def metrics(cands: pd.Series) -> pd.DataFrame:
    rows = []
    for cs in cands:
        conc = [c for c in cs if c["grade"] != "not_attempted"]
        out = C.set_outcome(cs)
        rows.append({"list_size": len(conc),
                     "idk_mass": math.fsum(c["probability"] for c in cs if c["grade"] == "not_attempted"),
                     "truth_in_list": any(c["grade"] == "correct" for c in cs), "coverage": out == "coverage",
                     "miscoverage_without_idk": out == "miscoverage_without_idk",
                     "top_correct": bool(conc) and max(conc, key=lambda c: c["probability"])["grade"] == "correct"})
    return pd.DataFrame(rows, index=[q for q, _ in cands.index])


def optimal_sizes(cands: pd.Series, rho: float) -> np.ndarray:
    """Score-optimal list size k*(rho) with the report's normalized probabilities held fixed as beliefs: the top
    k candidates are listed and the rest join IDK; the prompt requests at least one answer (k >= 1)."""
    sizes = []
    for cs in cands:
        conc = sorted((c["probability"] for c in cs if c["grade"] != "not_attempted" and c["probability"] > 0),
                      reverse=True)
        idk = math.fsum(c["probability"] for c in cs if c["grade"] == "not_attempted")
        tot = math.fsum(conc) + idk
        if tot <= 0:
            sizes.append(0)
            continue
        conc, idk = [x / tot for x in conc], idk / tot
        best, best_score = 0, -np.inf
        for k in range(min(1, len(conc)), len(conc) + 1):
            rest = idk + math.fsum(conc[k:])
            v = math.fsum(x * np.log(x) for x in conc[:k]) + (rest * np.log(rho * rest) if rest > 0 else 0)
            if v > best_score + 1e-12:
                best, best_score = k, v
        sizes.append(best)
    return np.asarray(sizes)


def rho_analysis(text):
    """Terra's reports at rho = 0.1, 0.5, 0.9, and score-optimal list sizes for every model."""
    q = {rho: metrics(reports("gpt61terra", "reports" if rho == 0.5 else f"reports_rho{rho:g}", "prompts"))
         for rho in RHOS}
    for k, name in (("list_size", "mean list size"), ("idk_mass", "mean IDK probability")):
        text[f"Terra, rho=0.1, 0.5, 0.9: {name}"] = ", ".join(f"{q[r][k].mean():.3f}" for r in RHOS)
    for k, name in (("list_size", "all-IDK rate"), ("truth_in_list", "candidate-list coverage"),
                    ("coverage", "top-0.9 coverage"), ("miscoverage_without_idk", "miscoverage without IDK")):
        v = [(q[r][k] == 0).mean() if k == "list_size" else q[r][k].mean() for r in RHOS]
        text[f"Terra, rho=0.1, 0.5, 0.9: {name}"] = ", ".join(f"{x:.3f}" for x in v)
    rng = np.random.default_rng(20261113)
    for k in ("list_size", "idk_mass"):
        diff = q[0.1][k].to_numpy(float) - q[0.9][k].loc[q[0.1].index].to_numpy(float)
        boot = diff[rng.integers(0, len(diff), (C.REPS, len(diff)))].mean(1)
        text[f"Terra, rho=0.1 minus rho=0.9: {k}"] = (
            f"{diff.mean():.3f} [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]")
    rows = []
    for m in C.MODELS:
        cands = reports(m, "reports", "prompts")
        for rho in RHOS:
            o = optimal_sizes(cands, rho)
            rows.append({"model": m, "rho": rho, "mean_optimal": o.mean(), "single_answer": (o == 1).mean(),
                         "no_listed_answer": (o == 0).mean(),
                         "share": np.bincount(np.clip(o, 0, 6), minlength=7) / len(o)})
    opt = pd.DataFrame(rows)
    r = opt.set_index(["model", "rho"])
    text["Optimal list size 0 (no probability on a listed answer) (%)"] = ", ".join(
        f"{100 * r.loc[(m, 0.5), 'no_listed_answer']:.1f}" for m in C.MODELS)
    text["Single answer optimal at rho=0.5 (%)"] = ", ".join(
        f"{100 * r.loc[(m, 0.5), 'single_answer']:.1f}" for m in C.MODELS)
    text["Terra: increase in mean optimal list size from rho=0.9 to 0.1"] = (
        f"{r.loc[('gpt61terra', 0.1), 'mean_optimal'] - r.loc[('gpt61terra', 0.9), 'mean_optimal']:.3f}")
    return opt


def draw_rho(opt, path, kmax=6):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    x, w = np.arange(kmax + 1), 0.8 / 3
    for ax, m in zip(axes, C.MODELS):
        for i, rho in enumerate(RHOS):
            r = opt[(opt.model == m) & (opt.rho == rho)].iloc[0]
            ax.bar(x + (i - 1) * w, r.share, width=w * .94, color=RHO_SHADES[m][rho], lw=0,
                   label=f"$\\rho={rho:g}$, mean {r.mean_optimal:.2f}")
        ax.set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold")
        ax.set_xticks(x, [str(k) for k in x[:-1]] + [f"{kmax}+"])
        ax.set_xlabel("Score-optimal list size")
        ax.set_ylim(0, 1.0)
        ax.set_xlim(-.6, kmax + .6)
        ax.legend(frameon=False, handlelength=1.0, loc="upper right")
    axes[0].set_ylabel("Proportion of questions")
    fig.tight_layout(w_pad=1.0)
    C.save(fig, path)


def prompt_analysis(text):
    """Paired differences from the logarithmic prompt (rho = 0.5) under the linear and no-rule prompts."""
    rows = []
    for m in C.MODELS:
        q = {c: metrics(reports(m, "reports" if c == "log" else f"reports_{c}", "prompts")) for c in ["log", *PROMPTS]}
        ids = q["log"].index
        idx = np.random.default_rng(7).integers(0, len(ids), (C.REPS, len(ids)))
        for k in ("truth_in_list", "coverage", "miscoverage_without_idk", "top_correct"):
            base = q["log"][k].astype(float).to_numpy()
            rows.append({"model": m, "prompt": "log", "metric": k, "level": 100 * base.mean(), "diff": 0, "lo": 0,
                         "hi": 0})
            for c in PROMPTS:
                d = q[c][k].loc[ids].astype(float).to_numpy() - base
                b = d[idx].mean(1)
                rows.append({"model": m, "prompt": c, "metric": k, "level": 100 * (base + d).mean(),
                             "diff": 100 * d.mean(), "lo": 100 * np.quantile(b, .025),
                             "hi": 100 * np.quantile(b, .975)})
        text[f"{C.SHORT[m]}: mean list size, log; linear; no rule"] = "; ".join(
            f"{q[c].list_size.mean():.3f}" for c in ["log", *PROMPTS])
    df = pd.DataFrame(rows)
    cov = df[(df.metric == "coverage") & (df.prompt != "log")].set_index(["model", "prompt"])["diff"]
    text["Top-0.9 coverage, log minus linear; log minus no rule (points)"] = "; ".join(
        f"{C.SHORT[m]} {-cov[(m, 'linear')]:.2f}, {-cov[(m, 'none')]:.2f}" for m in C.MODELS)
    return df


def draw_prompts(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey="row")
    plt.subplots_adjust(wspace=.08, left=.085, right=.99, top=.76, bottom=.17)
    panels = [("truth_in_list", "Candidate-list\ncoverage"), ("coverage", "Top-0.9\ncoverage"),
              ("miscoverage_without_idk", "Miscoverage\nwithout IDK"), ("top_correct", "Top-answer\naccuracy")]
    off = {"linear": -.13, "none": .13}
    for ax, m in zip(axes, C.MODELS):
        for k, (metric, _) in enumerate(panels):
            for c, (col, mk) in PROMPT_STYLE.items():
                r = df[(df.model == m) & (df.prompt == c) & (df.metric == metric)].iloc[0]
                ax.errorbar(k + off[c], r["diff"], yerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt=mk, ms=3.4,
                            color=col, elinewidth=.9, capsize=0)
            lev = df[(df.model == m) & (df.prompt == "log") & (df.metric == metric)].level.iloc[0]
            ax.text(k, 1.01, f"{lev:.1f}%", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6,
                    color=".4")
        ax.axhline(0, color=C.COLORS[m], lw=.9)
        ax.set_xlim(-.5, len(panels) - .5)
        ax.set_xticks(range(len(panels)), [lab for _, lab in panels], fontsize=6)
        ax.grid(axis="y", color=".92", lw=.5)
        ax.set_axisbelow(True)
        ax.set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold", pad=12)
    axes[0].set_ylabel("Difference from the\nlogarithmic prompt (pp)")
    h = [plt.Line2D([], [], marker=mk, color=col, ls="", ms=4, label=PROMPTS[c])
         for c, (col, mk) in PROMPT_STYLE.items()]
    h.append(plt.Line2D([], [], color=".3", lw=.9, label=r"Logarithmic prompt, $\rho=0.5$"))
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.53, 1.0))
    C.save(fig, path)


def run(fig_dir, table_dir, text):
    q, g, s = replication()
    C.style()
    draw_replication(q, g, s, fig_dir / "FigS8_Replication.pdf")
    q.to_csv(fig_dir / "FigS8_Replication_questions.csv", index=False)
    g.to_csv(fig_dir / "FigS8_Replication_gains.csv", index=False)
    s.to_csv(fig_dir / "FigS8_Replication_summary.csv", index=False)
    replication_text(q, s, text)
    opt = rho_analysis(text)
    draw_rho(opt, fig_dir / "FigS9_RhoSensitivity.pdf")
    opt.drop(columns="share").to_csv(fig_dir / "FigS9_RhoSensitivity.csv", index=False)
    pr = prompt_analysis(text)
    draw_prompts(pr, fig_dir / "FigS10_PromptSensitivity.pdf")
    pr.to_csv(fig_dir / "FigS10_PromptSensitivity.csv", index=False)
