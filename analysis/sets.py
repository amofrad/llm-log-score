"""Top-p sets: Fig. 3, Supplementary Figs. 3 and 4, and Supplementary Table 5.

Each report's top-0.9 set is compared with the 20 EPP responses to the same question, and the top-p sets of one
report are compared with sets of the most frequent answer groups among the 20 EPP responses at L = 0, with split
conformal calibration of p.
"""
from __future__ import annotations

import math

import common as C
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

EPP_OUTCOMES = ["abstain", "correct", "incorrect"]
SETS = ["coverage", "miscoverage_with_idk", "miscoverage_without_idk"]
SET_LABELS = {"coverage": "Set contains a correct answer", "miscoverage_with_idk": "Correct answer missing; IDK in set",
              "miscoverage_without_idk": "Correct answer missing; no IDK"}
ROWS = {"correct": "EPP correct", "abstain": "EPP abstains", "incorrect": "EPP incorrect"}  # bar order
MISS_IDK, MISS_NO = "#cfd3d8", "#3f3f46"
N_RESPONSES = 20  # EPP responses per question


def outcome_counts(m: str, L: int):
    """Questions x EPP outcomes (abstain, correct, incorrect) x set outcomes: each question's EPP responses with
    each outcome, in the column of its top-0.9 set outcome."""
    d = C.load(m)
    w = np.zeros((d.n, 3, 3), int)
    for i, cands in enumerate(d.reports):
        w[i, :, SETS.index(C.set_outcome(cands))] = d.epp_counts[L][i]
    return w


def outcome_weights(m: str, L: int):
    """outcome_counts as shares of each question's 20 responses."""
    return outcome_counts(m, L) / N_RESPONSES


def fig3_data() -> pd.DataFrame:
    rows = []
    for m in C.MODELS:
        d = C.load(m)
        for L in C.PENALTIES:
            w = outcome_counts(m, L)
            for b in C.BENCHMARKS + ["all"]:
                t = w[d.subset(b)].sum(0) / N_RESPONSES  # question-equivalents
                rows += [{"model": m, "bench": b, "L": L, "epp_outcome": e, "set_outcome": s, "weight": t[i, j]}
                         for i, e in enumerate(EPP_OUTCOMES) for j, s in enumerate(SETS)]
    return pd.DataFrame(rows)


def intervals(seed=20261108) -> pd.DataFrame:
    """Supplementary Table 5: row percentages of the pooled outcome tables with question-level bootstrap intervals
    (each resample keeps a question's report and all its EPP responses together)."""
    rows = []
    for mi, m in enumerate(C.MODELS):
        order = np.argsort(C.load(m).qids)
        for L in C.PENALTIES:
            w = outcome_weights(m, L)[order]
            n = len(w)

            def pct(qw, w=w):
                t = np.einsum("q,qij->ij", qw, w)
                with np.errstate(invalid="ignore", divide="ignore"):
                    return 100 * t / t.sum(axis=1, keepdims=True)
            rng = np.random.default_rng(seed + 10 * mi + L)
            boot = np.array([pct(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(C.REPS)])
            lo, hi = np.nanquantile(boot, [.025, .975], axis=0)
            point, total = pct(np.ones(n)), w.sum(axis=(0, 2))
            rows += [{"model": C.LABELS[m], "L": L, "epp_outcome": e, "set_outcome": s, "row_percent": point[i, j],
                      "ci_low": lo[i, j], "ci_high": hi[i, j], "row_questions": total[i]}
                     for i, e in enumerate(EPP_OUTCOMES) for j, s in enumerate(SETS)]
    return pd.DataFrame(rows)


def set_sizes(text: dict):
    """Candidate answers (excluding IDK) in the top-0.9 sets."""
    mean, cov2, ge4 = [], [], []
    for m in C.MODELS:
        d = C.load(m)
        k = np.array([sum(c["grade"] != "not_attempted" for c in C.top_p_set(cands)) for cands in d.reports])
        w = outcome_weights(m, 3)[:, EPP_OUTCOMES.index("incorrect"), SETS.index("coverage")]
        mean.append(k.mean())
        cov2.append(np.average(k, weights=w))
        ge4.append(np.average(k >= 4, weights=w))
        text[f"{C.SHORT[m]}: miscoverage without IDK of top-0.9 sets (%)"] = (
            f"{100 * np.mean([C.set_outcome(c) == 'miscoverage_without_idk' for c in d.reports]):.1f}")
    text["Mean candidate answers in top-0.9 sets (Gemini, Sonnet, Terra)"] = ", ".join(f"{x:.1f}" for x in mean)
    text["EPP incorrect at L=3, set contains the correct answer: mean answers; share with four or more (%)"] = (
        ", ".join(f"{x:.2f}" for x in cov2) + "; " + ", ".join(f"{100 * x:.0f}" for x in ge4))


# ---------------------------------------------------------------- conformal prediction sets
CONFORMAL_ALPHAS = (0.1, 0.2, 0.3)
CONFORMAL_SEED = 20261119


def report_entries(cands):
    """(probability, correct, is IDK) per entry in decreasing probability; IDK entries combined into one."""
    ent = [(c["probability"], c["grade"] == "correct", False) for c in cands if c["grade"] != "not_attempted"]
    idk = math.fsum(c["probability"] for c in cands if c["grade"] == "not_attempted")
    ent = sorted(ent, key=lambda t: -t[0])
    if idk > 0:
        ent = sorted(ent + [(idk, False, True)], key=lambda t: -t[0])
    return ent


def sample_entries(answers, n, n_idk):
    """Answer groups of the 20 EPP responses at L = 0 by frequency, with the non-answers as one IDK group."""
    ent = [(c / n, top["grade"] == "correct", False) for c, top in C.response_groups(answers)] if answers else []
    if n_idk > 0:
        ent.append((n_idk / n, False, True))
    return sorted(ent, key=lambda t: -t[0])


def nonconformity(ent, idk_ok):
    """Total probability ranked above the first success (the correct answer, or IDK when idk_ok), infinite if
    there is none, and the cumulative probabilities and answer counts that give set sizes."""
    cum, score, cums, ks, k = 0.0, math.inf, [], [], 0
    for p, ok, is_idk in ent:
        if score == math.inf and (ok or (idk_ok and is_idk)):
            score = round(cum, 9)  # the level-p set contains the first success iff score < p
        cum += p
        k += not is_idk
        cums.append(round(cum, 9))
        ks.append(k)
    return score, np.array(cums), np.array(ks)


def set_size(cums, ks, p):
    """Answers in the level-p set: entries until their total reaches p (all entries if it never does)."""
    if len(cums) == 0:
        return 0
    return int(ks[min(np.searchsorted(cums, p), len(cums) - 1)])


def conformal():
    """Coverage against mean set size for both families, and split conformal sets over random halves."""
    rng = np.random.default_rng(CONFORMAL_SEED)
    curves, splits = [], []
    for m in C.MODELS:
        d = C.load(m)
        families = {"Report": [report_entries(c) for c in d.reports],
                    "Samples": [sample_entries(*e) for e in d.epp0]}
        halves = [rng.permutation(d.n) for _ in range(C.SPLITS)]
        for name, ents in families.items():
            for crit, idk_ok in (("correct", False), ("correct_or_idk", True)):
                S, cums, ks = zip(*(nonconformity(e, idk_ok) for e in ents))
                S = np.array(S)
                for p in np.round(np.arange(0.0, 1.0001, 0.01), 2):
                    curves.append({"model": m, "family": name, "criterion": crit, "p": p,
                                   "coverage": float(np.mean(S < p)) if p > 0 else 0.0,
                                   "mean_size": float(np.mean([set_size(c, k, p) for c, k in zip(cums, ks)]))})
                for a in CONFORMAL_ALPHAS:
                    for perm in halves:
                        cal, ev = perm[: d.n // 2], perm[d.n // 2:]
                        r = math.ceil((len(cal) + 1) * (1 - a))
                        q = np.sort(S[cal])[r - 1] + 1e-9 if r <= len(cal) else math.inf
                        ok = bool(np.isfinite(q))
                        splits.append({"model": m, "family": name, "criterion": crit, "alpha": a, "feasible": ok,
                                       "coverage": float(np.mean(S[ev] < q)) if ok else np.nan,
                                       "mean_size": float(np.mean([set_size(cums[i], ks[i], q) for i in ev]))
                                       if ok else np.nan})
    sp = pd.DataFrame(splits)
    summary = sp.groupby(["model", "family", "criterion", "alpha"], sort=False).apply(
        lambda g: pd.Series({"feasible": g.feasible.mean(), "coverage": g.coverage[g.feasible].mean(),
                             "below_target": (g.coverage[g.feasible] < 1 - g.name[3]).mean() if g.feasible.any()
                             else np.nan, "mean_size": g.mean_size[g.feasible].mean()}),
        include_groups=False).reset_index()
    return pd.DataFrame(curves), summary


def conformal_text(cu, sm, text):
    def cov_at(m, fam, size):
        d = cu[(cu.model == m) & (cu.family == fam) & (cu.criterion == "correct") & (cu.p > 0)].sort_values("p")
        return 100 * np.interp(size, d.mean_size, d.coverage)
    for m, size in (("sonnet55", 2.0), ("gpt61terra", 1.5), ("gemini4hydrogen", 1.0)):
        text[f"{C.SHORT[m]}: coverage of report minus sampled sets at {size:g} answers per set (points)"] = (
            f"{cov_at(m, 'Report', size) - cov_at(m, 'Samples', size):.1f}")
    for fam in ("Report", "Samples"):
        mx = cu[(cu.family == fam) & (cu.criterion == "correct")].groupby("model", sort=False).coverage.max()
        text[f"{fam}: largest attainable coverage (%)"] = ", ".join(f"{100 * mx[m]:.0f}" for m in C.MODELS)
        for crit, a in (("correct", 0.3), ("correct_or_idk", 0.1)):
            r = sm[(sm.family == fam) & (sm.criterion == crit) & np.isclose(sm.alpha, a)].set_index("model")
            text[f"{fam}, {crit}, alpha={a:g}: halves with calibrated sets (%); held-out coverage (%)"] = ", ".join(
                f"{100 * r.loc[m, 'feasible']:.0f}; {100 * r.loc[m, 'coverage']:.0f}" for m in C.MODELS)


# ---------------------------------------------------------------- figures
def round100(w):
    """Largest-remainder rounding of proportions to integer percentages that sum to 100."""
    x = 100 * np.asarray(w, float)
    f = np.floor(x).astype(int)
    f[np.argsort(-(x - f), kind="stable")[:round(x.sum()) - f.sum()]] += 1
    return f


def draw_fig3(df, path, rows):
    """One stacked bar per EPP outcome: shares of top-0.9 set outcomes. rows: (benchmark, L, label)."""
    nb = len(rows)
    fig = plt.figure(figsize=(7.08, 1.05 * nb + .75))
    gs = fig.add_gridspec(nb, 3, hspace=.62, wspace=.24, left=.11, right=.95, top=1 - .62 / fig.get_figheight(),
                          bottom=.075 if nb > 1 else .2)
    renderer = fig.canvas.get_renderer()
    for r, (b, L, label) in enumerate(rows):
        for c, m in enumerate(C.MODELS):
            ax = fig.add_subplot(gs[r, c])
            ax.set_xlim(0, 1)
            d = df[(df.model == m) & (df.bench == b) & (df.L == L)]
            for i, e in enumerate(ROWS):
                row = d[d.epp_outcome == e].set_index("set_outcome").weight.reindex(SETS)
                n = row.sum()
                if n < 1:  # fewer than one question-equivalent: no bar
                    ax.text(.5, i, "–", ha="center", va="center", fontsize=7, color=".45")
                    ax.text(1.03, i, "<1", va="center", ha="left", fontsize=7, color=".45")
                    continue
                left = 0.0
                for w, pc, s, fc in zip(row / n, round100(row / n), SETS, (C.COLORS[m], MISS_IDK, MISS_NO)):
                    ax.barh(i, w, left=left, height=.72, color=fc, lw=0)
                    seg = ax.transData.transform([(left, i), (left + w, i)])
                    t = ax.text(left + w / 2, i, f"{pc}%", ha="center", va="center", fontsize=7, fontweight="bold",
                                color=".2" if s == "miscoverage_with_idk" else "white")
                    if not (w > 0 and t.get_window_extent(renderer).width <= seg[1, 0] - seg[0, 0] - 2.0):
                        t.remove()  # label only segments wide enough to hold it
                    left += w
                ax.text(1.03, i, f"{n:.0f}", va="center", ha="left", fontsize=7, color=".45")
            if r == 0:
                ax.text(1.03, -.75, "n", va="center", ha="left", fontsize=7, color=".45", fontstyle="italic")
                ax.set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold", fontsize=7, pad=8)
            ax.set_ylim(len(ROWS) - .45, -.55)
            ax.set_yticks(range(len(ROWS)))
            ax.set_yticklabels(list(ROWS.values()) if c == 0 else [], fontsize=7)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xticks([0, .5, 1])
            ax.set_xticklabels(["0%", "50%", "100%"] if r == nb - 1 else [])
            if r == nb - 1:
                ax.set_xlabel("Top-0.9 set outcome (percentage of row)")
        C.letter(fig, fig.axes[-3], "abcdefg"[r], dy=.022, label=label)
    cov = tuple(plt.Rectangle((0, 0), 1, 1, color=C.COLORS[k]) for k in C.MODELS)
    fig.legend([cov, plt.Rectangle((0, 0), 1, 1, color=MISS_IDK), plt.Rectangle((0, 0), 1, 1, color=MISS_NO)],
               [SET_LABELS[s] for s in SETS], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.55, 1.0),
               handlelength=2.4, columnspacing=1.6, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    C.save(fig, path)


def draw_conformal(cu, sm, path, alpha=0.3):
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.7), sharey=True)
    for c, m in enumerate(C.MODELS):
        ax = axes[c]
        styles = {"Samples": dict(color=".35", ls=(0, (4, 2)), lw=1.1), "Report": dict(color=C.COLORS[m], lw=1.5)}
        for fam, st in styles.items():
            d = cu[(cu.model == m) & (cu.family == fam) & (cu.criterion == "correct") & (cu.p > 0)].sort_values("p")
            ax.plot(d.mean_size, 100 * d.coverage, **st)
            ax.plot(d.mean_size.iloc[-1], 100 * d.coverage.iloc[-1], "o", ms=3.2, color=st["color"], mfc="white",
                    mew=.9)
        ax.axhline(100 * (1 - alpha), color=".55", ls=":", lw=.9, zorder=0)
        for fam, st in styles.items():
            r = sm[(sm.model == m) & (sm.family == fam) & (sm.criterion == "correct") & np.isclose(sm.alpha, alpha)]
            if r.feasible.iloc[0] >= .5:  # calibrated sets exist in most halves
                ax.plot(r.mean_size.iloc[0], 100 * r.coverage.iloc[0], marker="D", ms=4, color=st["color"],
                        mec="white", mew=.6, ls="none", zorder=4)
        ax.set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold")
        ax.text(-.02 if c else -.2, 1.06, "abc"[c], transform=ax.transAxes, fontsize=8, fontweight="bold",
                ha="left", va="bottom")
        ax.grid(color=".93", lw=.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Mean answers per set")
        if c == 0:
            ax.set_ylabel("Sets containing the\ncorrect answer (%)")
    diamond = dict(marker="D", ms=4, mec="white", mew=.6, ls="none")
    rows = [[(tuple(Line2D([], [], color=C.COLORS[k], lw=1.5) for k in C.MODELS),
              "Sets from one report (ranked by reported probability)"),
             (Line2D([], [], color=".35", ls=(0, (4, 2)), lw=1.1),
              "Sets from 20 sampled responses (ranked by frequency)")],
            [(Line2D([], [], color=".35", marker="o", ms=3.2, mfc="white", ls="none"),
              "Largest set (maximum attainable coverage)"),
             (tuple(Line2D([], [], color=c, **diamond) for c in [C.COLORS[k] for k in C.MODELS] + [".35"]),
              f"Conformal set, $\\alpha={alpha:g}$"),
             (Line2D([], [], color=".55", ls=":", lw=.9), "Target coverage, $1-\\alpha$")]]
    C.row_legends(fig, rows, x=.53, handlelength=2.6, columnspacing=1.6, handletextpad=.5)
    fig.subplots_adjust(left=.09, right=.985, top=.74, bottom=.17, wspace=.1)
    C.save(fig, path)


def run(fig_dir, table_dir, text):
    d3 = fig3_data()
    C.style()
    draw_fig3(d3, fig_dir / "Fig3_Sets.pdf", [(b, 3, C.BENCH_LABELS[b]) for b in C.BENCHMARKS])
    draw_fig3(d3, fig_dir / "FigS3_Sets_pooled.pdf", [("all", L, f"$L={L}$") for L in C.PENALTIES])
    d3.to_csv(fig_dir / "Fig3_FigS3_outcomes.csv", index=False)
    iv = intervals()
    iv.to_csv(table_dir / "TableS5_SetOutcomeIntervals.csv", index=False)
    r = iv[(iv.L == 3) & (iv.epp_outcome == "incorrect") & (iv.set_outcome == "coverage")].set_index("model")
    text["EPP incorrect at L=3: top-0.9 set contains the correct answer (%)"] = ", ".join(
        f"{r.loc[C.LABELS[m], 'row_percent']:.1f}" for m in C.MODELS)
    set_sizes(text)
    cu, sm = conformal()
    cu.to_csv(fig_dir / "FigS4_Conformal_curves.csv", index=False)
    sm.to_csv(fig_dir / "FigS4_Conformal_splits.csv", index=False)
    draw_conformal(cu, sm, fig_dir / "FigS4_Conformal.pdf")
    conformal_text(cu, sm, text)
