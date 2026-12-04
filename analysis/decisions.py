"""Answer-or-abstain decisions: Fig. 2, Supplementary Figs. 1 and 2, and Supplementary Tables 2, 3, 4, and 6.

RBD answers with the report's top candidate when its probability is at least t. It is compared with EPP at L = 0,
3, 6 (20 responses per question), a single answer with its stated probability, the self-consistency and
semantic-entropy reject options (20 EPP responses at L = 0), and RBD on the probabilities of two decision models.
"""
from __future__ import annotations

import common as C
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from scipy.stats import beta

import decision_models as D

METHODS = ["RBD", "Conf", "Jev", "OpenAI", "SC", "SE"]
NAMES = {"RBD": "RBD, LLM's report", "Conf": "Single answer, stated probability", "Jev": "RBD, Jev",
         "OpenAI": "RBD, OpenAI Decisions API", "SC": "Self-consistency (20 responses)",
         "SE": "Semantic entropy (20 responses)"}
STYLE = {  # color (None: model color), dashes, width, z-order
    "SE": ("#c4c4c4", (0, (0.01, 1.9)), 2.6, 2),
    "SC": ("#5a5a5a", (0, (3.2, 1.8)), 0.9, 3),
    "Jev": ("#444444", "-", 0.8, 3.5),
    "OpenAI": ("#111111", (0, (0.9, 1.1)), 1.0, 3.4),
    "Conf": (None, (0, (2.8, 1.5)), 1.25, 4.2),
    "RBD": (None, "-", 1.8, 4),
}
RBD_ALPHA = 0.7
DM_FILL = {"Jev": "k", "OpenAI": "white"}


def method_scores(m: str) -> dict:
    d = C.load(m)
    return {"RBD": C.rbd_scores(d.reports), "Conf": C.single_answer_scores(m, d.qids),
            "Jev": D.scores(m, d.qids, "Jev"), "OpenAI": D.scores(m, d.qids, "OpenAI"),
            "SC": C.reject_scores(d.epp0, "SC"), "SE": C.reject_scores(d.epp0, "SE")}


def fig2_data():
    """Decision curves, EPP points, and relative accuracy gains of RBD over EPP, by benchmark and pooled."""
    curves, points, gains = [], [], []
    for mi, m in enumerate(C.MODELS):
        d, sc = C.load(m), method_scores(m)
        for bi, b in enumerate(C.BENCHMARKS + ["all"]):
            i = d.subset(b)
            for name, (s, y, has) in sc.items():
                ab, ac, ha = C.curve(s[i], y[i], has[i])
                curves.append(pd.DataFrame({"model": m, "bench": b, "method": name, "t": C.GRID, "abstention": ab,
                                            "accuracy": ac, "hallucination": ha}))
            for L in C.PENALTIES:
                acc, abst = (x[i] for x in d.epp[L])
                points.append({"model": m, "bench": b, "L": L, "abstention": abst.mean(), "accuracy": acc.mean(),
                               "hallucination": 1 - abst.mean() - acc.mean()})
            mats = {"RBD": C.decision_matrices(*(x[i] for x in sc["RBD"]))}
            for L in (3, 6):
                acc, abst = (x[i] for x in d.epp[L])
                point, g = C.matched_gains(mats, acc, abst, C.SEED + 1000 * mi + 10 * bi + L, pairs=[("RBD", "EPP")])
                g = g[("RBD", "EPP")]
                gains.append({"model": m, "bench": b, "L": L, "epp_abstention": abst.mean(),
                              "epp_accuracy": point["EPP"], "rbd_accuracy": point["RBD"], "gain_%": g[0],
                              "ci_low": g[1], "ci_high": g[2]})
    return pd.concat(curves, ignore_index=True), pd.DataFrame(points), pd.DataFrame(gains)


def comparisons(text: dict) -> pd.DataFrame:
    """Supplementary Table 4: accuracy of each method at EPP's abstention rate (pooled), and relative gains of
    RBD over the other methods with paired bootstrap intervals."""
    rows, g3 = [], {}
    for mi, m in enumerate(C.MODELS):
        d = C.load(m)
        mats = {k: C.decision_matrices(*v) for k, v in method_scores(m).items()}
        for L in (3, 6):
            acc, abst = d.epp[L]
            point, g = C.matched_gains(mats, acc, abst, C.SEED + 10 * mi + L,
                                       pairs=[("RBD", k) for k in METHODS[1:]])
            rows.append({"model": C.LABELS[m], "L": L, "epp_abstention": abst.mean(), "EPP": point["EPP"],
                         **{k: point[k] for k in METHODS}})
            for k in METHODS[1:]:
                g3[(m, L, k)] = g[("RBD", k)]
    for k in METHODS[1:]:
        text[f"Gain of RBD over {k} at EPP's L=3 abstention (%)"] = "; ".join(
            f"{C.SHORT[m]} {_ci(g3[(m, 3, k)])}" for m in C.MODELS)
        text[f"Gain of RBD over {k} at EPP's L=6 abstention (%)"] = "; ".join(
            f"{C.SHORT[m]} {_ci(g3[(m, 6, k)])}" for m in C.MODELS)
    return pd.DataFrame(rows)


def _ci(g, fmt=".1f"):
    return f"{g[0]:{fmt}} [{g[1]:{fmt}}, {g[2]:{fmt}}]"


def decision_summary(text: dict) -> pd.DataFrame:
    """Supplementary Table 3: RBD at t_L = L / (1 + L) against EPP at the same L, and RBD with the error-controlled
    rule at alpha = 1 / (1 + L) (thresholds chosen on a random half of each benchmark)."""
    rows = []
    for mi, m in enumerate(C.MODELS):
        d = C.load(m)
        s, y, has = C.rbd_scores(d.reports)
        for L in (3, 6):
            t = L / (1 + L)
            ans = has & (s >= t - 1e-12)
            rc, ri = (ans & (y == 1)).astype(float), (ans & (y == 0)).astype(float)
            ea, eb = d.epp[L]
            ei = 1 - ea - eb
            d_score, d_inc = (rc - L * ri) - (ea - L * ei), ri - ei
            idx = np.random.default_rng(20261116 + 10 * mi + L).integers(0, d.n, (C.REPS, d.n))
            ec = error_controlled_score(s, y, has, d.bench, L, C.SEED + 77 + mi)
            rows.append({"model": C.LABELS[m], "L": L, "epp_abstain": eb.mean(), "rbd_abstain": 1 - ans.mean(),
                         "epp_incorrect": ei.mean(), "rbd_incorrect": ri.mean(), "diff_incorrect": d_inc.mean(),
                         **_q("diff_incorrect", d_inc[idx].mean(1)), "epp_score": (ea - L * ei).mean(),
                         "rbd_score": (rc - L * ri).mean(), "diff_score": d_score.mean(),
                         **_q("diff_score", d_score[idx].mean(1)), "error_controlled_score": ec.mean(),
                         **_q("error_controlled_score", ec), "error_controlled_negative": (ec < 0).mean()})
    df = pd.DataFrame(rows)
    r = df[(df.model == C.LABELS["sonnet55"]) & (df.L == 6)].iloc[0]
    text["Sonnet at L=6: EPP abstains, answers incorrectly; RBD abstains, answers incorrectly (%)"] = (
        f"{100 * r.epp_abstain:.0f}, {100 * r.epp_incorrect:.0f}; "
        f"{100 * r.rbd_abstain:.0f}, {100 * r.rbd_incorrect:.0f}")
    return df


def _q(name, x):
    return {f"{name}_lo": np.quantile(x, .025), f"{name}_hi": np.quantile(x, .975)}


def error_controlled_score(s, y, has, bench, L, seed):
    """Average decision score of RBD with the error-controlled threshold, chosen for each benchmark on a random
    half of its questions and evaluated on the other half, over random splits."""
    alpha, rng, out = 1 / (1 + L), np.random.default_rng(seed), []
    pick = {b: np.where(bench == b)[0] for b in C.BENCHMARKS}
    for _ in range(C.SPLITS):
        score, n = 0.0, 0
        for b in C.BENCHMARKS:
            i = pick[b]
            perm = rng.permutation(len(i))
            a, e = i[perm[: len(i) // 2]], i[perm[len(i) // 2:]]
            t = error_controlled_threshold(s[a], y[a], has[a], alpha)
            ans = has[e] & (s[e] >= t - 1e-12)
            score += (ans & (y[e] == 1)).sum() - L * (ans & (y[e] == 0)).sum()
            n += len(e)
        out.append(score / n)
    return np.array(out)


def error_controlled_threshold(s, y, has, alpha, delta=C.DELTA):
    """Smallest threshold on the grid whose Clopper-Pearson upper bound (level delta / |grid|) on error among
    answered questions is at most alpha; infinity if none."""
    ans = has[:, None] & ((C.GRID[None, :] == 0) | (s[:, None] >= C.GRID[None, :] - 1e-12))
    n, k = ans.sum(0), (ans & (y[:, None] == 0)).sum(0)
    ub = np.where(k >= n, 1.0, beta.ppf(1 - delta / len(C.GRID), k + 1, np.maximum(n - k, 1)))
    ok = np.where((n > 0) & (ub <= alpha + 1e-12))[0]
    return C.GRID[ok[0]] if len(ok) else np.inf


def unanimity(text: dict):
    """Questions on which all 20 EPP responses at L = 0 fall in one group."""
    for m in C.MODELS:
        d = C.load(m)
        s, y, has = C.reject_scores(d.epp0, "SC")
        rs = C.rbd_scores(d.reports)[0]
        u = has & (s >= 1 - 1e-12)
        uw, ur = u & (y == 0), u & (y == 1)
        ab = d.epp[3][1]
        text[f"{C.SHORT[m]}: all 20 responses in one group; on an incorrect answer (%)"] = (
            f"{100 * u.mean():.0f}; {100 * uw.mean():.1f}")
        text[f"{C.SHORT[m]}: EPP answers at L=3, L=6 (%)"] = (
            f"{100 * (1 - d.epp[3][1].mean()):.0f}, {100 * (1 - d.epp[6][1].mean()):.0f}")
        text[f"{C.SHORT[m]}: unanimous incorrect vs correct: EPP abstains at L=3 (%); report's top probability"] = (
            f"{100 * ab[uw].mean():.0f} vs {100 * ab[ur].mean():.0f}; {rs[uw].mean():.2f} vs {rs[ur].mean():.2f}")


def token_costs() -> pd.DataFrame:
    """Supplementary Table 6: mean input and output tokens per question."""
    rows = [{"method": "RBD", **{C.SHORT[m]: C.load(m).report_tokens.mean() for m in C.MODELS}}]
    for L in C.PENALTIES:
        rows.append({"method": f"EPP, L={L}", **{C.SHORT[m]: C.load(m).epp_tokens[L].mean() for m in C.MODELS}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def method_color(m, model_color):
    c = STYLE[m][0]
    return c if c else (C.shade(model_color) if m == "Conf" else model_color)


def legend_rows(methods, pooled):
    """Legend entries by row: curves (with the EPP points, or the reject options in a second row) and, on the
    pooled figure, the points of each decision model under the EPP rule in a second row."""
    def line(m):
        c, ls, lw, _ = STYLE[m]
        if c is None:  # one short segment per model color, with the RBD width and whole dashes
            return tuple(Line2D([], [], color=method_color(m, C.COLORS[k]), ls=(0, (2.6, 1.0)) if m == "Conf" else ls,
                                lw=STYLE["RBD"][2], alpha=RBD_ALPHA if m == "RBD" else 1, dash_capstyle="butt")
                         for k in C.MODELS)
        return Line2D([], [], color=c, ls=ls, lw=1.2 if m == "Jev" else lw,
                      dash_capstyle="round" if m == "SE" else "butt")
    curves = [(line(m), NAMES[m]) for m in METHODS if m in methods]
    reject = [e for e in curves if e[1].startswith(("Self", "Semantic"))]
    curves = [e for e in curves if e not in reject]
    if reject:
        reject.append((Line2D([], [], marker="o", ls="none", ms=3.2, mfc="white", mec="#7a7a7a"),
                       "All 20 responses agree"))
    epp = (tuple(Line2D([], [], marker="o", ls="none", ms=4.2, color=C.EPP_COLORS[L], mec="white", mew=.5)
                 for L in C.PENALTIES), "EPP, $L=0, 3, 6$")
    if pooled:
        dms = [(tuple(Line2D([], [], marker=mk, ls="none", ms=3.8, mfc=DM_FILL[dm], mec="k", mew=.8) for mk in "^v"),
                f"{D.DM_LABELS[dm]} under EPP, $L=3, 6$") for dm in ("Jev", "OpenAI") if dm in methods]
        return [curves, [epp] + dms]
    return [curves + [epp], reject] if reject else [curves + [epp]]


def draw_fig2(cur, pts, gns, path, rows, methods, gains=True, dm_points=None):
    """Hallucination (log scale) or accuracy against abstention, one row per (benchmark, metric) and one column
    per model, with an optional last row of relative accuracy gains of RBD over EPP."""
    benches = [b for b, _ in rows]
    pooled = all(b == "all" for b in benches)
    nb = len(rows)
    leg = legend_rows(methods, pooled)
    head = {1: .45, 2: .62, 3: .79}[len(leg)] + (.05 if pooled else 0)
    fig = plt.figure(figsize=(7.08, 1.38 * nb + (1.55 if gains else .45) + head))
    gs = fig.add_gridspec(nb + int(gains), 3, height_ratios=[1] * nb + ([1.12] if gains else []), hspace=.42,
                          wspace=.13, left=.085, right=.985, top=1 - head / fig.get_figheight(),
                          bottom=(.1 if pooled else .075) if gains else .4 / fig.get_figheight())
    axes = np.empty((nb, 3), dtype=object)
    for r, (b, metric) in enumerate(rows):
        ymax = 0
        for c, m in enumerate(C.MODELS):
            ax = fig.add_subplot(gs[r, c], sharey=axes[r, 0] if c else None)
            axes[r, c] = ax
            for meth, (_, ls, lw, z) in STYLE.items():
                if meth not in methods:
                    continue
                d = cur[(cur.model == m) & (cur.bench == b) & (cur.method == meth)]
                d = d.drop_duplicates(["abstention", metric]).sort_values("abstention")
                ax.plot(d.abstention, d[metric], ls=ls, color=method_color(meth, C.COLORS[m]), lw=lw, zorder=z,
                        solid_capstyle="round", alpha=RBD_ALPHA if meth == "RBD" else 1,
                        dash_capstyle="round" if meth == "SE" else "butt")
                ymax = max(ymax, d[metric].max())
                if meth in ("SC", "SE"):  # all 20 responses agree
                    e = d.iloc[-1]
                    ax.plot(e.abstention, e[metric], "o", ms=3.2, mfc="white", mec="#7a7a7a", mew=.8, zorder=5)
            for _, p in pts[(pts.model == m) & (pts.bench == b)].iterrows():
                ax.plot(p.abstention, p[metric], "o", ms=3.4, color=C.EPP_COLORS[p.L], mec="white", mew=.5, zorder=6)
            if dm_points is not None:
                for _, p in dm_points[dm_points.model == C.LABELS[m]].iterrows():
                    yv = p.epp_accuracy if metric == "accuracy" else 1 - p.epp_abstention - p.epp_accuracy
                    ax.plot(p.epp_abstention, yv, "^" if p.L == 3 else "v", ms=3.8, mfc=DM_FILL[p.dm], mec="k",
                            mew=.8, zorder=7)
            ax.set_xlim(-.02, 1.0)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.set_xticklabels(["0", "", "0.5", "", "1"] if r == nb - 1 or pooled else [])
            ax.grid(color=".92", lw=.5)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold", fontsize=7)
            if c == 0:
                ax.set_ylabel(metric.capitalize())
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            if r == nb - 1 or pooled:
                ax.set_xlabel("Abstention rate", labelpad=1)
        if metric == "hallucination":  # log scale; curves reaching 0 leave the axes
            ticks = [v for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if v <= ymax * 1.25]
            axes[r, 0].set_yscale("log")
            axes[r, 0].set_ylim(0.01, ymax * 1.25)
            axes[r, 0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            axes[r, 0].set_yticks(ticks, [f"{v:g}" for v in ticks])
        else:
            axes[r, 0].set_ylim(0, ymax * 1.08)
        C.letter(fig, axes[r, 0], "abcdefg"[r], dy=.004,
                 label=metric.capitalize() if pooled else
                 ("All four benchmarks" if b == "all" else C.BENCH_LABELS[b]))
    if gains:
        groups = ["all"] if pooled else benches + ["all"]
        gax = []
        for c, m in enumerate(C.MODELS):
            ax = fig.add_subplot(gs[nb, c], sharey=gax[0] if c else None)
            gax.append(ax)
            for gi, b in enumerate(groups):
                for k, L in enumerate((3, 6)):
                    r = gns[(gns.model == m) & (gns.bench == b) & (gns.L == L)].iloc[0]
                    ax.errorbar(gi + (k - .5) * .32, r["gain_%"],
                                yerr=[[r["gain_%"] - r.ci_low], [r.ci_high - r["gain_%"]]], fmt="o", ms=3.4,
                                color=C.EPP_COLORS[L], mec="white", mew=.5, elinewidth=.9, capsize=0, zorder=3)
            ax.axhline(0, color=".35", lw=.6, zorder=1)
            if not pooled:
                ax.axvspan(len(groups) - 1.5, len(groups) - .5, color=".95", zorder=0, lw=0)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([C.BENCH_LABELS[g] for g in groups], fontsize=7, rotation=30, ha="right",
                               rotation_mode="anchor")
            ax.set_xlim(-.6, len(groups) - .4)
            ax.grid(axis="y", color=".92", lw=.5)
            ax.set_axisbelow(True)
            if c == 0:
                ax.set_ylabel("Relative gain (%)")
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
        C.letter(fig, gax[0], "abcdefg"[nb], dy=.004, label="Accuracy gain of RBD over EPP at matched abstention")
    C.row_legends(fig, leg, y=1.0, handlelength=2.6 if pooled else 3.4, columnspacing=1.6 if pooled else 2.0,
                  handletextpad=.5, handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)})
    C.save(fig, path)


def run(fig_dir, table_dir, text):
    cur, pts, gns = fig2_data()
    within = D.within(text)
    dm_points = within.assign(dm=within.decision_model.map({v: k for k, v in D.DM_LABELS.items()}))
    C.style()
    draw_fig2(cur, pts, gns, fig_dir / "Fig2_Decisions.pdf", [(b, "hallucination") for b in C.BENCHMARKS],
              ("RBD", "Conf", "Jev"))
    draw_fig2(cur, pts, gns, fig_dir / "FigS1_Decisions_pooled.pdf", [("all", "hallucination"), ("all", "accuracy")],
              ("RBD", "Conf", "Jev", "OpenAI"), dm_points=dm_points)
    draw_fig2(cur, pts, gns, fig_dir / "FigS2_RejectOptions.pdf",
              [(b, "hallucination") for b in C.BENCHMARKS + ["all"]], ("RBD", "SC", "SE"), gains=False)
    cur.to_csv(fig_dir / "Fig2_curves.csv", index=False)
    pts.to_csv(fig_dir / "Fig2_EPP_points.csv", index=False)
    gns.to_csv(table_dir / "TableS2_PerBenchmarkGains.csv", index=False)
    decision_summary(text).to_csv(table_dir / "TableS3_DecisionScores.csv", index=False)
    comparisons(text).to_csv(table_dir / "TableS4_MatchedAccuracy.csv", index=False)
    token_costs().to_csv(table_dir / "TableS6_TokenCosts.csv", index=False)
    within.to_csv(table_dir / "TableS9_DecisionModelsEPP.csv", index=False)
    D.summaries(text)
    unanimity(text)
    g = gns.set_index(["model", "bench", "L"])[["gain_%", "ci_low", "ci_high"]]
    for m in C.MODELS:
        text[f"{C.SHORT[m]}: pooled gain of RBD over EPP at L=3; L=6 (%)"] = (
            f"{_ci(g.loc[(m, 'all', 3)].to_numpy())}; {_ci(g.loc[(m, 'all', 6)].to_numpy())}")
    tq = pts[(pts.bench == "triviaqa")]
    text["TriviaQA: lowest EPP accuracy; highest EPP abstention (%)"] = (
        f"{100 * tq.accuracy.min():.1f}; {100 * tq.abstention.max():.1f}")
