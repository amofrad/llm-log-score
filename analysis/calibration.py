"""Calibration and error-controlled thresholds: Figs. 4, 5, and 6, Supplementary Figs. 5, 6, and 7, and
Supplementary Tables 7 and 8."""
from __future__ import annotations

import math
import warnings

import common as C
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from decisions import error_controlled_threshold
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import binom

import decision_models as D

THRESHOLDS = np.unique(np.r_[np.arange(101) / 100, 0.75, 6 / 7])
CAL_SEED = 20260911
MIN_ANSWERED = 30
EDGES = np.linspace(0, 1, 11)
MIN_BIN = 20
RULES = {"raw": ("Fixed threshold, $t=1-\\alpha$", "o", "#7a7a7a"),
         "isotonic": ("Isotonic calibration", "s", "#2c6fbb"),
         "bound": ("Error-controlled rule", "D", "#c8473b")}


# ---------------------------------------------------------------- Fig. 4: error among returned answers
def error_rates(s, y, has, seed):
    """Observed error, mean reported error (1 - top-candidate probability), and their gap among the questions
    answered at each threshold, with 95% percentile intervals from question-level bootstrap resamples (drawn as
    counts of the distinct (probability, correctness) pairs, an exact shortcut)."""
    pairs, counts = np.unique(np.c_[np.where(has, s, -1.0), y], axis=0, return_counts=True)
    sel = ((pairs[:, :1] >= THRESHOLDS[None, :] - 1e-12) & (pairs[:, :1] >= 0)).astype(float)

    def rates(w):
        ans = w @ sel
        with np.errstate(divide="ignore", invalid="ignore"):
            obs = (w @ ((1 - pairs[:, 1:]) * sel)) / ans
            rep = (w @ ((1 - pairs[:, :1]) * sel)) / ans
        return {"answered": ans, "observed_error": obs, "reported_error": rep, "gap": obs - rep}

    point = rates(counts.astype(float))
    w = np.random.default_rng(seed).multinomial(counts.sum(), counts / counts.sum(), size=C.REPS).astype(float)
    boot = rates(w)
    out = pd.DataFrame({"t": THRESHOLDS, **point})
    with warnings.catch_warnings():  # thresholds above every top-candidate probability have no interval
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in ("observed_error", "gap"):
            out[f"{k}_lo"], out[f"{k}_hi"] = np.nanquantile(boot[k], [.025, .975], axis=0)
    return out


def fig4_data() -> pd.DataFrame:
    frames = []
    for mi, m in enumerate(C.MODELS):
        d = C.load(m)
        s, y, has = C.rbd_scores(d.reports)
        for bi, b in enumerate(["all"] + C.BENCHMARKS):
            i = d.subset(b)
            frames.append(error_rates(s[i], y[i], has[i], CAL_SEED + mi + 10 * bi).assign(model=m, bench=b))
    return pd.concat(frames, ignore_index=True)


def draw_fig4(df, path, benches):
    nb = len(benches)
    fig = plt.figure(figsize=(7.08, 1.3 * nb + .7))
    gs = fig.add_gridspec(nb, 3, hspace=.3, wspace=.1, left=.085, right=.985, top=1 - .45 / fig.get_figheight(),
                          bottom=.065 if nb > 1 else .2)
    for r, b in enumerate(benches):
        first = None
        for c, m in enumerate(C.MODELS):
            ax = fig.add_subplot(gs[r, c], sharey=first)
            first = first or ax
            col = C.COLORS[m]
            d = df[(df.model == m) & (df.bench == b)].sort_values("t")
            ok = (d.answered >= MIN_ANSWERED).to_numpy()
            t = d.t.to_numpy()
            ax.fill_between(t, 100 * d.observed_error_lo, 100 * d.observed_error_hi, where=ok, color=col, alpha=.18,
                            lw=0)
            ax.plot(t, np.where(ok, 100 * d.observed_error, np.nan), color=col, lw=1.5)
            ax.plot(t, np.where(ok, 100 * d.reported_error, np.nan), color=C.shade(col), lw=1.25, ls=(0, (2.8, 1.5)))
            ax.plot(t, 100 * (1 - t), color=".35", ls=(0, (0.1, 1.6)), lw=1.25, dash_capstyle="round", zorder=3)
            for tt, lab in ((.75, "$L=3$"), (6 / 7, "$L=6$")):
                ax.axvline(tt, color=".55", lw=.6, ls=(0, (4, 1.5, 1, 1.5)), zorder=1)
                if r == 0:
                    ax.text(tt - .012, .97, lab, transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="top",
                            fontsize=6, color=".4")
            ax.set_xlim(0, 1)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.set_xticklabels(["0", "", "0.5", "", "1"] if r == nb - 1 else [])
            ax.grid(color=".93", lw=.5)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(C.LABELS[m], color=col, fontweight="bold", fontsize=7)
            if c == 0:
                ax.set_ylabel("Error among returned\nanswers (%)")
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            if r == nb - 1:
                ax.set_xlabel("Threshold $t$")
        top = df[(df.bench == b) & (df.answered >= MIN_ANSWERED)]
        first.set_ylim(0, min(100, 100 * max(top.observed_error_hi.max(), top.reported_error.max()) * 1.1))
        if nb > 1:
            C.letter(fig, first, "abcdefg"[r], dy=.004, label=C.BENCH_LABELS[b])
    handles = [tuple(Line2D([], [], color=C.COLORS[k], lw=1.5) for k in C.MODELS),
               tuple(Line2D([], [], color=C.shade(C.COLORS[k]), lw=1.5, ls=(0, (2.6, 2.0))) for k in C.MODELS),
               Line2D([], [], color=".35", lw=1.25, ls=(0, (0.1, 1.6)), dash_capstyle="round"),
               Line2D([], [], color=".55", lw=.8, ls=(0, (4, 1.5, 1, 1.5)))]
    fig.legend(handles, ["Observed error", "Mean reported error probability", "$1-t$", "Thresholds for $L=3, 6$"],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.53, 1.0), handlelength=3.0,
               columnspacing=1.4, handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)})
    C.save(fig, path)


def gap_text(df, text):
    for L, t in ((3, .75), (6, 6 / 7)):
        r = df[(df.bench == "all") & np.isclose(df.t, t)].set_index("model")
        text[f"At t for L={L}: reported; observed error among returned answers (%)"] = "; ".join(
            f"{C.SHORT[m]} {100 * r.loc[m, 'reported_error']:.2f}, {100 * r.loc[m, 'observed_error']:.2f}"
            for m in C.MODELS)
        text[f"At t for L={L}: observed minus reported error (points)"] = "; ".join(
            f"{C.SHORT[m]} {100 * r.loc[m, 'gap']:.2f} [{100 * r.loc[m, 'gap_lo']:.2f}, {100 * r.loc[m, 'gap_hi']:.2f}]"
            for m in C.MODELS)
    r = df[(df.model == "gpt61terra") & (df.bench == "popqa") & np.isclose(df.t, .75)].iloc[0]
    text["Terra, PopQA, t=0.75: observed; reported error (%)"] = (
        f"{100 * r.observed_error:.0f}; {100 * r.reported_error:.0f}")


# ---------------------------------------------------------------- Fig. 5: thresholds for an error tolerance
def thresholds(s, y, has, iso):
    """Threshold chosen on one half for each rule and error tolerance (infinity: never answer)."""
    ans = has[:, None] & ((C.GRID[None, :] == 0) | (s[:, None] >= C.GRID[None, :] - 1e-12))
    n = ans.sum(0)
    est = np.where(n > 0, ((1 - iso(s))[:, None] * ans).sum(0) / np.maximum(n, 1), np.inf)
    out = {}
    for a in C.ALPHAS:
        ok = np.where((n > 0) & (est <= a + 1e-12))[0]
        out[("raw", a)] = 1 - a
        out[("isotonic", a)] = C.GRID[ok[0]] if len(ok) else np.inf
        out[("bound", a)] = error_controlled_threshold(s, y, has, a)
    return out


def threshold_study(scores: dict, seed: int):
    """Thresholds chosen on a random half and evaluated on the other half, over random splits. Per score:
    per-split ECE before and after isotonic calibration, and per rule and alpha the answer rate, error among
    answered questions (0 without answers), whether any question is answered, and the probability that a rule
    with error exactly alpha would exceed alpha given that number of answers."""
    rng = np.random.default_rng(seed)
    out = {k: {"ece": [], "rules": {}} for k in scores}
    n = len(next(iter(scores.values()))[0])
    for _ in range(C.SPLITS):
        perm = rng.permutation(n)
        a, b = perm[: n // 2], perm[n // 2:]
        for k, (s, y, has) in scores.items():
            iso = C.pava(s[a][has[a]], y[a][has[a]])
            hb = has[b]
            out[k]["ece"].append((C.ece(s[b][hb], y[b][hb]), C.ece(iso(s[b][hb]), y[b][hb])))
            for (rule, al), t in thresholds(s[a], y[a], has[a], iso).items():
                ans = has[b] & ((t == 0) | (s[b] >= t - 1e-12)) if np.isfinite(t) else np.zeros(len(b), bool)
                m = int(ans.sum())
                err = (ans & (y[b] == 0)).sum() / m if m else 0.0
                noise = 1 - binom.cdf(np.floor(al * m + 1e-9), m, al) if m else np.nan
                out[k]["rules"].setdefault((rule, al), []).append((ans.mean(), err, m > 0, noise))
    return out


def summarize(study, **keys) -> list[dict]:
    rows = []
    for (rule, al), v in study["rules"].items():
        v = np.array(v, float)
        answered = v[:, 2] > 0
        e = v[answered, 1]
        rows.append({**keys, "rule": rule, "alpha": al, "answer_rate": v[:, 0].mean(), "error": v[:, 1].mean(),
                     "error_q05": np.quantile(v[:, 1], .05), "error_q95": np.quantile(v[:, 1], .95),
                     "p_over": np.mean(answered & (v[:, 1] > al)), "no_answer": 1 - answered.mean(),
                     "p_over_given_answer": (e > al).mean() if len(e) else np.nan,
                     "noise_reference": np.nanmean(v[:, 3]) if answered.any() else np.nan})
    return rows


def fig5_data():
    """Fig. 5 by benchmark and pooled, Supplementary Table 7 (four scores, pooled), and the smallest error among
    returned answers on each benchmark over thresholds answering at least 30 questions."""
    rows, iso_rows, ece_rows, min_err = [], [], [], []
    for mi, m in enumerate(C.MODELS):
        d = C.load(m)
        rbd = C.rbd_scores(d.reports)
        for b in ["all"] + C.BENCHMARKS:
            i = d.subset(b)
            sc = tuple(x[i] for x in rbd)
            rows += summarize(threshold_study({"RBD": sc}, C.SEED + mi)["RBD"], model=m, bench=b)
            ans, cor = C.decision_matrices(*sc)
            na = ans.sum(0)
            err = np.where(na >= MIN_ANSWERED, (na - cor.sum(0)) / np.maximum(na, 1), np.inf)
            min_err.append({"model": m, "bench": b, "min_error": err.min()})
        scores = {"RBD": rbd, "Jev": D.scores(m, d.qids, "Jev"), "SC": C.reject_scores(d.epp0, "SC"),
                  "SE": C.reject_scores(d.epp0, "SE")}
        for k, st in threshold_study(scores, C.SEED + mi).items():
            iso_rows += summarize(st, model=m, score=k)
            e = np.array(st["ece"])
            ece_rows.append({"model": m, "score": k, "ece_before": e[:, 0].mean(), "ece_after": e[:, 1].mean()})
    return pd.DataFrame(rows), pd.DataFrame(iso_rows), pd.DataFrame(ece_rows), pd.DataFrame(min_err)


def draw_fig5(df, path, benches):
    """Bars: answer rate; markers: error among returned answers (mean, 5th-95th percentile over splits); dashed
    segments: alpha; numbers: percentage of splits with error above alpha."""
    nb = len(benches)
    fig = plt.figure(figsize=(7.08, 1.5 * nb + (.95 if nb > 1 else .85)))
    gs = fig.add_gridspec(nb, 3, hspace=.36, wspace=.08, left=.075, right=.99, top=1 - .62 / fig.get_figheight(),
                          bottom=.32 / fig.get_figheight())
    offs = {"raw": -.27, "isotonic": 0, "bound": .27}
    for r, b in enumerate(benches):
        a0 = None
        for c, m in enumerate(C.MODELS):
            ax = fig.add_subplot(gs[r, c], sharey=a0)
            a0 = a0 or ax
            for g, al in enumerate(C.ALPHAS):
                ax.plot([g - .45, g + .45], [al, al], color=".25", ls=(0, (3, 1.5)), lw=.8, zorder=4)
                for rule, (_, mk, col) in RULES.items():
                    d = df[(df.model == m) & (df.bench == b) & (df.rule == rule) & np.isclose(df.alpha, al)].iloc[0]
                    x = g + offs[rule]
                    ax.bar(x, d.answer_rate, width=.25, color=col, alpha=.22, lw=0, zorder=2)
                    ax.errorbar(x, d.error, yerr=[[max(0, d.error - d.error_q05)], [max(0, d.error_q95 - d.error)]],
                                fmt=mk, ms=3.0, color=col, mec="white", mew=.4, elinewidth=.9, capsize=1.4,
                                capthick=.8, zorder=5)
                    if rule != "raw" and d.p_over > 0:
                        ax.annotate("<1%" if d.p_over < .01 else f"{100 * d.p_over:.0f}%", (x, d.error_q95),
                                    xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=7,
                                    color=col, fontweight="bold", zorder=6,
                                    path_effects=[pe.withStroke(linewidth=0.9, foreground="white")])
            ax.set_xlim(-.55, len(C.ALPHAS) - .45)
            ax.set_xticks(range(len(C.ALPHAS)))
            ax.set_xticklabels([f"{al:g}" for al in C.ALPHAS] if r == nb - 1 else [])
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y", color=".93", lw=.5)
            ax.set_axisbelow(True)
            if r == nb - 1:
                ax.set_xlabel(r"Error tolerance $\alpha$", labelpad=2)
            if r == 0:
                ax.set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold", fontsize=7)
            if c == 0:
                ax.set_ylabel("Proportion")
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
        a0.set_ylim(0, 1.04)
        a0.set_yticks([0, .2, .4, .6, .8, 1])
        a0.set_yticklabels(["0", "", "0.4", "", "0.8", ""])
        if nb > 1:
            C.letter(fig, a0, "abcdefg"[r], dy=.004, label=C.BENCH_LABELS[b])
    handles = [(Patch(facecolor=col, alpha=.22, lw=0), Line2D([], [], marker=mk, ls="none", ms=3.6, color=col))
               for _, mk, col in RULES.values()]
    kw = dict(loc="upper center", frameon=False, columnspacing=2.4, handlelength=2.2)
    fig.legend(handles, [lab for lab, _, _ in RULES.values()], ncol=3, bbox_to_anchor=(.53, 1.0),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, **kw)
    fig.legend([Patch(facecolor=".35", alpha=.22, lw=0), Line2D([], [], color=".25", ls=(0, (3, 1.5)), lw=.8)],
               ["Bar: answer rate", r"Dashed line: error tolerance $\alpha$"], ncol=2,
               bbox_to_anchor=(.53, 1.0 - .24 / fig.get_figheight()), **kw)
    C.save(fig, path)


def error_control_tables(f5, iso, ece, min_err, text):
    """Supplementary Tables 7 (pooled, four scores) and 8 (Fig. 5 splits with and without returned answers)."""
    t7 = iso.merge(ece, on=["model", "score"])
    t7 = t7[t7.rule != "raw"][["model", "score", "ece_before", "ece_after", "alpha", "rule", "answer_rate",
                               "no_answer", "p_over_given_answer"]]
    t8 = f5[(f5.bench != "all") & (f5.rule != "raw")].merge(min_err, on=["model", "bench"])
    t8 = t8[["model", "bench", "min_error", "alpha", "rule", "no_answer", "p_over_given_answer", "noise_reference"]]
    e = ece[ece.score == "RBD"].set_index("model")
    text["ECE of the top-candidate probability before; after isotonic calibration"] = ", ".join(
        f"{e.loc[m, 'ece_before']:.3f}" for m in C.MODELS) + "; " + ", ".join(
        f"{e.loc[m, 'ece_after']:.3f}" for m in C.MODELS)
    by = t8[t8.no_answer < 1 - 10 / C.SPLITS]
    text["Fig. 5: exceedance among splits with answers, isotonic; error-controlled (largest, %)"] = (
        f"{100 * by[by.rule == 'isotonic'].p_over_given_answer.max():.0f}; "
        f"{100 * by[by.rule == 'bound'].p_over_given_answer.max():.0f}")
    raw = f5[(f5.bench != "all") & (f5.rule == "raw") & np.isclose(f5.alpha, .1)].set_index(["model", "bench"])
    text["Fig. 5: fixed threshold at alpha=0.1 exceeds it in (%), Terra by benchmark; Gemini largest"] = ", ".join(
        f"{100 * raw.loc[('gpt61terra', b), 'p_over']:.0f}" for b in C.BENCHMARKS) + "; " + (
        f"{100 * raw.loc['gemini4hydrogen'].p_over.max():.0f}")
    nr = t8.noise_reference
    text["Exceedance of a rule with error exactly alpha (%): range, mean"] = (
        f"{100 * nr.min():.0f} to {100 * nr.max():.0f}, {100 * nr.mean():.0f}")
    pooled = f5[(f5.bench == "all") & (f5.rule == "bound")]
    text["Pooled error-controlled rule: largest exceedance (%)"] = f"{100 * pooled.p_over.max():.1f}"
    return t7, t8


# ---------------------------------------------------------------- reliability: Fig. 6 and Supplementary Fig. 5
def reliability_data(text):
    """Binned top-candidate and IDK probabilities of each report, of the decision models on the same candidates
    (questions with a concrete candidate), and of the single answer with its stated probability."""
    rows, auc = [], {}
    for m in C.MODELS:
        d = C.load(m)
        req = D.requests()
        x = {(src, kind): ([], []) for src in ("Report", "Jev", "OpenAI") for kind in ("top", "idk")}
        for q, cands in zip(d.qids, d.reports):
            if (m, q) not in req:
                continue
            tot = math.fsum(c["probability"] for c in cands)
            conc = [c for c in cands if c["grade"] != "not_attempted"]
            none = not any(c["grade"] == "correct" for c in conc)
            t = max(conc, key=lambda c: c["probability"])
            _add(x, "Report", t["probability"] / tot, t["grade"] == "correct",
                 math.fsum(c["probability"] for c in cands if c["grade"] == "not_attempted") / tot, none)
            for dm in ("Jev", "OpenAI"):
                res = D.responses(dm)[(req[(m, q)]["request_id"], "plain")]
                if res is not None:
                    sc, ok, idk = D.top(req[(m, q)], res[0])
                    _add(x, dm, sc, bool(ok), idk, none)
        s, y, has = C.single_answer_scores(m, d.qids)
        x[("Stated", "top")] = (list(s[has]), list(y[has].astype(bool)))
        for (src, kind), (p, ok) in x.items():
            p, ok = np.array(p), np.array(ok)
            for i, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
                sel = (p >= lo) & ((p < hi) | (i == len(EDGES) - 2))
                if sel.any():
                    k, n = int(ok[sel].sum()), int(sel.sum())
                    wl, wh = C.wilson(k, n)
                    rows.append({"model": m, "source": src, "kind": kind, "bin_lo": round(lo, 1), "n": n,
                                 "mean_probability": p[sel].mean(), "observed": k / n, "lo": wl, "hi": wh})
            if kind == "idk":
                auc[(m, src)] = C.auroc(p, ok)
                text[f"{C.SHORT[m]}, {src}: mean IDK probability; share with no correct candidate; "
                     f"share when IDK >= 0.8"] = f"{p.mean():.2f}; {ok.mean():.2f}; {ok[p >= .8].mean():.2f}"
    for src in ("Report", "Jev", "OpenAI"):
        text[f"AUROC of the IDK probability, {src}"] = ", ".join(f"{auc[(m, src)]:.2f}" for m in C.MODELS)
    return pd.DataFrame(rows), auc


def _add(x, src, top, ok, idk, none):
    for kind, value, outcome in (("top", top, ok), ("idk", idk, none)):
        x[(src, kind)][0].append(value)
        x[(src, kind)][1].append(outcome)


def single_answer_text(text):
    """Calibration of the stated probability of a single answer against RBD's top-candidate probability."""
    e, one = {}, {}
    for m in C.MODELS:
        d = C.load(m)
        for src, (s, y, has) in (("RBD", C.rbd_scores(d.reports)), ("Stated", C.single_answer_scores(m, d.qids))):
            e[(m, src)], one[(m, src)] = C.ece(s[has], y[has]), (has & (s >= .99)).mean()
    for src in ("RBD", "Stated"):
        text[f"{src}: ECE of the top-candidate probability"] = ", ".join(f"{e[(m, src)]:.2f}" for m in C.MODELS)
        text[f"{src}: probability at least 0.99 (% of questions)"] = ", ".join(
            f"{100 * one[(m, src)]:.1f}" for m in C.MODELS)


REL_STYLE = {"Report": dict(marker="s", ls="-", lw=1.5, ms=3.2),
             "Jev": dict(color="k", marker="o", ls="-", lw=1.0, ms=3, mfc="k"),
             "OpenAI": dict(color="k", marker="o", ls=(0, (4, 2)), lw=1.0, ms=3, mfc="white"),
             "Stated": dict(marker="^", ls=(0, (2.5, 1.5)), lw=1.1, ms=3.4, mfc="white")}


def reliability_panel(ax, df, m, kind, sources, auc=None):
    ax.plot([0, 1], [0, 1], color=".6", ls=":", lw=.9, zorder=0)
    for src in sources:
        e = df[(df.model == m) & (df.source == src) & (df.kind == kind) & (df.n >= MIN_BIN)].sort_values(
            "mean_probability")
        st = dict(REL_STYLE[src])
        if src == "Report":
            st["color"] = C.COLORS[m]
        elif src == "Stated":
            st["color"] = st["mec"] = C.shade(C.COLORS[m])
        ax.errorbar(e.mean_probability, e.observed, yerr=[e.observed - e.lo, e.hi - e.observed], capsize=1.5,
                    elinewidth=.6, zorder=3 if src == "Report" else 2, **st)
    if auc:
        ax.text(.03, .97, "AUROC", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, fontweight="bold")
        for k, src in enumerate(s for s in ("Report", "Jev", "OpenAI") if s in sources):
            col = C.COLORS[m] if src == "Report" else "k"
            ax.text(.03, .875 - .085 * k, src, transform=ax.transAxes, ha="left", va="top", fontsize=6.3, color=col)
            ax.text(.30, .875 - .085 * k, f"{auc[(m, src)]:.2f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=6.3, color=col)
    ax.set_xlim(-.02, 1.02)
    ax.set_ylim(-.02, 1.02)
    ax.set_xticks([0, .25, .5, .75, 1], ["0", "", "0.5", "", "1"])
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "", "0.5", "", "1"])
    ax.grid(color=".93", lw=.5)
    ax.set_axisbelow(True)


def reliability_legend(fig, entries):
    handles = {"Report": tuple(Line2D([], [], color=C.COLORS[k], lw=1.5) for k in C.MODELS),
               "Jev": Line2D([], [], color="k", marker="o", ms=3, lw=1.0),
               "OpenAI": Line2D([], [], color="k", ls=(0, (4, 2)), marker="o", mfc="white", ms=3, lw=1.0),
               "Stated": tuple(Line2D([], [], color=C.shade(C.COLORS[k]), ls=(0, (2.6, 1.0)), lw=1.5)
                               for k in C.MODELS),
               "Calibration": Line2D([], [], color=".6", ls=":", lw=.9)}
    labels = {"Report": "LLM's report", "Jev": "Jev", "OpenAI": "OpenAI Decisions API",
              "Stated": "Single answer, stated probability", "Calibration": "Calibration"}
    fig.legend([handles[e] for e in entries], [labels[e] for e in entries], loc="upper center", ncol=len(entries),
               frameon=False, bbox_to_anchor=(.53, 1.0), handlelength=3.0, columnspacing=1.8,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)})


def panel_letter(ax, ch, first):
    ax.text(-.2 if first else -.02, 1.06, ch, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left",
            va="bottom")


def draw_fig6(df, auc, path):
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.55), sharex=True, sharey=True)
    for c, m in enumerate(C.MODELS):
        reliability_panel(axes[c], df, m, "idk", ("Jev", "Report"), auc)
        axes[c].set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold")
        panel_letter(axes[c], "abc"[c], c == 0)
        axes[c].set_xlabel("IDK probability")
    axes[0].set_ylabel("Proportion of questions with\nno correct candidate")
    reliability_legend(fig, ["Report", "Jev", "Calibration"])
    fig.subplots_adjust(left=.09, right=.985, top=.8, bottom=.16, wspace=.1)
    C.save(fig, path)


def draw_reliability(df, auc, path):
    fig, axes = plt.subplots(2, 3, figsize=(7.08, 4.9), sharex=True, sharey="row")
    for c, m in enumerate(C.MODELS):
        ax = axes[0, c]
        reliability_panel(ax, df, m, "top", ("Stated", "OpenAI", "Jev", "Report"))
        ax.set_title(C.LABELS[m], color=C.COLORS[m], fontweight="bold")
        panel_letter(ax, "abc"[c], c == 0)
        ax.set_xlabel("Top-candidate probability")
        ax.tick_params(labelbottom=True)
        ax = axes[1, c]
        reliability_panel(ax, df, m, "idk", ("OpenAI", "Jev", "Report"), auc)
        panel_letter(ax, "def"[c], c == 0)
        ax.set_xlabel("IDK probability")
    axes[0, 0].set_ylabel("Proportion of top\ncandidates correct")
    axes[1, 0].set_ylabel("Proportion of questions with\nno correct candidate")
    reliability_legend(fig, ["Report", "Jev", "OpenAI", "Stated", "Calibration"])
    fig.subplots_adjust(left=.09, right=.985, top=.89, bottom=.08, wspace=.1, hspace=.42)
    C.save(fig, path)


def run(fig_dir, table_dir, text):
    C.style()
    f4 = fig4_data()
    draw_fig4(f4, fig_dir / "Fig4_Calibration.pdf", C.BENCHMARKS)
    draw_fig4(f4, fig_dir / "FigS6_Calibration_pooled.pdf", ["all"])
    f4.to_csv(fig_dir / "Fig4_FigS6_calibration.csv", index=False)
    gap_text(f4, text)
    f5, iso, ece, min_err = fig5_data()
    draw_fig5(f5, fig_dir / "Fig5_ErrorControl.pdf", C.BENCHMARKS)
    draw_fig5(f5, fig_dir / "FigS7_ErrorControl_pooled.pdf", ["all"])
    f5.to_csv(fig_dir / "Fig5_FigS7_error_control.csv", index=False)
    t7, t8 = error_control_tables(f5, iso, ece, min_err, text)
    t7.to_csv(table_dir / "TableS7_IsotonicCalibration.csv", index=False)
    t8.to_csv(table_dir / "TableS8_ErrorControlSplits.csv", index=False)
    rel, auc = reliability_data(text)
    rel.to_csv(fig_dir / "Fig6_FigS5_reliability.csv", index=False)
    draw_fig6(rel, auc, fig_dir / "Fig6_IDK.pdf")
    draw_reliability(rel, auc, fig_dir / "FigS5_Reliability.pdf")
    single_answer_text(text)
