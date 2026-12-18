"""Figures for the results write-up (docs/results.md).

- gate_effects: each gate's change from the standard pipeline in correct behavior and in
  unsupported claims shown, with 95% bootstrap intervals, per answer model, from the
  gate_effects.csv that msai_qa.summary writes (one split).
- claim_tradeoff: claim precision against claim retention for every draft of a run pooled, with
  arrows from each whole-answer gate to its claim-level version, one panel per run folder.

Run from the repository root:

    python -m msai_qa.figures --effects evaluation/summary/gate_effects.csv \\
        --claims evaluation/results/RUN [RUN ...] --out figures
"""

import argparse
from pathlib import Path

import pandas as pd

from . import analysis, labels, summary

# Gates in the order of the results tables, with their display names.
GATES = {"nli": "NLI", "llm_judge": "LLM judge", "nli_and_judge": "NLI and judge",
         "nli_or_judge": "NLI or judge", "judge_relaxed_nli": "Judge with relaxed NLI",
         "nli_claims": "NLI, per claim", "llm_judge_claims": "Judge, per claim"}
# Whole-answer gate -> its claim-level version, drawn as arrows in claim_tradeoff.
CLAIM_PAIRS = {"nli": "nli_claims", "llm_judge": "llm_judge_claims"}
TRADEOFF_MODES = {"standard": "No gate", "nli": "NLI", "nli_claims": "NLI, per claim",
                  "llm_judge": "Judge", "llm_judge_claims": "Judge, per claim",
                  "nli_and_judge": "NLI and judge"}
EFFECT_PANELS = (("correct_behavior", "Correct behavior", "higher is better"),
                 ("unsupported_shown", "Drafts showing an unsupported claim", "lower is better"))

# Display names of answer models whose run config names them by API id.
MODEL_NAMES = {"gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite"}
# Categorical slots 1 and 2 of the reference palette (one per answer model), text inks, grid.
SERIES = ("#257de0", "#f47230")
INK, INK_2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_gate_effects(effects, split="test"):
    """Dot-and-whisker of each gate's change from the standard pipeline, one row per gate."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    effects = effects[effects["split"].eq(split) & effects["mode"].isin(GATES)]
    models = list(dict.fromkeys(effects["model"]))
    if len(models) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} answer models, got {models}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    rows = range(len(GATES))
    offset = 0.17
    for ax, (metric, title, direction) in zip(axes, EFFECT_PANELS):
        _style(ax)
        ax.axvline(0, color=INK_2, linewidth=1, linestyle="--", zorder=1)
        for m, (model, color) in enumerate(zip(models, SERIES)):
            table = effects[effects["metric"].eq(metric) & effects["model"].eq(model)].set_index("mode")
            for row, mode in zip(rows, GATES):
                if mode not in table.index:
                    continue
                e = table.loc[mode]
                y = row + (m - (len(models) - 1) / 2) * 2 * offset
                excludes_zero = e["ci_low"] > 0 or e["ci_high"] < 0
                ax.hlines(y, e["ci_low"], e["ci_high"], color=color, linewidth=2, zorder=2)
                ax.plot(e["difference"], y, "o", markersize=8, color=color, zorder=3,
                        markerfacecolor=color if excludes_zero else "white", markeredgewidth=2)
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
        ax.set_xlabel(f"Change from no gate ({direction})", color=INK_2)
        ax.set_xlim(-0.7, 0.5)
    axes[0].set_yticks(list(rows), list(GATES.values()))
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=c, marker="o", markersize=8, linewidth=2, label=MODEL_NAMES.get(m, m))
               for m, c in zip(models, SERIES)]
    handles += [Line2D([], [], linestyle="none", marker="o", markersize=8, color=INK_2,
                       markeredgewidth=2, label="95% interval excludes zero"),
                Line2D([], [], linestyle="none", marker="o", markersize=8, color=INK_2,
                       markerfacecolor="white", markeredgewidth=2, label="Interval includes zero")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.09), labelcolor=INK)
    questions = int(effects["questions"].max())
    fig.text(0.01, -0.03, f"{split.capitalize()} split, {questions} questions; each question's four "
             "drafts are averaged, and intervals come from bootstrapping questions.",
             color=INK_2, fontsize=9)
    fig.tight_layout()
    return fig


def claim_metrics(run):
    """Claim precision and retention per mode over every draft of a loaded run (all decodings pooled)."""
    results = analysis.analyze(run["drafts"], run["predictions"], run["annotations"],
                               bootstrap_samples=10, passages=run["passages"])["results"]
    sums = results.groupby("mode")[["shown_supported_claims", "shown_unsupported_claims",
                                    "supported_claims"]].sum()
    shown = sums["shown_supported_claims"] + sums["shown_unsupported_claims"]
    return pd.DataFrame({"precision": sums["shown_supported_claims"] / shown,
                         "retention": sums["shown_supported_claims"] / sums["supported_claims"]})


# Label placement (points of offset, alignment) so labels clear their marks and arrows.
_LABEL_AT = {"standard": ((-10, 0), "right"), "nli": ((-10, 0), "right"),
             "nli_claims": ((10, 0), "left"), "llm_judge": ((0, -16), "center"),
             "llm_judge_claims": ((0, 16), "center"), "nli_and_judge": ((-10, 0), "right")}
_NEAR, _FAR = ((0, 16), "center"), ((0, 42), "center")


def _flat_layout(table):
    """Labels and arrow bends for a panel whose points share one precision (all on one line):
    labels above the line, alternately near and far in order of retention so neighbors clear
    each other, and arrows bent through the empty space below."""
    order = table.loc[list(TRADEOFF_MODES), "retention"].sort_values().index
    return ({mode: _NEAR if i % 2 == 0 else _FAR for i, mode in enumerate(order)},
            dict.fromkeys(CLAIM_PAIRS, 0.5))


def plot_claim_tradeoff(panels):
    """Claim precision against retention, one panel per (title, claim_metrics frame), on shared axes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 4.8), squeeze=False, sharey=True)
    for ax, (title, table), color in zip(axes[0], panels, SERIES):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        flat = table.loc[list(TRADEOFF_MODES), "precision"].round(3).nunique() == 1
        label_at, bends = _flat_layout(table) if flat else (_LABEL_AT, dict.fromkeys(CLAIM_PAIRS, 0.0))
        for whole, claims in CLAIM_PAIRS.items():
            ax.annotate("", xy=table.loc[claims, ["retention", "precision"]],
                        xytext=table.loc[whole, ["retention", "precision"]],
                        arrowprops={"arrowstyle": "-|>", "color": INK_2, "linewidth": 1.2,
                                    "shrinkA": 7, "shrinkB": 7,
                                    "connectionstyle": f"arc3,rad={bends[whole]}"}, zorder=2)
        for mode, name in TRADEOFF_MODES.items():
            x, y = table.loc[mode, ["retention", "precision"]]
            reference = mode == "standard"
            claim_level = mode in CLAIM_PAIRS.values()
            ax.plot(x, y, "o", markersize=9, markeredgewidth=2, zorder=3,
                    color=NEUTRAL if reference else color,
                    markerfacecolor=(NEUTRAL if reference else color) if reference or claim_level else "white")
            (dx, dy), ha = label_at[mode]
            ax.annotate(f"{name}\n({x:.2f}, {y:.2f})", (x, y), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=9, color=INK, linespacing=1.1)
        ax.set_xlim(0.3, 1.08)
        ax.set_ylim(0.55, 1.13)  # room for labels above points at precision 1
        ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("Claim retention: supported claims shown (→ keeps more)", color=INK_2)
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    axes[0][0].set_ylabel("Claim precision: shown claims that are supported", color=INK_2)
    fig.text(0.01, -0.04, "Hollow: whole-answer gate (show the draft or refuse). Filled: per-claim gate "
             "(show the claims that pass).\nArrows go from each whole-answer gate to its per-claim version. "
             "All drafts of each run pooled.", color=INK_2, fontsize=9)
    fig.tight_layout()
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--effects", type=Path, default=Path("evaluation/summary/gate_effects.csv"))
    parser.add_argument("--split", default="test", help="Split of the gate-effects figure (default: %(default)s)")
    parser.add_argument("--claims", type=Path, nargs="*", default=[],
                        help="Run folders for the claim trade-off figure, one panel each")
    parser.add_argument("--labels", type=Path, default=labels.DEFAULT_PATH)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    figures = {"gate_effects": plot_gate_effects(pd.read_csv(args.effects), args.split)}
    if args.claims:
        panels = []
        for run_dir in args.claims:
            run = analysis.load_run(run_dir, labels_path=args.labels)
            identity = summary.run_identity(run)
            panels.append((f"{MODEL_NAMES.get(identity['model'], identity['model'])}, {identity['split']} split", claim_metrics(run)))
        figures["claim_tradeoff"] = plot_claim_tradeoff(panels)
    for name, figure in figures.items():
        analysis.save_figure(figure, args.out / name)
        print(f"Wrote {args.out / name}.{{{','.join(analysis.FIGURE_SUFFIXES)}}}")


if __name__ == "__main__":
    main()
