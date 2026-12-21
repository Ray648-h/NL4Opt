# -*- coding: utf-8 -*-
"""
Generate the NL4Opt report figures whose data is complete.

Reads data.json (same directory) and writes PNGs next to it.

Drawn now: fig2 (three approaches), fig3 (decoding strategies + grammar
mechanism), fig6 (MIPLIB-NL coverage), fig7 (V2 var-type extension),
fig8 (integer-variable impact on solver).

Deferred (data still incomplete on the remote server): fig4 (multi-seed,
span_seed2022 training), fig5 (loss curves, logs on remote).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "data.json"), encoding="utf-8"))

BLUE = "#3b5bdb"
GREEN = "#2b8a3e"
RED = "#c92a2a"
GRAY = "#868e96"
ORANGE = "#e67700"


def _label_bars(ax, bars, fmt="{:.4f}"):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=9, xytext=(0, 2),
                    textcoords="offset points")


def fig2(out):
    v = DATA["fig2_three_approaches"]["values"]
    names = list(v)
    vals = list(v.values())
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = [GRAY, BLUE, GREEN]
    bars = ax.bar(names, vals, color=colors, width=0.55)
    _label_bars(ax, bars)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Per-declaration Accuracy")
    ax.set_title("三种方案在共享 Dev 集上的表现（99 题）")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig3_decoding(out):
    d = DATA["fig3_decoding_strategy"]["values"]
    strategies = list(d)
    metrics = ["accuracy", "parse_rate", "grammar_validity"]
    labels = ["Accuracy", "Parse Rate", "Grammar Validity"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    for ax, key, lab in zip(axes, metrics, labels):
        vals = [d[s][key] for s in strategies]
        bars = ax.bar(strategies, vals, color=[BLUE, BLUE, GREEN], width=0.55)
        _label_bars(ax, bars, "{:.4f}")
        ax.set_title(lab)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", ls="--", alpha=0.3)
    fig.suptitle("解码策略对比（UIUC-NLP，99 题）", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig3_mechanism(out):
    fig, ax = plt.subplots(figsize=(7, 8.5))
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-1.0, 9.6)
    ax.axis("off")

    def box(cx, cy, w, h, text, fc="#eef2ff", ec=BLUE, fs=11):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.6))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#495057", lw=1.6))

    box(0, 8.8, 3.8, 1.0, "BART 输出\nToken 概率")
    box(0, 7.1, 3.8, 1.0, "Grammar State Machine\n（语法状态机）")
    box(0, 5.4, 3.8, 1.0, "判断当前哪些 Token 合法")
    box(-1.05, 3.3, 1.9, 1.0, "合法 Token\n保留分数", fc="#d3f9d8", ec=GREEN)
    box(1.05, 3.3, 1.9, 1.0, "非法 Token\n−∞ 屏蔽", fc="#ffe3e3", ec=RED)
    box(0, 1.4, 3.8, 1.0, "Greedy / Beam Search")
    box(0, -0.2, 3.8, 1.0, "合法结构化声明", fc="#fff9db", ec=ORANGE)

    arrow(0, 8.3, 0, 7.6)
    arrow(0, 6.6, 0, 5.9)
    arrow(-0.45, 4.9, -1.05, 3.8)
    arrow(0.45, 4.9, 1.05, 3.8)
    arrow(-1.05, 2.8, -0.4, 1.9)
    arrow(1.05, 2.8, 0.4, 1.9)
    arrow(0, 0.9, 0, 0.3)

    ax.set_title("Grammar-Constrained Decoding 机制示意", fontsize=13, pad=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig4(out):
    d = DATA["fig4_multiseed"]
    seeds = ["42", "1234", "2022"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, model in zip(axes, ["attack", "span"]):
        vals = [d[model][s] for s in seeds]
        xs = [0, 1, 2]
        ax.scatter(xs, vals, s=80, color=BLUE, zorder=3)
        mean = sum(vals) / len(vals)
        ax.axhline(mean, color=RED, ls="--", lw=1.5, label=f"均值 {mean:.4f}")
        for x, v in zip(xs, vals):
            ax.annotate(f"{v:.4f}", (x, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"seed {s}" for s in seeds])
        ax.set_xlabel("随机种子")
        ax.set_title("Attack 方案" if model == "attack" else "Span 方案")
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", ls="--", alpha=0.3)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Dev Accuracy")
    fig.suptitle("Multi-seed 实验结果（3 个随机种子）", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig6(out):
    blockers = DATA["fig6_coverage"]["structural_blockers"]
    names = list(blockers)
    vals = list(blockers.values())
    # sort descending by count
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = range(len(names))
    bars = ax.barh(y, vals, color=BLUE, height=0.6)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    for b, v in zip(bars, vals):
        ax.annotate(str(v), (v, b.get_y() + b.get_height() / 2),
                    ha="left", va="center", fontsize=10, xytext=(4, 0),
                    textcoords="offset points")
    ax.set_xlabel("命中实例数量")
    ax.set_title("MIPLIB-NL 223 个实例的格式兼容性障碍\n（NL4Opt 声明格式直接兼容：0 / 223）")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", ls="--", alpha=0.3)
    ax.set_xlim(0, 200)
    fig.text(0.99, 0.01, "类别有重叠（一个实例可命中多个障碍），非互斥", ha="right",
             va="bottom", fontsize=8, color=GRAY)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig7(out):
    d = DATA["fig7_v2_comparison"]
    strategies = d["strategies"]
    metrics = [("accuracy", "Accuracy"), ("grammar_validity", "Grammar Validity"),
               ("var_type_accuracy", "Var Type Accuracy")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    x = range(len(strategies))
    w = 0.38
    for ax, (key, lab) in zip(axes, metrics):
        base = [d["values"][s]["Baseline"][key] for s in strategies]
        v2 = [d["values"][s]["V2"][key] for s in strategies]
        b1 = ax.bar([i - w / 2 for i in x], base, w, label="Baseline", color=GRAY)
        b2 = ax.bar([i + w / 2 for i in x], v2, w, label="V2", color=BLUE)
        _label_bars(ax, b1, "{:.4f}")
        _label_bars(ax, b2, "{:.4f}")
        ax.set_xticks(list(x))
        ax.set_xticklabels(strategies, rotation=15, ha="right")
        ax.set_title(lab)
        ax.set_ylim(0, 1.08)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", ls="--", alpha=0.3)
        if ax is axes[0]:
            ax.legend(frameon=False)
    fig.suptitle("工业变量域扩展（V2 few-shot）前后对比", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig8(out):
    d = DATA["fig8_integer_impact"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    cases = [
        ("genip016（整数变量，有整性间隙）", d["genip016"], True),
        ("fast0507（二元变量，无整性间隙）", d["fast0507"], False),
    ]
    for ax, (title, dd, gap) in zip(axes, cases):
        cats = ["MILP 最优值", "LP 松弛"]
        vals = [dd["milp_optimal"], dd["lp_relaxation"]]
        bars = ax.bar(cats, vals, color=[BLUE, ORANGE], width=0.5)
        _label_bars(ax, bars, "{:.2f}")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", ls="--", alpha=0.3)
        tag = "整性间隙：存在" if gap else "整性间隙：无"
        ax.text(0.5, 1.0, tag, transform=ax.transAxes, ha="center",
                va="top", fontsize=10, color=RED if gap else GREEN)
    fig.suptitle("整数变量类型对最终求解结果的影响", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    jobs = [
        ("fig2_three_approaches.png", fig2),
        ("fig3_decoding_strategy.png", fig3_decoding),
        ("fig3_grammar_mechanism.png", fig3_mechanism),
        ("fig4_multiseed.png", fig4),
        ("fig6_coverage.png", fig6),
        ("fig7_v2_comparison.png", fig7),
        ("fig8_integer_impact.png", fig8),
    ]
    for name, fn in jobs:
        fn(os.path.join(HERE, name))
        print("wrote", name)


if __name__ == "__main__":
    main()
