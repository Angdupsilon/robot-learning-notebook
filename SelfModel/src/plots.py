"""Figures for progress reports and the paper. usage: python src/plots.py OUTDIR

Color follows the entity in every figure (validated light palette, slots in fixed order):
learned chain = blue, MLP (anchored) = orange, nearest-neighbour replay = aqua, scratch / latent = violet,
references (true FK, stale URDF) = gray dashed. Text stays in text inks; lines carry direct labels.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "to_human" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRAY, TEXT, TEXT2, GRID = "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "figure.dpi": 150,
    "axes.titlesize": 10, "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def label_end(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8, color=TEXT)


def mean_sem(df, by, val):
    g = df.groupby(by)[val]
    return g.mean(), g.sem().fillna(0), g.count()


# ---------------------------------------------------------------- H1
def fig_h1():
    d = pd.read_csv(ROOT / "data" / "h1_budget.csv")
    n_arms = d.arm.nunique()
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    series = [("chain", "Learned chain", BLUE), ("mlp_anchor", "MLP (anchored IK)", ORANGE),
              ("nn_lookup", "Nearest-pose replay", AQUA)]
    for m, name, c in series:
        s = d[d.method == m]
        mu, se, _ = mean_sem(s, "T_min", "median_pct")
        ax.plot(mu.index, mu.values, color=c, marker="o", markersize=4)
        ax.fill_between(mu.index, (mu - se).clip(lower=1e-3), mu + se, color=c, alpha=0.12, linewidth=0)
        label_end(ax, mu.index[-1], mu.values[-1], name)
    ax.axhline(2, color=GRAY, linestyle="--", linewidth=1)
    ax.text(0.26, 2.3, "2% of reach", color=TEXT2, fontsize=7.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["15 s", "30 s", "1", "2", "5", "10 min"])
    ax.set_xlim(0.2, 30)
    ax.set_xlabel("Babbling time"); ax.set_ylabel("Median reach error (% of reach)")
    ax.set_title(f"H1 · Reach error vs babbling time ({n_arms} random arms)")
    fig.text(0.01, 0.005, "Mean over arms ± s.e.m. Gradient IK seeded from remembered poses. True FK ≈ 0%.",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "h1_budget.png"); plt.close(fig)
    t = d.pivot_table(index="T_min", columns="method", values="median_pct", aggfunc="mean").round(2)
    return n_arms, t


# ---------------------------------------------------------------- H2
def fig_h2():
    files = glob.glob(str(ROOT / "data" / "h2_body_change_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files])
    n_arms = d.arm.nunique()
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), sharey=True)
    names = {"link": "Link +5 cm", "tool": "Tool +8 cm", "lock": "Joint locked"}
    for ax, ch in zip(axes, ["link", "tool", "lock"]):
        s = d[d.change == ch]
        stale = s[s.method == "stale_urdf"].median_pct.mean()
        ax.axhline(stale, color=GRAY, linestyle="--", linewidth=1.2)
        ax.text(2.1, stale * 1.18, f"stale URDF {stale:.1f}%", color=TEXT2, fontsize=7.5, ha="right", va="bottom")
        for m, name, c in [("chain_ft", "fine-tuned self-model", BLUE), ("chain_scratch", "from scratch", VIOLET)]:
            mu, se, _ = mean_sem(s[s.method == m], "K_min", "median_pct")
            ax.plot(mu.index, mu.values, color=c, marker="o", markersize=4, label=name)
            ax.fill_between(mu.index, (mu - se).clip(lower=1e-3), mu + se, color=c, alpha=0.12, linewidth=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([0.1, 0.25, 0.5, 1, 2]); ax.set_xticklabels(["6 s", "15 s", "30 s", "1", "2 min"])
        ax.set_title(names[ch], fontsize=9)
        ax.set_xlabel("New babbling after the change")
    axes[0].set_ylabel("Median reach error (% of reach)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=7.5, frameon=False, labelcolor=TEXT)
    fig.suptitle(f"H2 · Recovery after a body change ({n_arms} arms)", x=0.01, ha="left", fontsize=10,
                 fontweight="bold", color=TEXT)
    fig.text(0.01, 0.005, "Mean over arms ± s.e.m. Self-model learned from 5 min babbling before the change.",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(OUT / "h2_body_change.png"); plt.close(fig)
    t = d.pivot_table(index=["change", "K_min"], columns="method", values="median_pct", aggfunc="mean").round(2)
    return n_arms, t


# ---------------------------------------------------------------- H7
def fig_h7():
    out = {}
    order = [("true_pose", "True FK (ceiling)"), ("pose_chain", "Explicit pose · chain"),
             ("latent_sm", "Latent → chain"), ("xyz_chain", "Explicit xyz · chain"),
             ("latent", "Latent · black-box decoder")]
    colors = {"true_pose": GRAY, "pose_chain": BLUE, "latent_sm": VIOLET, "xyz_chain": AQUA, "latent": ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharex=True)
    for ax, var, title in zip(axes, ["locked", "expl"], ["Locked protocol", "Exploratory variant"]):
        f = ROOT / "data" / f"h7_{var}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        d = d[d.task == "pose"]
        mu = d.groupby("interface").success.mean() * 100
        ys = list(range(len(order)))[::-1]
        for y, (k, name) in zip(ys, order):
            v = mu.get(k, np.nan)
            ax.barh(y, v, height=0.55, color=colors[k])
            ax.text(v + 1.5, y, f"{v:.0f}%", va="center", fontsize=8, color=TEXT)
        ax.set_yticks(ys); ax.set_yticklabels([n for _, n in order] if var == "locked" else [""] * len(order))
        ax.set_xlim(0, 112); ax.grid(axis="y", visible=False)
        ax.set_title(f"{title} · {d.arm.nunique()} arms", fontsize=9)
        ax.set_xlabel("Pose-task success")
        out[var] = pd.read_csv(f).pivot_table(index="interface", columns="task", values="success",
                                              aggfunc="mean").round(3)
    fig.suptitle("H7 · Pose task (position + tool direction) by interface", x=0.01, ha="left", fontsize=10,
                 fontweight="bold", color=TEXT)
    fig.text(0.01, 0.005, "Locked: keypoints 3 cm apart, targets ±0.5 rad per joint. Exploratory: 10 cm, ±1 rad. "
             "Mean success over unseen 5–7 joint arms.", fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT / "h7_interfaces.png"); plt.close(fig)
    leak = {v: json.load(open(p)) for v in ["locked", "expl"]
            if (p := ROOT / "experiments" / "h7-latent-interface" / "results" / f"leak_{v}.json").exists()}
    return out, leak


if __name__ == "__main__":
    n1, t1 = fig_h1()
    n2, t2 = fig_h2()
    t7, leak = fig_h7()
    summary = {"h1_arms": n1, "h2_arms": n2, "h1": t1.to_dict(), "leak": leak}
    print(t1, "\n", t2, "\n", {k: v for k, v in t7.items()}, "\n", leak)
