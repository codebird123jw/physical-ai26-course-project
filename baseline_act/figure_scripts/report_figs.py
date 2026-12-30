"""Usage: report_figs.py DATASET_DIR OUT_DIR
Draws the two summary figures of the report draft from the round-3 dataset (which contains rounds 1-3 in order)."""
import glob, math, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

ds, out = sys.argv[1], sys.argv[2]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLOCKS = [("green_block", "bridge (green)", "#008a17", "s"), ("blue_block", "cylinder (blue)", "#257de0", "o"),
          ("red_block", "triangle (red)", "#ec4647", "^")]
REC = {"green_block": (3.25, 0.95), "blue_block": (3.40, 0.80), "red_block": (3.50, 0.90)}   # +-0.05
EVAL = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}  # +-0.03
ROUNDS = [("Round 1", 69, "0/50"), ("Round 2", 146, "74/100"), ("Round 3", 227, "84/100")]

cols = ["episode_index", "frame_index"] + [f"object_position.{b[0]}" for b in BLOCKS]
df = pd.concat(pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(ds + "/data/*/*.parquet")))
first = df[df["frame_index"] == 0].sort_values("episode_index").reset_index(drop=True)
assert len(first) == 227, len(first)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.9), dpi=150, sharex=True, sharey=True)
for ax, (name, n, score) in zip(axes, ROUNDS):
    sub = first[first["episode_index"] < n]
    for key, label, color, marker in BLOCKS:
        xy = sub[f"object_position.{key}"].tolist()
        ax.scatter([p[0] for p in xy], [p[1] for p in xy], s=14, marker=marker, color=color, alpha=0.75,
                   linewidths=0.4, edgecolors="white", label=label, zorder=3)
        cx, cy = EVAL[key]
        ax.add_patch(Rectangle((cx - 0.03, cy - 0.03), 0.06, 0.06, fill=False, edgecolor=INK, linewidth=1.6, zorder=4))
        rx, ry = REC[key]
        ax.add_patch(Rectangle((rx - 0.05, ry - 0.05), 0.10, 0.10, fill=False, edgecolor=MUTED, linewidth=1.0,
                               linestyle=(0, (4, 3)), zorder=2))
    ax.set_title(f"{name}: {n} episodes, public evaluation {score}", loc="left", fontsize=10.5, color=INK)
    ax.set_aspect("equal"); ax.set_xlim(3.17, 3.58); ax.set_ylim(0.66, 1.03)
    ax.grid(True, color=GRID, linewidth=0.7); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel("x (m)", color=MUTED, fontsize=9)
axes[0].set_ylabel("y (m)", color=MUTED, fontsize=9)
axes[0].annotate("official recording\narea (dashed)", (3.20, 1.005), xytext=(3.305, 1.012), fontsize=8, color=MUTED, va="center")
axes[0].annotate("public evaluation\narea (solid)", (3.42, 0.72), xytext=(3.435, 0.705), fontsize=8, color=INK, va="center")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=9, markerscale=1.6)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out + "/fig_coverage_rounds.png")

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

RES = [("Round 1\nofficial defaults\n69 episodes", 0, 50), ("Round 2\n+77 in evaluation area\n146 episodes", 74, 100),
       ("Round 3\n+81 in evaluation area\n227 episodes", 84, 100)]
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
for i, (label, k, n) in enumerate(RES):
    p = 100 * k / n; lo, hi = [100 * v for v in wilson(k, n)]
    ax.bar(i, p, width=0.5, color="#257de0", zorder=3)
    ax.plot([i, i], [lo, hi], color=INK, linewidth=1.2, zorder=4)
    for v in (lo, hi): ax.plot([i - 0.05, i + 0.05], [v, v], color=INK, linewidth=1.2, zorder=4)
    ax.text(i + 0.09, max(p, 0) + 1.5, f"{k}/{n}", ha="left", va="bottom", fontsize=10, color=INK)
ax.set_xticks(range(len(RES))); ax.set_xticklabels([r[0] for r in RES], fontsize=9, color=INK)
ax.set_ylim(0, 100); ax.set_ylabel("Success rate on the public evaluation (%)", color=MUTED, fontsize=9)
ax.set_title("Same ACT settings in every round; only the dataset changes", loc="left", fontsize=10.5, color=INK)
ax.grid(True, axis="y", color=GRID, linewidth=0.7); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(colors=MUTED, length=0)
fig.text(0.01, 0.01, "Bars: successes / evaluation episodes. Whiskers: 95% Wilson interval.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out + "/fig_success_rounds.png")
for key, *_ in BLOCKS:
    cx, cy = EVAL[key]
    for name, n, _ in ROUNDS:
        sub = first[first["episode_index"] < n][f"object_position.{key}"].tolist()
        print(key, name, sum(abs(p[0] - cx) <= 0.03 and abs(p[1] - cy) <= 0.03 for p in sub), "of", len(sub), "in public area")
ep = df.groupby("episode_index")["frame_index"].max() + 1
for name, a, b in (("r1", 0, 69), ("r2", 69, 146), ("r3", 146, 227)):
    s = ep[(ep.index >= a) & (ep.index < b)] / 60
    print(name, "episode seconds mean %.1f min %.1f max %.1f total min %.1f" % (s.mean(), s.min(), s.max(), s.sum() / 60))
