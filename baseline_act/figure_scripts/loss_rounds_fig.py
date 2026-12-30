"""Three training-loss curves as small multiples (one panel per round, shared log axis).
Usage: python loss_rounds_fig.py R1_CSV R2_CSV R3_CSV OUT_PNG"""
import sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, BLUE = "#191919", "#666666", "#257de0"
titles = ["Round 1 · 69 episodes", "Round 2 · 146 episodes", "Round 3 · 227 episodes"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), dpi=170, sharey=True)
for ax, path, title in zip(axes, sys.argv[1:4], titles):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    x = [int(r["step"]) / 1000 for r in rows]; y = [float(r["loss"]) for r in rows]
    ax.plot(x, y, color=BLUE, lw=1.6)
    ax.set_yscale("log")
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=6)
    ax.set_xlabel("training step (thousands)", fontsize=8.5, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED, length=2, which="both")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#cccccc")
    ax.grid(axis="y", which="major", color="#e8e8e8", lw=0.7)
    ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(-4, 9), textcoords="offset points", ha="right", fontsize=8.5, color=INK)
    ax.annotate(f"{y[0]:.2f}", (x[0], y[0]), xytext=(7, -2), textcoords="offset points", ha="left", fontsize=8.5, color=INK)
    print(title, "n", len(rows), "first", y[0], "last", y[-1], "at 20k/50k:", [yy for xx, yy in zip(x, y) if xx in (20.0, 50.0)])
axes[0].set_ylabel("training loss (log scale)", fontsize=8.5, color=MUTED)
fig.tight_layout()
fig.savefig(sys.argv[4], facecolor="white")
